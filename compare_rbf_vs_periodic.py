"""
RBF+White と 周期入りカーネルの比較プロット
==========================================

1枚の図 = 1ベンチマーク関数。左右2パネルでカーネルを対比する。

読み方 (資料向けの固定レイアウト):
  左パネル : 周期カーネルなし  C×RBF + White
  右パネル : 周期カーネルあり (--mode で切替)
    sum     : C×RBF + C×Periodic + White              (大域周期 + 独立トレンド)
    product : C×RBF×Periodic + White                  (準周期 / 局所周期)
    mixed   : C×RBF + C×Periodic + C×(RBF×Periodic)
              + White                                 (大域 + 局所の並置)
  各パネル共通の凡例:
    - 黒実線     : 正解 (真値)
    - 赤点       : 学習データ
    - 色付き破線 : GPR 予測平均
    - 色付き帯   : 予測平均 ± 2σ
  灰色帯       : 学習点を抜いた観測ギャップ (定義域の内側)

点の取り方:
  端の外挿はほぼどの手法でも崩れるので使わない。
  定義域全体に適度な密度で置き、中央付近に周期〜1周期程度のギャップを開ける。
  「隙間を周期構造で埋められるか」を見る設計。

ハイパーパラメータ最適化:
  custom_optimizer.make_custom_optimizer
  (乱数多点探索 + 座標降下法, generate_gpr_testdata.py と同じ)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    WhiteKernel,
    ConstantKernel as C,
    ExpSineSquared,
)

from benchmarks import (
    BENCHMARKS,
    BenchmarkFunction,
    configure_matplotlib_font,
    get_benchmarks,
)
from custom_optimizer import DEFAULT_OPTIMIZER_PARAMS, make_custom_optimizer


# パネル色: なし=青系 / あり=橙系 で一目で区別
COLOR_NO_PERIODIC = "tab:blue"
COLOR_WITH_PERIODIC = "tab:orange"
COLOR_TRUE = "black"
COLOR_TRAIN = "tab:red"
COLOR_GAP = "0.85"


@dataclass
class FitResult:
    label: str
    kernel_short: str
    mean: np.ndarray
    std: np.ndarray
    rmse: float
    lml: float
    color: str


@dataclass(frozen=True)
class TrainDesign:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_true: np.ndarray
    gap_lo: float
    gap_hi: float


def suggest_n_train(bench: BenchmarkFunction) -> int:
    """
    全域に対して「周期あたり数点」程度。
    密すぎるとギャップ以外では差が見えず、疎すぎると両者とも潰れる。
    """
    if bench.n_train_hint is not None:
        return int(bench.n_train_hint)
    lo, hi = bench.domain
    span = hi - lo
    if bench.period_hint is not None and bench.period_hint > 0:
        # 周期あたり約 3.5 点
        n = int(np.ceil(3.5 * span / bench.period_hint))
    else:
        # 単位長さあたり約 6 点
        n = int(np.ceil(6.0 * span))
    return int(np.clip(n, 12, 36))


def suggest_gap_width(bench: BenchmarkFunction) -> float:
    """ギャップ幅: 周期があれば約 1.2 周期、なければ定義域の 22%。"""
    lo, hi = bench.domain
    span = hi - lo
    if bench.period_hint is not None and bench.period_hint > 0:
        width = 1.2 * bench.period_hint
    else:
        width = 0.22 * span
    return float(np.clip(width, 0.15 * span, 0.40 * span))


def make_train_test(
    bench: BenchmarkFunction,
    n_train: int,
    n_test: int,
    seed: int,
    gap_width: float | None = None,
) -> TrainDesign:
    """
    定義域の左右に学習点を置き、中央付近に観測ギャップを空ける。
    端の外挿比較ではなく、内側ギャップの内挿でカーネル差を見る。
    """
    lo, hi = bench.domain
    span = hi - lo
    width = suggest_gap_width(bench) if gap_width is None else float(gap_width)
    gap_center = lo + 0.55 * span  # わずかに右寄り
    gap_lo = gap_center - 0.5 * width
    gap_hi = gap_center + 0.5 * width
    gap_lo = max(gap_lo, lo + 0.08 * span)
    gap_hi = min(gap_hi, hi - 0.08 * span)

    left_len = max(gap_lo - lo, 1e-9)
    right_len = max(hi - gap_hi, 1e-9)
    n_left = max(4, int(round(n_train * left_len / (left_len + right_len))))
    n_right = max(4, n_train - n_left)

    rng = np.random.RandomState(seed)

    def sample_segment(a: float, b: float, n: int) -> np.ndarray:
        xs = np.linspace(a, b, n)
        if n > 2:
            jitter = 0.20 * (b - a) / (n - 1)
            xs[1:-1] += rng.uniform(-jitter, jitter, size=n - 2)
            xs = np.clip(np.sort(xs), a, b)
        return xs

    x_train = np.concatenate(
        [
            sample_segment(lo, gap_lo, n_left),
            sample_segment(gap_hi, hi, n_right),
        ]
    )
    y_train = bench.fn(x_train)
    x_test = np.linspace(lo, hi, n_test)
    y_true = bench.fn(x_test)
    return TrainDesign(
        x_train=x_train.reshape(-1, 1),
        y_train=y_train,
        x_test=x_test.reshape(-1, 1),
        y_true=y_true,
        gap_lo=float(gap_lo),
        gap_hi=float(gap_hi),
    )


def build_kernel_rbf_white():
    return (
        C(1.0, constant_value_bounds=(1e-3, 1e3))
        * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1))
    )


def _periodicity_and_bounds(period_hint: float | None) -> tuple[float, tuple[float, float]]:
    periodicity = 1.0 if period_hint is None else float(period_hint)
    period_bounds = (max(periodicity * 0.5, 1e-2), periodicity * 2.0)
    return periodicity, period_bounds


def build_kernel_rbf_periodic_sum_white(period_hint: float | None):
    """和: 平滑成分と大域周期成分を独立に足す。"""
    periodicity, period_bounds = _periodicity_and_bounds(period_hint)
    return (
        C(1.0, constant_value_bounds=(1e-3, 1e3))
        * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        + C(1.0, constant_value_bounds=(1e-3, 1e3))
        * ExpSineSquared(
            length_scale=1.0,
            periodicity=periodicity,
            length_scale_bounds=(1e-2, 1e2),
            periodicity_bounds=period_bounds,
        )
        + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1))
    )


def build_kernel_rbf_periodic_product_white(period_hint: float | None):
    """積: 準周期 (局所では周期、遠くでは減衰)。"""
    periodicity, period_bounds = _periodicity_and_bounds(period_hint)
    return (
        C(1.0, constant_value_bounds=(1e-3, 1e3))
        * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        * ExpSineSquared(
            length_scale=1.0,
            periodicity=periodicity,
            length_scale_bounds=(1e-2, 1e2),
            periodicity_bounds=period_bounds,
        )
        + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1))
    )


def build_kernel_rbf_periodic_mixed_white(period_hint: float | None):
    """混合: 平滑 + 大域周期 + 局所/準周期を並置。"""
    periodicity, period_bounds = _periodicity_and_bounds(period_hint)
    rbf = RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
    periodic = ExpSineSquared(
        length_scale=1.0,
        periodicity=periodicity,
        length_scale_bounds=(1e-2, 1e2),
        periodicity_bounds=period_bounds,
    )
    # 積項の Periodic は別インスタンスにする (ハイパーパラメータを独立に学習)
    quasi_periodic = ExpSineSquared(
        length_scale=1.0,
        periodicity=periodicity,
        length_scale_bounds=(1e-2, 1e2),
        periodicity_bounds=period_bounds,
    )
    return (
        C(1.0, constant_value_bounds=(1e-3, 1e3)) * rbf
        + C(1.0, constant_value_bounds=(1e-3, 1e3)) * periodic
        + C(1.0, constant_value_bounds=(1e-3, 1e3))
        * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
        * quasi_periodic
        + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1))
    )


# 後方互換 alias
build_kernel_rbf_periodic_white = build_kernel_rbf_periodic_sum_white

PERIODIC_MODES = {
    "sum": {
        "builder": build_kernel_rbf_periodic_sum_white,
        "kernel_short": "C×RBF + C×Periodic + White",
        "summary_label": "和 (RBF+Periodic+White)",
        "default_output_dir": Path("comparison_plots"),
    },
    "product": {
        "builder": build_kernel_rbf_periodic_product_white,
        "kernel_short": "C×RBF×Periodic + White",
        "summary_label": "積 (RBF×Periodic+White)",
        "default_output_dir": Path("comparison_plots_product"),
    },
    "mixed": {
        "builder": build_kernel_rbf_periodic_mixed_white,
        "kernel_short": "C×RBF+C×Per+C×(RBF×Per)+White",
        "summary_label": "混合 (大域+局所)",
        "default_output_dir": Path("comparison_plots_mixed"),
    },
}


def fit_gpr(
    kernel,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_true: np.ndarray,
    label: str,
    kernel_short: str,
    color: str,
    optimizer_params: dict | None = None,
) -> FitResult:
    params = dict(DEFAULT_OPTIMIZER_PARAMS)
    if optimizer_params:
        params.update(optimizer_params)
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        optimizer=make_custom_optimizer(**params),
        n_restarts_optimizer=0,  # 自作オプティマイザ側で多点探索するので0
        normalize_y=True,
        alpha=0.0,
    )
    gpr.fit(x_train, y_train)
    mean, std = gpr.predict(x_test, return_std=True)
    rmse = float(np.sqrt(np.mean((mean - y_true) ** 2)))
    return FitResult(
        label=label,
        kernel_short=kernel_short,
        mean=mean,
        std=std,
        rmse=rmse,
        lml=float(gpr.log_marginal_likelihood_value_),
        color=color,
    )


def draw_panel(
    ax: plt.Axes,
    *,
    x_test: np.ndarray,
    y_true: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    result: FitResult,
    gap_lo: float,
    gap_hi: float,
    y_lim: tuple[float, float],
    show_legend: bool,
) -> None:
    x = x_test.ravel()
    mean = result.mean
    std = result.std

    ax.axvspan(
        gap_lo,
        gap_hi,
        color=COLOR_GAP,
        alpha=0.9,
        zorder=0,
        label="観測ギャップ (学習点なし)",
    )
    ax.fill_between(
        x,
        mean - 2.0 * std,
        mean + 2.0 * std,
        color=result.color,
        alpha=0.25,
        label="GPR 予測平均 ± 2σ",
        zorder=1,
        clip_on=True,
    )
    ax.plot(
        x,
        y_true,
        color=COLOR_TRUE,
        linewidth=2.4,
        label="正解 (真値)",
        zorder=3,
    )
    ax.plot(
        x,
        mean,
        color=result.color,
        linewidth=2.0,
        linestyle="--",
        label="GPR 予測平均",
        zorder=4,
    )
    ax.scatter(
        x_train.ravel(),
        y_train,
        color=COLOR_TRAIN,
        s=36,
        zorder=5,
        edgecolors="white",
        linewidths=0.5,
        label="学習データ",
    )

    ax.set_ylim(*y_lim)
    ax.text(
        0.02,
        0.03,
        f"kernel: {result.kernel_short}\nRMSE = {result.rmse:.4g}   LML = {result.lml:.4g}",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=9,
        family="monospace",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.88, "edgecolor": "0.7"},
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
    if show_legend:
        ax.legend(loc="upper right", framealpha=0.92, fontsize=8)


def shared_ylim(
    y_true: np.ndarray,
    y_train: np.ndarray,
    results: list[FitResult],
) -> tuple[float, float]:
    """±2σの爆発で軸が壊れないよう、正解・平均・学習点を基準に範囲を決める。"""
    parts = [y_true, y_train]
    for r in results:
        parts.append(r.mean)
        band = np.concatenate([r.mean - 2.0 * r.std, r.mean + 2.0 * r.std])
        q_lo, q_hi = np.quantile(band, [0.02, 0.98])
        parts.append(np.array([q_lo, q_hi]))
    y_all = np.concatenate(parts)
    pad = 0.10 * (float(np.max(y_all)) - float(np.min(y_all)) + 1e-9)
    return float(np.min(y_all) - pad), float(np.max(y_all) + pad)


def plot_comparison(
    bench: BenchmarkFunction,
    design: TrainDesign,
    no_periodic: FitResult,
    with_periodic: FitResult,
    output_path: Path,
    show: bool,
) -> None:
    y_lim = shared_ylim(
        design.y_true,
        design.y_train,
        [no_periodic, with_periodic],
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)

    draw_panel(
        axes[0],
        x_test=design.x_test,
        y_true=design.y_true,
        x_train=design.x_train,
        y_train=design.y_train,
        result=no_periodic,
        gap_lo=design.gap_lo,
        gap_hi=design.gap_hi,
        y_lim=y_lim,
        show_legend=True,
    )
    draw_panel(
        axes[1],
        x_test=design.x_test,
        y_true=design.y_true,
        x_train=design.x_train,
        y_train=design.y_train,
        result=with_periodic,
        gap_lo=design.gap_lo,
        gap_hi=design.gap_hi,
        y_lim=y_lim,
        show_legend=True,
    )

    fig.subplots_adjust(left=0.055, right=0.99, top=0.92, bottom=0.12, wspace=0.16)
    fig.text(
        0.5,
        0.98,
        f"{bench.name}  [{bench.category}]   N={len(design.y_train)}  (灰色帯=観測ギャップ)",
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    print(f"保存しました: {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_rmse_summary(
    rows: list[dict],
    output_path: Path,
    show: bool,
    *,
    periodic_label: str,
) -> None:
    """全ベンチマークの RMSE を並べ、どの関数で差が大きいかを一目で見る。"""
    if not rows:
        return

    names = [r["name"] for r in rows]
    rmse_no = np.array([r["rmse_no_periodic"] for r in rows], dtype=float)
    rmse_yes = np.array([r["rmse_with_periodic"] for r in rows], dtype=float)
    floor = 1e-8
    rmse_no_plot = np.maximum(rmse_no, floor)
    rmse_yes_plot = np.maximum(rmse_yes, floor)

    y = np.arange(len(names))
    height = 0.35

    fig, ax = plt.subplots(figsize=(11, 0.58 * len(names) + 2.2))
    bars_no = ax.barh(
        y - height / 2,
        rmse_no_plot,
        height,
        color=COLOR_NO_PERIODIC,
        label="周期なし (RBF+White)",
    )
    bars_yes = ax.barh(
        y + height / 2,
        rmse_yes_plot,
        height,
        color=COLOR_WITH_PERIODIC,
        label=f"周期あり ({periodic_label})",
    )
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("RMSE (対数軸・テスト点全体・ギャップ内含む)")
    ax.set_title("ベンチマーク別 RMSE 比較\n短い棒 = 予測が正解に近い")
    ax.legend(loc="lower right")
    ax.grid(True, axis="x", alpha=0.3, which="both")

    def annotate(bars, values: np.ndarray) -> None:
        for bar, val in zip(bars, values):
            ax.text(
                max(val, floor) * 1.15,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3g}",
                va="center",
                ha="left",
                fontsize=8,
            )

    annotate(bars_no, rmse_no)
    annotate(bars_yes, rmse_yes)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, pad_inches=0.15)
    print(f"保存しました: {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def run_one(
    bench: BenchmarkFunction,
    *,
    n_train: int,
    n_test: int,
    seed: int,
    output_dir: Path,
    show: bool,
    mode: str,
) -> dict:
    mode_cfg = PERIODIC_MODES[mode]
    design = make_train_test(bench, n_train=n_train, n_test=n_test, seed=seed)

    print(f"\n=== {bench.key}  (mode={mode}) ===")
    print(
        f"  学習点 N={len(design.y_train)}  "
        f"gap=[{design.gap_lo:.3g}, {design.gap_hi:.3g}]"
    )
    no_periodic = fit_gpr(
        build_kernel_rbf_white(),
        design.x_train,
        design.y_train,
        design.x_test,
        design.y_true,
        label="",
        kernel_short="C×RBF + White",
        color=COLOR_NO_PERIODIC,
    )
    print(f"  なし : RMSE={no_periodic.rmse:.6g}  LML={no_periodic.lml:.6g}")

    with_periodic = fit_gpr(
        mode_cfg["builder"](bench.period_hint),
        design.x_train,
        design.y_train,
        design.x_test,
        design.y_true,
        label="",
        kernel_short=mode_cfg["kernel_short"],
        color=COLOR_WITH_PERIODIC,
    )
    print(f"  あり : RMSE={with_periodic.rmse:.6g}  LML={with_periodic.lml:.6g}")

    plot_comparison(
        bench,
        design,
        no_periodic,
        with_periodic,
        output_path=output_dir / f"{bench.key}_compare.png",
        show=show,
    )

    return {
        "key": bench.key,
        "name": bench.name,
        "category": bench.category,
        "mode": mode,
        "n_train": int(len(design.y_train)),
        "gap_lo": design.gap_lo,
        "gap_hi": design.gap_hi,
        "rmse_no_periodic": no_periodic.rmse,
        "rmse_with_periodic": with_periodic.rmse,
        "lml_no_periodic": no_periodic.lml,
        "lml_with_periodic": with_periodic.lml,
        "rmse_ratio_no_over_yes": (
            no_periodic.rmse / with_periodic.rmse
            if with_periodic.rmse > 0
            else float("inf")
        ),
    }


def main() -> None:
    configure_matplotlib_font()

    parser = argparse.ArgumentParser(
        description="RBF+White vs 周期入りカーネル (和/積) の比較プロットを生成する",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(PERIODIC_MODES.keys()),
        default="sum",
        help="右パネルの周期カーネル合成: sum=和 / product=積 (default: sum)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="比較図・サマリの出力ディレクトリ "
        "(default: sum→comparison_plots / product→comparison_plots_product)",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="RMSE/LML サマリ CSV (default: <output-dir>/comparison_summary.csv)",
    )
    parser.add_argument(
        "--summary-png",
        type=Path,
        default=None,
        help="RMSE 棒グラフ (default: <output-dir>/comparison_rmse_summary.png)",
    )
    parser.add_argument(
        "--n-train",
        type=int,
        default=None,
        help="学習点数 (未指定時は定義域・周期から自動決定)",
    )
    parser.add_argument("--n-test", type=int, default=400, help="テスト格子点数 (default: 400)")
    parser.add_argument("--seed", type=int, default=0, help="学習点ジッタの乱数シード")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="指定 key のみ実行 (例: --only pure_sine sine_plus_linear)",
    )
    parser.add_argument("--show", action="store_true", help="ウィンドウで表示する")
    parser.add_argument("--list", action="store_true", help="関数一覧だけ表示して終了")
    args = parser.parse_args()

    if args.list:
        for b in BENCHMARKS:
            print(f"{b.key:20s}  [{b.category}]  {b.name}")
        return

    mode_cfg = PERIODIC_MODES[args.mode]
    if args.output_dir is None:
        args.output_dir = mode_cfg["default_output_dir"]

    try:
        benches = get_benchmarks(args.only)
    except KeyError as exc:
        parser.error(str(exc))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.summary_csv is None:
        args.summary_csv = args.output_dir / "comparison_summary.csv"
    if args.summary_png is None:
        args.summary_png = args.output_dir / "comparison_rmse_summary.png"

    print(f"mode={args.mode}  right={mode_cfg['kernel_short']}  out={args.output_dir}")

    rows: list[dict] = []
    for bench in benches:
        n_train = (
            args.n_train
            if args.n_train is not None
            else suggest_n_train(bench)
        )
        print(f"\n[設定] {bench.key}: n_train={n_train}")
        rows.append(
            run_one(
                bench,
                n_train=n_train,
                n_test=args.n_test,
                seed=args.seed,
                output_dir=args.output_dir,
                show=args.show,
                mode=args.mode,
            )
        )

    fieldnames = [
        "key",
        "name",
        "category",
        "mode",
        "n_train",
        "gap_lo",
        "gap_hi",
        "rmse_no_periodic",
        "rmse_with_periodic",
        "lml_no_periodic",
        "lml_with_periodic",
        "rmse_ratio_no_over_yes",
    ]
    with args.summary_csv.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n保存しました: {args.summary_csv}")

    ranked = sorted(rows, key=lambda r: r["rmse_ratio_no_over_yes"], reverse=True)
    print(
        f"\n=== RMSE比 (なし/あり) が大きい順 = "
        f"{args.mode} 周期追加の恩恵が大きい候補 ==="
    )
    for r in ranked:
        print(
            f"  {r['key']:20s}  "
            f"なし={r['rmse_no_periodic']:.4g}  あり={r['rmse_with_periodic']:.4g}  "
            f"比={r['rmse_ratio_no_over_yes']:.3g}"
        )

    plot_rmse_summary(
        rows,
        args.summary_png,
        show=args.show,
        periodic_label=mode_cfg["summary_label"],
    )


if __name__ == "__main__":
    main()
