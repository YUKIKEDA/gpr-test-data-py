"""
GPRegressionCpp 検証用テストデータ生成 (Gramacy-Lee + Periodic)
================================================================

比較実験で採用した Gramacy-Lee (N=30, 中央に観測ギャップ) を対象に、
scikit-learn の GaussianProcessRegressor で次の2カーネルを学習する。

  (A) ConstantKernel * RBF + WhiteKernel
  (B) ConstantKernel * RBF + ConstantKernel * ExpSineSquared + WhiteKernel

学習済みハイパーパラメータ・予測平均・予測標準偏差を CSV/JSON でダンプする。
C++側(GPRegressionCpp)の周期カーネル実装のゴールデンデータとして使う想定。

最適化器は generate_gpr_testdata.py と同じ自作オプティマイザ
(custom_optimizer.py: 乱数多点探索 + 座標降下法)。
normalize_y=False, alpha=0.0 も Forrester 用スクリプトと揃える。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    WhiteKernel,
    ConstantKernel as C,
    ExpSineSquared,
)

from benchmarks import get_benchmarks
from compare_rbf_vs_periodic import make_train_test
from custom_optimizer import DEFAULT_OPTIMIZER_PARAMS, make_custom_optimizer


OUTPUT_DIR = Path("testdata_gramacy_lee_periodic")
N_TRAIN = 30
N_TEST = 400
TRAIN_SEED = 0

# Gramacy-Lee の振動項 sin(10πx) の真の周期。比較スクリプトの period_hint=None
# (初期値 1.0) ではなく、周期カーネル検証向けに真の周期をヒントにする。
PERIOD_HINT = 0.2

CONSTANT_BOUNDS = (1e-3, 1e3)
LENGTH_BOUNDS = (1e-2, 1e2)
NOISE_BOUNDS = (1e-10, 1e-1)
PERIOD_BOUNDS = (PERIOD_HINT * 0.5, PERIOD_HINT * 2.0)


def build_kernel_rbf_white():
    return (
        C(1.0, constant_value_bounds=CONSTANT_BOUNDS)
        * RBF(length_scale=[1.0], length_scale_bounds=LENGTH_BOUNDS)
        + WhiteKernel(noise_level=1e-5, noise_level_bounds=NOISE_BOUNDS)
    )


def build_kernel_rbf_periodic_white():
    return (
        C(1.0, constant_value_bounds=CONSTANT_BOUNDS)
        * RBF(length_scale=[1.0], length_scale_bounds=LENGTH_BOUNDS)
        + C(1.0, constant_value_bounds=CONSTANT_BOUNDS)
        * ExpSineSquared(
            length_scale=1.0,
            periodicity=PERIOD_HINT,
            length_scale_bounds=LENGTH_BOUNDS,
            periodicity_bounds=PERIOD_BOUNDS,
        )
        + WhiteKernel(noise_level=1e-5, noise_level_bounds=NOISE_BOUNDS)
    )


def fit_gpr(kernel, x_train, y_train):
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        optimizer=make_custom_optimizer(**DEFAULT_OPTIMIZER_PARAMS),
        n_restarts_optimizer=0,
        normalize_y=False,
        alpha=0.0,
    )
    gpr.fit(x_train, y_train)
    return gpr


def extract_hyperparams_rbf_white(gpr: GaussianProcessRegressor) -> dict:
    # kernel_ = (C * RBF) + White
    k = gpr.kernel_
    return {
        "kernel_spec": "ConstantKernel * RBF(ARD) + WhiteKernel",
        "constant_value": float(k.k1.k1.constant_value),
        "length_scale": np.atleast_1d(k.k1.k2.length_scale).astype(float).tolist(),
        "noise_level": float(k.k2.noise_level),
        "log_marginal_likelihood": float(gpr.log_marginal_likelihood_value_),
        "kernel_repr": str(k),
    }


def extract_hyperparams_rbf_periodic_white(gpr: GaussianProcessRegressor) -> dict:
    # kernel_ = ((C * RBF) + (C * ExpSineSquared)) + White
    k = gpr.kernel_
    rbf_term = k.k1.k1
    periodic_term = k.k1.k2
    white = k.k2
    return {
        "kernel_spec": (
            "ConstantKernel * RBF(ARD) + ConstantKernel * ExpSineSquared + WhiteKernel"
        ),
        "rbf_constant_value": float(rbf_term.k1.constant_value),
        "rbf_length_scale": np.atleast_1d(rbf_term.k2.length_scale).astype(float).tolist(),
        "periodic_constant_value": float(periodic_term.k1.constant_value),
        "periodic_length_scale": float(periodic_term.k2.length_scale),
        "periodicity": float(periodic_term.k2.periodicity),
        "noise_level": float(white.noise_level),
        "log_marginal_likelihood": float(gpr.log_marginal_likelihood_value_),
        "kernel_repr": str(k),
    }


def dump_case(
    *,
    tag: str,
    gpr: GaussianProcessRegressor,
    hyperparams: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_true: np.ndarray,
    meta: dict,
    output_dir: Path,
) -> None:
    mean, std = gpr.predict(x_test, return_std=True)
    rmse = float(np.sqrt(np.mean((mean - y_true) ** 2)))

    print(f"\n=== [{tag}] 学習結果 ===")
    for key, value in hyperparams.items():
        if key == "kernel_repr":
            print(f"  {key} = {value}")
        else:
            print(f"  {key} = {value}")
    print(f"  rmse = {rmse:.10g}")

    np.savetxt(
        output_dir / f"test_predictions_{tag}.csv",
        np.column_stack([x_test.ravel(), y_true, mean, std]),
        delimiter=",",
        header="x,y_true,mean,std",
        comments="",
        fmt="%.17g",
    )

    payload = {
        **hyperparams,
        "rmse": rmse,
        "n_train": int(x_train.shape[0]),
        "n_test": int(x_test.shape[0]),
        "n_dims": int(x_train.shape[1]),
        "optimizer": {
            "type": "custom_random_search_plus_coordinate_descent",
            **DEFAULT_OPTIMIZER_PARAMS,
        },
        "bounds": {
            "constant_value_bounds": list(CONSTANT_BOUNDS),
            "length_scale_bounds": list(LENGTH_BOUNDS),
            "noise_level_bounds": list(NOISE_BOUNDS),
            "periodicity_bounds": list(PERIOD_BOUNDS),
        },
        "alpha": 0.0,
        "normalize_y": False,
        **meta,
    }
    with (output_dir / f"hyperparameters_{tag}.json").open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)


def main() -> None:
    bench = get_benchmarks(["gramacy_lee"])[0]
    design = make_train_test(
        bench,
        n_train=N_TRAIN,
        n_test=N_TEST,
        seed=TRAIN_SEED,
    )

    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    # 学習データ (両カーネル共通)
    np.savetxt(
        output_dir / "train_data.csv",
        np.column_stack([design.x_train.ravel(), design.y_train]),
        delimiter=",",
        header="x,y",
        comments="",
        fmt="%.17g",
    )

    meta = {
        "benchmark": bench.key,
        "domain": list(bench.domain),
        "period_hint": PERIOD_HINT,
        "gap_lo": design.gap_lo,
        "gap_hi": design.gap_hi,
        "train_seed": TRAIN_SEED,
        "n_train_requested": N_TRAIN,
    }
    with (output_dir / "dataset_meta.json").open("w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2, ensure_ascii=False)

    print("=== データ設計 ===")
    print(f"  benchmark   = {bench.key}")
    print(f"  n_train     = {len(design.y_train)}")
    print(f"  n_test      = {len(design.y_true)}")
    print(f"  gap         = [{design.gap_lo:.6g}, {design.gap_hi:.6g}]")
    print(f"  period_hint = {PERIOD_HINT}")
    print(f"  output_dir  = {output_dir}")

    gpr_rbf = fit_gpr(build_kernel_rbf_white(), design.x_train, design.y_train)
    dump_case(
        tag="rbf_white",
        gpr=gpr_rbf,
        hyperparams=extract_hyperparams_rbf_white(gpr_rbf),
        x_train=design.x_train,
        y_train=design.y_train,
        x_test=design.x_test,
        y_true=design.y_true,
        meta=meta,
        output_dir=output_dir,
    )

    gpr_per = fit_gpr(
        build_kernel_rbf_periodic_white(),
        design.x_train,
        design.y_train,
    )
    dump_case(
        tag="rbf_periodic_white",
        gpr=gpr_per,
        hyperparams=extract_hyperparams_rbf_periodic_white(gpr_per),
        x_train=design.x_train,
        y_train=design.y_train,
        x_test=design.x_test,
        y_true=design.y_true,
        meta=meta,
        output_dir=output_dir,
    )

    print(
        "\n出力ファイル:\n"
        f"  {output_dir / 'train_data.csv'}\n"
        f"  {output_dir / 'dataset_meta.json'}\n"
        f"  {output_dir / 'test_predictions_rbf_white.csv'}\n"
        f"  {output_dir / 'hyperparameters_rbf_white.json'}\n"
        f"  {output_dir / 'test_predictions_rbf_periodic_white.csv'}\n"
        f"  {output_dir / 'hyperparameters_rbf_periodic_white.json'}"
    )


if __name__ == "__main__":
    main()
