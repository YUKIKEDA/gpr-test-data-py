"""
ベンチマーク関数の形状だけを見る簡易プロット
============================================

※ カーネル比較の資料には compare_rbf_vs_periodic.py を使うこと。
  こちらは関数形の確認用。正解/予測/σ/周期ありなしの比較は含まれない。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmarks import BENCHMARKS, configure_matplotlib_font, get_benchmarks


def plot_single(bench, n_points: int, output_path: Path, show: bool) -> None:
    lo, hi = bench.domain
    x = np.linspace(lo, hi, n_points)
    y = bench.fn(x)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, y, color="black", linewidth=2, label="正解 (真値)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{bench.name}  [{bench.category}]  — 関数形のみ")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"保存しました: {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    configure_matplotlib_font()
    parser = argparse.ArgumentParser(description="ベンチマーク関数形の簡易プロット")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_plots"))
    parser.add_argument("--n-points", type=int, default=800)
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for b in BENCHMARKS:
            print(f"{b.key:20s}  [{b.category}]  {b.name}")
        return

    try:
        benches = get_benchmarks(args.only)
    except KeyError as exc:
        parser.error(str(exc))

    for bench in benches:
        plot_single(bench, args.n_points, args.output_dir / f"{bench.key}.png", args.show)


if __name__ == "__main__":
    main()
