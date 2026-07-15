"""
test_predictions.csv の可視化スクリプト
========================================

GPR のテスト点予測結果 (真値・予測平均・予測標準偏差) をプロットする。
train_data.csv が同じディレクトリにあれば学習点も重ねて表示する。
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_predictions(csv_path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    return {
        "x": np.asarray(data["x"], dtype=float),
        "y_true": np.asarray(data["y_true"], dtype=float),
        "mean": np.asarray(data["mean"], dtype=float),
        "std": np.asarray(data["std"], dtype=float),
    }


def load_train_data(csv_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not csv_path.is_file():
        return None
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    return (
        np.asarray(data["x"], dtype=float),
        np.asarray(data["y"], dtype=float),
    )


def plot_predictions(
    predictions: dict[str, np.ndarray],
    train: tuple[np.ndarray, np.ndarray] | None = None,
    output_path: Path | None = None,
    show: bool = False,
) -> None:
    x = predictions["x"]
    y_true = predictions["y_true"]
    mean = predictions["mean"]
    std = predictions["std"]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.fill_between(
        x,
        mean - std,
        mean + std,
        color="tab:blue",
        alpha=0.2,
        label="mean ± std",
    )
    ax.plot(x, y_true, color="tab:green", linewidth=2, label="y_true (Forrester)")
    ax.plot(x, mean, color="tab:blue", linewidth=2, label="mean (GPR)")

    if train is not None:
        x_train, y_train = train
        ax.scatter(
            x_train,
            y_train,
            color="tab:red",
            s=50,
            zorder=5,
            label="train data",
        )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("GPR Test Predictions")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"保存しました: {output_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="test_predictions.csv をプロットする",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("test_predictions.csv"),
        help="予測結果 CSV (default: test_predictions.csv)",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("train_data.csv"),
        help="学習データ CSV (default: train_data.csv, 無ければ省略)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("test_predictions.png"),
        help="出力画像パス (default: test_predictions.png)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="ウィンドウで表示する",
    )
    args = parser.parse_args()

    predictions = load_predictions(args.input)
    train = load_train_data(args.train)
    plot_predictions(
        predictions,
        train=train,
        output_path=args.output,
        show=args.show,
    )


if __name__ == "__main__":
    main()
