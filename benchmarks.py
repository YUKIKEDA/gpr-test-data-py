"""
周期カーネル比較用 1次元ベンチマーク関数の定義
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from matplotlib import font_manager
from matplotlib import pyplot as plt


ArrayFn = Callable[[np.ndarray], np.ndarray]


def configure_matplotlib_font() -> None:
    """日本語注釈が欠けないよう、利用可能な CJK フォントを選択する。"""
    preferred = [
        "Yu Gothic",
        "Yu Gothic UI",
        "Meiryo",
        "MS Gothic",
        "Noto Sans CJK JP",
        "IPAGothic",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return
    plt.rcParams["axes.unicode_minus"] = False


@dataclass(frozen=True)
class BenchmarkFunction:
    key: str
    name: str
    formula: str
    domain: tuple[float, float]
    period_hint: float | None
    category: str
    note: str
    fn: ArrayFn
    n_train_hint: int | None = None  # 指定時はその点数を優先


def forrester(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (6.0 * x - 2.0) ** 2 * np.sin(12.0 * x - 4.0)


def pure_sine(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.sin(2.0 * np.pi * x)


def sine_plus_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 0.5 * x + np.sin(2.0 * np.pi * x)


def sine_plus_quadratic(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 0.3 * (x - 2.0) ** 2 + np.sin(2.0 * np.pi * x)


def damped_sine(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.exp(-0.35 * x) * np.sin(2.0 * np.pi * x)


def double_sine(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.sin(2.0 * np.pi * x) + 0.5 * np.sin(6.0 * np.pi * x)


def high_freq_sine(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.sin(8.0 * np.pi * x)


def chirp_sine(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.sin(2.0 * np.pi * (0.5 * x + 0.2 * x**2))


def gramacy_lee(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.sin(10.0 * np.pi * x) / (2.0 * x) + (x - 1.0) ** 4


BENCHMARKS: list[BenchmarkFunction] = [
    BenchmarkFunction(
        key="forrester",
        name="Forrester",
        formula=r"$f(x)=(6x-2)^2\sin(12x-4)$",
        domain=(0.0, 1.0),
        period_hint=None,
        category="aperiodic",
        note="非周期。Periodic 追加の恩恵は小さいと予想。",
        fn=forrester,
    ),
    BenchmarkFunction(
        key="gramacy_lee",
        name="Gramacy-Lee",
        formula=r"$f(x)=\sin(10\pi x)/(2x)+(x-1)^4$",
        domain=(0.5, 2.5),
        period_hint=None,
        category="aperiodic / multimodal",
        note="非周期・多峰。RBF 主体で十分な想定。",
        fn=gramacy_lee,
        n_train_hint=30,
    ),
    BenchmarkFunction(
        key="pure_sine",
        name="Pure Sine",
        formula=r"$f(x)=\sin(2\pi x)$",
        domain=(0.0, 4.0),
        period_hint=1.0,
        category="pure periodic",
        note="純周期。外挿や間隔の空いた学習で Periodic が有利と予想。",
        fn=pure_sine,
    ),
    BenchmarkFunction(
        key="high_freq_sine",
        name="High-Frequency Sine",
        formula=r"$f(x)=\sin(8\pi x)$",
        domain=(0.0, 2.0),
        period_hint=0.25,
        category="pure periodic",
        note="短周期。RBF の length-scale だけでは波を追いにくい想定。",
        fn=high_freq_sine,
    ),
    BenchmarkFunction(
        key="sine_plus_linear",
        name="Sine + Linear Trend",
        formula=r"$f(x)=0.5x+\sin(2\pi x)$",
        domain=(0.0, 4.0),
        period_hint=1.0,
        category="periodic + trend",
        note="周期 + 平滑トレンド。和カーネル (RBF+Periodic) 向きと予想。",
        fn=sine_plus_linear,
    ),
    BenchmarkFunction(
        key="sine_plus_quadratic",
        name="Sine + Quadratic Trend",
        formula=r"$f(x)=0.3(x-2)^2+\sin(2\pi x)$",
        domain=(0.0, 4.0),
        period_hint=1.0,
        category="periodic + trend",
        note="周期 + 非線形トレンド。RBF 成分の役割がより大きい想定。",
        fn=sine_plus_quadratic,
    ),
    BenchmarkFunction(
        key="damped_sine",
        name="Damped Sine",
        formula=r"$f(x)=e^{-0.35x}\sin(2\pi x)$",
        domain=(0.0, 6.0),
        period_hint=1.0,
        category="quasi-periodic",
        note="減衰振動。定常 Periodic だけでは不足しやすい中間ケース。",
        fn=damped_sine,
        n_train_hint=21,
    ),
    BenchmarkFunction(
        key="double_sine",
        name="Double Sine",
        formula=r"$f(x)=\sin(2\pi x)+0.5\sin(6\pi x)$",
        domain=(0.0, 3.0),
        period_hint=1.0,
        category="multi-periodic",
        note="2周期の重ね合わせ。単一 Periodic では不完全になり得る。",
        fn=double_sine,
        n_train_hint=20,
    ),
    BenchmarkFunction(
        key="chirp_sine",
        name="Chirp Sine",
        formula=r"$f(x)=\sin(2\pi(0.5x+0.2x^{2}))$",
        domain=(0.0, 4.0),
        period_hint=None,
        category="nonstationary",
        note="周波数が変化。固定周期カーネルとの差異確認用。",
        fn=chirp_sine,
    ),
]


def get_benchmarks(keys: list[str] | None = None) -> list[BenchmarkFunction]:
    if keys is None:
        return list(BENCHMARKS)
    known = {b.key: b for b in BENCHMARKS}
    unknown = set(keys) - set(known)
    if unknown:
        raise KeyError(f"未知の key: {sorted(unknown)} / 利用可: {sorted(known)}")
    return [known[k] for k in keys]
