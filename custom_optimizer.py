"""
sklearn GaussianProcessRegressor 向けの自作ハイパーパラメータ最適化器
====================================================================

sklearn の optimizer 引数の仕様:
    callable(obj_func, initial_theta, bounds) -> (theta_opt, func_min)
    obj_func(theta, eval_gradient=False) -> value  (勾配は使わない)
    theta は log-space のハイパーパラメータベクトル。

手順:
  (a) 固定シードの一様乱数で bounds 内を N_RANDOM 点サンプルし最良点を採用
  (b) 各軸を順番に±stepで動かす座標降下法で局所改善、
      改善が無ければ step を半減して収束するまで繰り返す

勾配法を使わないシンプルな手順なので、C++側で同じ手順・同じ乱数系列
(numpy の RandomState(seed).uniform と同じ生成規則)を再実装しやすい。
"""

from __future__ import annotations

from typing import Callable

import numpy as np

# generate_gpr_testdata.py / C++ 側と揃えるデフォルト
DEFAULT_OPTIMIZER_PARAMS = {
    "n_random": 200,
    "n_refine_iters": 60,
    "init_step": 0.5,
    "step_shrink": 0.5,
    "min_step": 1e-3,
    "seed": 42,
}


def make_custom_optimizer(
    n_random: int = 200,
    n_refine_iters: int = 60,
    init_step: float = 0.5,
    step_shrink: float = 0.5,
    min_step: float = 1e-3,
    seed: int = 42,
) -> Callable:
    """乱数多点探索 + 座標降下法のオプティマイザを返す。"""

    def custom_optimizer(obj_func, initial_theta, bounds):
        rng = np.random.RandomState(seed)
        bounds = np.asarray(bounds, dtype=float)

        def f(theta):
            return obj_func(theta, eval_gradient=False)

        best_theta = np.array(initial_theta, dtype=float)
        best_value = f(best_theta)

        # (a) ランダム多点探索
        for _ in range(n_random):
            theta = rng.uniform(bounds[:, 0], bounds[:, 1])
            value = f(theta)
            if value < best_value:
                best_value, best_theta = value, theta

        # (b) 座標降下法 (ステップ半減付き)
        step = init_step
        n_dims = len(best_theta)
        for _ in range(n_refine_iters):
            improved = False
            for i in range(n_dims):
                for direction in (1.0, -1.0):
                    theta = best_theta.copy()
                    theta[i] = np.clip(
                        theta[i] + direction * step,
                        bounds[i, 0],
                        bounds[i, 1],
                    )
                    value = f(theta)
                    if value < best_value:
                        best_value, best_theta = value, theta
                        improved = True
            if not improved:
                step *= step_shrink
                if step < min_step:
                    break
        return best_theta, best_value

    return custom_optimizer
