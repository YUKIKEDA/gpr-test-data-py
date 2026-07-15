"""
GPRegressionCpp 検証用テストデータ生成スクリプト
==================================================

1次元 Forrester 関数を対象に scikit-learn の GaussianProcessRegressor で
  kernel = ConstantKernel * RBF(ARD, length_scale=[l]) + WhiteKernel
を学習し、その結果(学習済みハイパーパラメータ・予測平均・予測分散)を
CSV/JSON でダンプする。C++側(GPRegressionCpp)の同一設定での出力と
突き合わせて数値一致を検証するためのゴールデンデータとして使う想定。

デフォルトの最適化器(fmin_l_bfgs_b, 準ニュートン法)は実装依存の細部が
C++側と一致させづらいため、ここでは仕様が単純で再現性の高い自作オプティ
マイザ(custom_optimizer.py: 乱数多点探索 + 座標降下法, 固定シード)を
GaussianProcessRegressor の optimizer 引数として渡す。C++側で同じ探索手順・
同じ乱数シーケンスを再実装すれば、学習されるハイパーパラメータまで含めて
ビット単位に近い再現性を狙える。
"""

import json
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C

from custom_optimizer import DEFAULT_OPTIMIZER_PARAMS, make_custom_optimizer


# ----------------------------------------------------------------------
# 1. Forrester関数 (1D)
#    f(x) = (6x - 2)^2 * sin(12x - 4),  x in [0, 1]
#    出典: Forrester, Sobester & Keane, "Engineering Design via Surrogate
#    Modelling" (2008). サロゲートモデリングのベンチマークとして定番。
# ----------------------------------------------------------------------
def forrester(x):
    x = np.asarray(x, dtype=float)
    return (6.0 * x - 2.0) ** 2 * np.sin(12.0 * x - 4.0)


# ----------------------------------------------------------------------
# 2. 学習データ (Forrester論文で使われる定番の8点DOE)
# ----------------------------------------------------------------------
X_TRAIN = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]).reshape(-1, 1)
Y_TRAIN = forrester(X_TRAIN.ravel())

# 検証用テスト点(密なグリッド。学習点も含めて予測分散=0付近になることを確認可能)
X_TEST = np.linspace(-0.05, 1.05, 111).reshape(-1, 1)


def main():
    kernel = (
        C(1.0, constant_value_bounds=(1e-2, 1e3))
        * RBF(length_scale=[1.0], length_scale_bounds=(1e-2, 1e2))
        + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-10, 1e-1))
    )

    gpr = GaussianProcessRegressor(
        kernel=kernel,
        optimizer=make_custom_optimizer(**DEFAULT_OPTIMIZER_PARAMS),
        n_restarts_optimizer=0,   # 自作オプティマイザ側で多点探索するので0
        normalize_y=False,        # C++側と条件を揃えるため正規化はしない
        alpha=0.0,                # ノイズはWhiteKernelに任せる
    )
    gpr.fit(X_TRAIN, Y_TRAIN)

    mean, std = gpr.predict(X_TEST, return_std=True)

    # 学習済みハイパーパラメータを取り出す
    k = gpr.kernel_
    constant_value = k.k1.k1.constant_value
    length_scale = np.atleast_1d(k.k1.k2.length_scale)
    noise_level = k.k2.noise_level
    log_marginal_likelihood = gpr.log_marginal_likelihood_value_

    print("=== 学習結果 ===")
    print(f"constant_value (signal variance) = {constant_value:.10g}")
    print(f"length_scale (ARD)                = {length_scale.tolist()}")
    print(f"noise_level (WhiteKernel)         = {noise_level:.10g}")
    print(f"log_marginal_likelihood           = {log_marginal_likelihood:.10g}")

    # ---------------- 出力 ----------------
    # 学習データ
    np.savetxt(
        "train_data.csv",
        np.column_stack([X_TRAIN.ravel(), Y_TRAIN]),
        delimiter=",", header="x,y", comments="", fmt="%.17g",
    )

    # テスト点での予測結果(平均・標準偏差・真値との比較)
    y_true_test = forrester(X_TEST.ravel())
    np.savetxt(
        "test_predictions.csv",
        np.column_stack([X_TEST.ravel(), y_true_test, mean, std]),
        delimiter=",", header="x,y_true,mean,std", comments="", fmt="%.17g",
    )

    # ハイパーパラメータ & メタ情報
    hyperparams = {
        "kernel_spec": "ConstantKernel * RBF(ARD) + WhiteKernel",
        "constant_value": constant_value,
        "length_scale": length_scale.tolist(),
        "noise_level": noise_level,
        "log_marginal_likelihood": log_marginal_likelihood,
        "n_train": int(X_TRAIN.shape[0]),
        "n_dims": int(X_TRAIN.shape[1]),
        "optimizer": {
            "type": "custom_random_search_plus_coordinate_descent",
            **DEFAULT_OPTIMIZER_PARAMS,
        },
        "bounds": {
            "constant_value_bounds": [1e-2, 1e3],
            "length_scale_bounds": [1e-2, 1e2],
            "noise_level_bounds": [1e-10, 1e-1],
        },
        "alpha": 0.0,
        "normalize_y": False,
    }
    with open("hyperparameters.json", "w", encoding="utf-8") as fp:
        json.dump(hyperparams, fp, indent=2, ensure_ascii=False)

    print("\n出力ファイル: train_data.csv, test_predictions.csv, hyperparameters.json")


if __name__ == "__main__":
    main()
