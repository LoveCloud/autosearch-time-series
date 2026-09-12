import os
import time
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score

from prepare import (
    TARGET, TIME_COL, INPUT_LEN, HORIZON, CSV_PATH,
    RESULTS_DIR, CHECKPOINT_DIR,
    set_seed, regression_metrics,
)

SEED = 42
LAG_HORIZONS = [1, 2, 3, 6, 12, 24]
ROLLING_WINDOWS = [6, 12, 24, 48]


def main():
    t_start = time.time()
    set_seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    print("loading data...")
    df = pd.read_csv(CSV_PATH)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    df = df.ffill().bfill()
    print(f"total samples: {len(df)}")
    
    proc_cols = [c for c in df.columns if c not in [TIME_COL, TARGET]]
    print(f"process features: {len(proc_cols)}")
    
    print("\n=== 一步预测 (t -> t+1) ===")
    df_1step = df.copy()
    for lag in LAG_HORIZONS:
        df_1step[f'lag{lag}'] = df_1step[TARGET].shift(lag)
    
    for window in ROLLING_WINDOWS:
        df_1step[f'roll_mean{window}'] = df_1step[TARGET].shift(1).rolling(window).mean()
        df_1step[f'roll_std{window}'] = df_1step[TARGET].shift(1).rolling(window).std()
    
    feature_cols_1step = (
        [f'lag{lag}' for lag in LAG_HORIZONS] +
        [f'roll_{stat}{w}' for stat in ['mean', 'std'] for w in ROLLING_WINDOWS] +
        proc_cols
    )
    
    df_1step = df_1step.dropna()
    print(f"samples after features: {len(df_1step)}")
    
    X_1step = df_1step[feature_cols_1step].values.astype(float)
    y_1step = df_1step[TARGET].values
    
    n = len(X_1step)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    
    X_train, y_train = X_1step[:train_end], y_1step[:train_end]
    X_val, y_val = X_1step[train_end:val_end], y_1step[train_end:val_end]
    X_test, y_test = X_1step[val_end:], y_1step[val_end:]
    
    print(f"train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")
    
    best_val_r2, best_model = float("-inf"), None
    for n_est in [100, 200]:
        for max_depth in [2, 3, 4]:
            for lr in [0.05, 0.1]:
                model = GradientBoostingRegressor(
                    n_estimators=n_est, max_depth=max_depth,
                    learning_rate=lr, min_samples_leaf=3,
                    subsample=0.8, random_state=SEED
                )
                model.fit(X_train, y_train)
                val_r2 = r2_score(y_val, model.predict(X_val))
                if val_r2 > best_val_r2:
                    best_val_r2 = val_r2
                    best_model = model
    
    test_r2 = r2_score(y_test, best_model.predict(X_test))
    test_mse = float(np.mean((y_test - best_model.predict(X_test)) ** 2))
    test_rmse = float(np.sqrt(test_mse))
    
    print(f"\n一步预测结果:")
    print(f"val_R2:  {best_val_r2:.4f}")
    print(f"test_R2: {test_r2:.4f}")
    print(f"test_MSE: {test_mse:.4f}")
    print(f"test_RMSE: {test_rmse:.4f}")
    
    print("\n=== 特征重要性 (Top 15) ===")
    importances = pd.DataFrame({
        'feature': feature_cols_1step,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(importances.head(15).to_string(index=False))
    
    # print("\n=== 多步预测 (递归) ===")
    # df_multi = df.copy()
    # for lag in [1, 2, 3]:
    #     df_multi[f'lag{lag}'] = df_multi[TARGET].shift(lag)
    
    # for window in [6, 12, 24]:
    #     df_multi[f'roll_mean{window}'] = df_multi[TARGET].shift(1).rolling(window).mean()
    
    # feature_cols_multi = (
    #     [f'lag{lag}' for lag in [1, 2, 3]] +
    #     [f'roll_mean{w}' for w in [6, 12, 24]] +
    #     proc_cols
    # )
    
    # df_multi = df_multi.dropna()
    
    # X_multi = df_multi[feature_cols_multi].values.astype(float)
    # y_multi = df_multi[TARGET].values
    
    # n = len(X_multi)
    # train_end = int(n * 0.8)
    # val_end = int(n * 0.9)
    
    # X_train_m, y_train_m = X_multi[:train_end], y_multi[:train_end]
    # X_val_m, y_val_m = X_multi[train_end:val_end], y_multi[train_end:val_end]
    # X_test_m, y_test_m = X_multi[val_end:], y_multi[val_end:]
    
    # model_m = GradientBoostingRegressor(
    #     n_estimators=200, max_depth=3,
    #     learning_rate=0.1, min_samples_leaf=3,
    #     subsample=0.8, random_state=SEED
    # )
    # model_m.fit(X_train_m, y_train_m)
    
    # val_r2_m = r2_score(y_val_m, model_m.predict(X_val_m))
    # test_r2_m = r2_score(y_test_m, model_m.predict(X_test_m))
    
    # print(f"一步模型多步预测:")
    # print(f"val_R2:  {val_r2_m:.4f}")
    # print(f"test_R2: {test_r2_m:.4f}")
    
    # with open(os.path.join(RESULTS_DIR, 'gbdt_metrics.json'), 'w') as f:
    #     json.dump({
    #         'model': 'GradientBoostingRegressor',
    #         'one_step': {
    #             'val_r2': float(best_val_r2),
    #             'test_r2': float(test_r2),
    #             'test_mse': test_mse,
    #             'test_rmse': test_rmse,
    #         },
    #         'multi_step': {
    #             'val_r2': float(val_r2_m),
    #             'test_r2': float(test_r2_m),
    #         },
    #         'n_features': len(feature_cols_1step),
    #         'training_seconds': time.time() - t_start,
    #     }, f, indent=2, ensure_ascii=False)
    
    # importances.to_csv(os.path.join(RESULTS_DIR, 'feature_importances.csv'), index=False)
    
    # print(f"\nresults saved to {RESULTS_DIR}/")
    # print(f"total time: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()