import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import lightgbm as lgb
import xgboost as xgb

# Solve Chinese font issues in matplotlib
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def calculate_mape(y_true, y_pred):
    """Calculate Mean Absolute Percentage Error."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def clean_and_prepare_data(file_path):
    """Load and preprocess the kiln dataset."""
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # 1. Handle kiln offline periods
    if "生料喂料反馈量" in df.columns:
        df.loc[df["生料喂料反馈量"] < 385, "生料喂料反馈量"] = None
        
    # 2. Convert time and resample to 5-minute intervals
    df['time'] = pd.to_datetime(df['time'])
    df = (df
          .set_index('time')
          .resample('5min')
          .ffill()
          .bfill()
          .reset_index())
    
    print(f"Data cleaned. Shape: {df.shape}")
    return df

def build_tabular_features(df, target_col, feature_cols):
    """Construct lagged and rolling window features for tabular models."""
    print("Building supervised tabular features...")
    X = pd.DataFrame(index=df.index)
    
    all_cols = [target_col] + feature_cols
    for col in all_cols:
        # Lags: 1, 2, 3, 5, 8, 12 steps (5min to 1 hour ago)
        for lag in [1, 2, 3, 5, 8, 12]:
            X[f"{col}_lag_{lag}"] = df[col].shift(lag)
            
        # Rolling statistics: w = 6 (30m), 12 (1h), 24 (2h), 96 (8h)
        # Note: We shift by 1 first so rolling values only contain past data
        for w in [6, 12, 24, 96]:
            shifted_col = df[col].shift(1)
            X[f"{col}_roll_mean_{w}"] = shifted_col.rolling(w).mean()
            X[f"{col}_roll_std_{w}"] = shifted_col.rolling(w).std()
            X[f"{col}_roll_min_{w}"] = shifted_col.rolling(w).min()
            X[f"{col}_roll_max_{w}"] = shifted_col.rolling(w).max()
            X[f"{col}_roll_diff_{w}"] = shifted_col - df[col].shift(w+1)
            
    print(f"Feature matrix built. Total features: {X.shape[1]}")
    return X

def train_and_predict_direct(X_train, y_train_dict, X_test, model_type="lightgbm"):
    """Train direct multi-step forecasting models (step 1, 2, 3)."""
    predictions = {}
    
    for step, y_train in y_train_dict.items():
        print(f"Training {model_type} model for Step {step}...")
        
        if model_type == "lightgbm":
            model = lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
        elif model_type == "xgboost":
            model = xgb.XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            )
            
        # Train model
        model.fit(X_train, y_train)
        
        # Predict on test set
        pred = model.predict(X_test)
        predictions[step] = pred
        
    return predictions

def run_evaluation():
    DATA_PATH = "data/data_eo_kilnNOX.csv"
    RESULT_DIR = "data/result"
    
    target_col = "分解炉出口NOX浓度"
    feature_cols = [
        '生料喂料反馈量', '二次风温', '窑头用煤反馈量', '窑电流', '窑尾烟气温度',
        '一段篦速', '5号风机风压', '一段篦下压力', '窑尾用煤反馈量', 
        'C6落料压力', '分解炉出口温度', '分解炉出口负压'
    ]
    
    prediction_length = 3
    test_start_date = "2025-10-08 00:00:00"
    
    # 1. Load data
    df = clean_and_prepare_data(DATA_PATH)
    actual_features = [col for col in feature_cols if col in df.columns]
    
    # 2. Build tabular features
    X = build_tabular_features(df, target_col, actual_features)
    
    # 3. Targets for direct 3-step forecasting
    y_step1 = df[target_col]
    y_step2 = df[target_col].shift(-1)
    y_step3 = df[target_col].shift(-2)
    
    # 4. Train-Test Split (test starting at test_start_date, dropping NaNs in features)
    train_mask = (df['time'] < pd.to_datetime(test_start_date)) & (X.notna().all(axis=1))
    test_mask = (df['time'] >= pd.to_datetime(test_start_date))
    
    # Drop the very last rows where shifted target targets could be NaN
    valid_target_mask = y_step1.notna() & y_step2.notna() & y_step3.notna()
    train_mask = train_mask & valid_target_mask
    test_mask = test_mask & valid_target_mask
    
    X_train = X[train_mask]
    X_test = X[test_mask]
    test_timestamps = df.loc[test_mask, 'time']
    
    y_train_dict = {
        1: y_step1[train_mask],
        2: y_step2[train_mask],
        3: y_step3[train_mask]
    }
    
    y_test_dict = {
        1: y_step1[test_mask],
        2: y_step2[test_mask],
        3: y_step3[test_mask]
    }
    
    print(f"Train samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # 5. Train GBDT Models
    start_t = time.time()
    lgb_preds = train_and_predict_direct(X_train, y_train_dict, X_test, model_type="lightgbm")
    print(f"LightGBM training & prediction done in {time.time() - start_t:.2f}s")
    
    start_t = time.time()
    xgb_preds = train_and_predict_direct(X_train, y_train_dict, X_test, model_type="xgboost")
    print(f"XGBoost training & prediction done in {time.time() - start_t:.2f}s")
    
    # 6. Evaluate
    metrics_records = []
    
    # Help function to add metrics
    def add_metrics_record(step_name, model_name, true_vals, pred_vals):
        r2 = r2_score(true_vals, pred_vals)
        mae = mean_absolute_error(true_vals, pred_vals)
        rmse = np.sqrt(mean_squared_error(true_vals, pred_vals))
        mape = calculate_mape(true_vals, pred_vals)
        metrics_records.append({
            "Step": step_name,
            "Model": model_name,
            "R2": r2,
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape
        })
        
    for step in range(1, prediction_length + 1):
        step_name = f"t+{5*step}min"
        add_metrics_record(step_name, "LightGBM", y_test_dict[step].values, lgb_preds[step])
        add_metrics_record(step_name, "XGBoost", y_test_dict[step].values, xgb_preds[step])
        
    # Overall (1-3 step average)
    y_true_all = np.column_stack([y_test_dict[s].values for s in range(1, prediction_length + 1)]).flatten()
    lgb_preds_all = np.column_stack([lgb_preds[s] for s in range(1, prediction_length + 1)]).flatten()
    xgb_preds_all = np.column_stack([xgb_preds[s] for s in range(1, prediction_length + 1)]).flatten()
    
    add_metrics_record("Overall (1-3步均值)", "LightGBM", y_true_all, lgb_preds_all)
    add_metrics_record("Overall (1-3步均值)", "XGBoost", y_true_all, xgb_preds_all)
    
    metrics_df = pd.DataFrame(metrics_records)
    metrics_df.to_csv(f"{RESULT_DIR}/eval_traditional_ml_metrics.csv", index=False)
    
    # Save predictions to CSV
    results_csv_df = pd.DataFrame({
        'time': test_timestamps,
        'actual': y_test_dict[1].values,
        'pred_lightgbm': lgb_preds[1],
        'pred_xgboost': xgb_preds[1]
    })
    results_csv_df.to_csv(f"{RESULT_DIR}/pre_res_traditional_ml_eval.csv", index=False)
    
    # 7. Print side-by-side comparison tables
    print("\n" + "="*80)
    print("                 TRADITIONAL ML MODEL EVALUATION SUMMARY")
    print("="*80)
    pivot_df = metrics_df.pivot(index="Step", columns="Model", values=["R2", "MAE", "RMSE"])
    step_order = [f"t+{5*step}min" for step in range(1, prediction_length + 1)] + ["Overall (1-3步均值)"]
    pivot_df = pivot_df.reindex(step_order)
    print(pivot_df.to_string())
    print("="*80)
    
    # Load Chronos-2 metrics to print a comprehensive comparison
    chronos_metrics_file = f"{RESULT_DIR}/eval_chronos2_metrics.csv"
    if os.path.exists(chronos_metrics_file):
        chronos_metrics_df = pd.read_csv(chronos_metrics_file)
        
        # Combine
        combined_df = pd.concat([chronos_metrics_df, metrics_df], ignore_index=True)
        
        print("\n" + "="*80)
        print("          COMPREHENSIVE COMPARISON: TRADITIONAL ML VS CHRONOS-2 (Overall)")
        print("="*80)
        print(f"{'模型名称 (Model)':<35} | {'R² Score':<10} | {'MAE':<10} | {'RMSE':<10}")
        print("-" * 75)
        
        # Sort models to display nicely
        target_models = [
            "LightGBM", "XGBoost", 
            "Univariate (单变量)", 
            "Multivariate (无未来协变量)", 
            "Multivariate (有未来协变量)"
        ]
        
        overall_data = combined_df[combined_df["Step"] == "Overall (1-3步均值)"]
        for m_name in target_models:
            row = overall_data[overall_data["Model"] == m_name]
            if not row.empty:
                r2 = row["R2"].values[0]
                mae = row["MAE"].values[0]
                rmse = row["RMSE"].values[0]
                print(f"{m_name:<35} | {r2:<10.4f} | {mae:<10.2f} | {rmse:<10.2f}")
        print("="*80)
        
    # 8. Generate Charts
    print("\nGenerating charts...")
    
    # Plot 1: Forecast Tracking (t+1 Step)
    plt.figure(figsize=(15, 6))
    plt.plot(test_timestamps, y_test_dict[1].values, label="真实值 (Actual)", color="black", linewidth=1.5)
    plt.plot(test_timestamps, lgb_preds[1], label="LightGBM", color="#d62728", alpha=0.9, linewidth=1.2)
    plt.plot(test_timestamps, xgb_preds[1], label="XGBoost", color="#9467bd", linestyle="--", linewidth=1.2)
    
    # Load and plot Chronos-2 results if they exist in pre_res_chronos2_eval.csv
    chronos_results_file = f"{RESULT_DIR}/pre_res_chronos2_eval.csv"
    if os.path.exists(chronos_results_file):
        c_df = pd.read_csv(chronos_results_file)
        # Ensure length aligns
        min_len = min(len(test_timestamps), len(c_df))
        plt.plot(test_timestamps[:min_len], c_df['pred_univariate'].values[:min_len], label="Chronos-2 单变量", color="#ff7f0e", linestyle=":", linewidth=1.2)
        plt.plot(test_timestamps[:min_len], c_df['pred_multivariate_no_future'].values[:min_len], label="Chronos-2 多变量(无未来)", color="#1f77b4", linestyle="-.", linewidth=1.2)
        
    plt.title("机器学习 vs 时序大模型：分解炉出口NOX浓度预测对比 (预测未来5分钟)", fontsize=14, fontweight='bold')
    plt.xlabel("时间", fontsize=12)
    plt.ylabel("NOX浓度", fontsize=12)
    plt.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="gray")
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/ml_vs_chronos_forecast.png", dpi=150)
    plt.close()
    
    # Plot 2: Bar chart comparing R2 across steps
    if os.path.exists(chronos_metrics_file):
        steps_list = [f"t+5min", f"t+10min", f"t+15min"]
        
        plt.figure(figsize=(10, 6))
        
        models_data = {
            "LightGBM": [],
            "XGBoost": [],
            "Chronos-2 (单变量)": [],
            "Chronos-2 (多变量无未来)": []
        }
        
        for step_name in steps_list:
            # LightGBM
            r2_lgb = metrics_df[(metrics_df["Step"] == step_name) & (metrics_df["Model"] == "LightGBM")]["R2"].values[0]
            models_data["LightGBM"].append(r2_lgb)
            
            # XGBoost
            r2_xgb = metrics_df[(metrics_df["Step"] == step_name) & (metrics_df["Model"] == "XGBoost")]["R2"].values[0]
            models_data["XGBoost"].append(r2_xgb)
            
            # Chronos-2 Univariate
            r2_c_uni = chronos_metrics_df[(chronos_metrics_df["Step"] == step_name) & (chronos_metrics_df["Model"] == "Univariate (单变量)")]["R2"].values[0]
            models_data["Chronos-2 (单变量)"].append(r2_c_uni)
            
            # Chronos-2 Multivariate no-future
            r2_c_no_fut = chronos_metrics_df[(chronos_metrics_df["Step"] == step_name) & (chronos_metrics_df["Model"] == "Multivariate (无未来协变量)")]["R2"].values[0]
            models_data["Chronos-2 (多变量无未来)"].append(r2_c_no_fut)
            
        x = np.arange(len(steps_list))
        width = 0.2
        
        plt.bar(x - 1.5*width, models_data["LightGBM"], width, label="LightGBM (有监督)", color="#d62728")
        plt.bar(x - 0.5*width, models_data["XGBoost"], width, label="XGBoost (有监督)", color="#9467bd")
        plt.bar(x + 0.5*width, models_data["Chronos-2 (单变量)"], width, label="Chronos-2 单变量 (Zero-shot)", color="#ff7f0e")
        plt.bar(x + 1.5*width, models_data["Chronos-2 (多变量无未来)"], width, label="Chronos-2 多变量 (Zero-shot)", color="#1f77b4")
        
        plt.title("各模型在不同预测步长上的 R² Score 对比", fontsize=12, fontweight='bold')
        plt.xlabel("预测提前时长", fontsize=10)
        plt.ylabel("R² Score", fontsize=10)
        plt.xticks(x, steps_list)
        plt.ylim(0, 1.0)
        plt.grid(True, axis='y', alpha=0.3)
        plt.legend(loc="lower left", frameon=True)
        plt.tight_layout()
        plt.savefig(f"{RESULT_DIR}/ml_vs_chronos_metrics.png", dpi=150)
        plt.close()
        
    print(f"ML evaluation completed. Charts saved in {RESULT_DIR}/")

if __name__ == '__main__':
    run_evaluation()
