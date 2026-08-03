import os
import time
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from chronos import BaseChronosPipeline, Chronos2Pipeline

# Solve Chinese font issues in matplotlib
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def get_device():
    """Detect available hardware accelerator and fallback to CPU if needed."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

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

def build_evaluation_windows(data, target_col, feature_cols, window_size, prediction_length, start_date):
    """Construct context and future windows starting from start_date."""
    print(f"Building evaluation windows starting from {start_date}...")
    
    test_indices = data[data['time'] >= pd.to_datetime(start_date)].index
    
    context_list = []
    future_list = []
    test_timestamps = []
    
    for idx in test_indices:
        if idx - window_size < 0 or idx + prediction_length > len(data):
            continue
            
        sequence_id = f"seq_{idx:05d}"
        test_timestamps.append(data['time'].iloc[idx])
        
        # 1. Context Window
        context_window = data.iloc[idx - window_size : idx].copy()
        seq_context = pd.DataFrame({
            "item_id": sequence_id,
            "timestamp": context_window['time'].values,
            "target": context_window[target_col].values
        })
        for f_col in feature_cols:
            seq_context[f_col] = context_window[f_col].values
        context_list.append(seq_context)
        
        # 2. Future Window
        future_window = data.iloc[idx : idx + prediction_length].copy()
        seq_future = pd.DataFrame({
            "item_id": sequence_id,
            "timestamp": future_window['time'].values,
            "target": future_window[target_col].values
        })
        for f_col in feature_cols:
            seq_future[f_col] = future_window[f_col].values
        future_list.append(seq_future)
        
    context_df = pd.concat(context_list, ignore_index=True)
    future_df = pd.concat(future_list, ignore_index=True)
    
    print(f"Built {len(test_timestamps)} evaluation windows.")
    return context_df, future_df, test_timestamps

def evaluate_predictions(true_values, pred_values, quantiles_lower=None, quantiles_upper=None):
    """Compute regression metrics and interval coverage."""
    r2 = r2_score(true_values, pred_values)
    mae = mean_absolute_error(true_values, pred_values)
    rmse = np.sqrt(mean_squared_error(true_values, pred_values))
    mape = calculate_mape(true_values, pred_values)
    
    metrics = {
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }
    
    if quantiles_lower is not None and quantiles_upper is not None:
        coverage = np.mean((true_values >= quantiles_lower) & (true_values <= quantiles_upper)) * 100
        metrics["Coverage"] = coverage
        
    return metrics

def run_evaluation():
    DATA_PATH = "data/data_eo_kilnNOX.csv"
    MODEL_PATH = "./Chronos-2"
    RESULT_DIR = "data/result"
    
    os.makedirs(RESULT_DIR, exist_ok=True)
    
    target_col = "分解炉出口NOX浓度"
    feature_cols = [
        '生料喂料反馈量', '二次风温', '窑头用煤反馈量', '窑电流', '窑尾烟气温度',
        '一段篦速', '5号风机风压', '一段篦下压力', '窑尾用煤反馈量', 
        'C6落料压力', '分解炉出口温度', '分解炉出口负压'
    ]
    
    window_size = 96
    prediction_length = 3
    test_start_date = "2025-10-08 00:00:00"
    
    # 1. Load data
    df = clean_and_prepare_data(DATA_PATH)
    actual_features = [col for col in feature_cols if col in df.columns]
    print(f"Selected features present in CSV: {actual_features}")
    
    # Save a copy of the original data for ground truth extraction
    df_orig = df.copy()
    
    # 2. Perform Z-score Normalization
    print("\n--- Normalizing Target and Features (Z-score scaling) ---")
    target_mean = df[target_col].mean()
    target_std = df[target_col].std()
    df[target_col] = (df[target_col] - target_mean) / target_std
    print(f"Target variable scaled: mean={target_mean:.4f}, std={target_std:.4f}")
    
    feature_stats = {}
    for col in actual_features:
        mean_val = df[col].mean()
        std_val = df[col].std()
        if std_val == 0:
            std_val = 1.0
        df[col] = (df[col] - mean_val) / std_val
        feature_stats[col] = (mean_val, std_val)
        
    print("All covariate columns standardized successfully.")
    
    # 3. Build Windows (scaled for model, orig for ground truth)
    context_df, future_df, test_timestamps = build_evaluation_windows(
        df, target_col, actual_features, window_size, prediction_length, test_start_date
    )
    
    # Build unscaled windows to get the original actual values
    _, future_df_orig, _ = build_evaluation_windows(
        df_orig, target_col, actual_features, window_size, prediction_length, test_start_date
    )
    
    # 4. Load Model
    device = get_device()
    print(f"\nLoading Chronos-2 pipeline from {MODEL_PATH} on {device}...")
    try:
        pipeline: Chronos2Pipeline = BaseChronosPipeline.from_pretrained(
            MODEL_PATH,
            device_map=device,
            local_files_only=True
        )
    except Exception as e:
        print(f"Failed to load model on {device}: {e}. Retrying on cpu...")
        pipeline: Chronos2Pipeline = BaseChronosPipeline.from_pretrained(
            MODEL_PATH,
            device_map="cpu",
            local_files_only=True
        )
        device = "cpu"
    print("Model loaded successfully!")
    
    # 5. Predict
    # --- Mode A: Univariate (Target only) ---
    print("\n--- Running Normalized Univariate Forecasting ---")
    start_t = time.time()
    univariate_context = context_df[["item_id", "timestamp", "target"]].copy()
    
    uni_pred_df = pipeline.predict_df(
        univariate_context,
        future_df=None,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="item_id",
        timestamp_column="timestamp",
        target="target"
    )
    print(f"Univariate prediction done in {time.time() - start_t:.2f}s")
    
    # --- Mode B: Multivariate without Future Covariates ---
    print("\n--- Running Normalized Multivariate Forecasting (without future covariates) ---")
    start_t = time.time()
    
    multi_no_future_pred_df = pipeline.predict_df(
        context_df,
        future_df=None,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="item_id",
        timestamp_column="timestamp",
        target="target"
    )
    print(f"Multivariate (no future covs) done in {time.time() - start_t:.2f}s")
    
    # --- Mode C: Multivariate with Future Covariates ---
    print("\n--- Running Normalized Multivariate Forecasting (with future covariates) ---")
    start_t = time.time()
    future_covariates_df = future_df.drop(columns="target").copy()
    
    multi_with_future_pred_df = pipeline.predict_df(
        context_df,
        future_df=future_covariates_df,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="item_id",
        timestamp_column="timestamp",
        target="target"
    )
    print(f"Multivariate (with future covs) done in {time.time() - start_t:.2f}s")
    
    # 6. Extract predictions and perform Inverse-Scaling back to original units
    def extract_and_inverse_scale(pred_df):
        pred_sorted = pred_df.sort_values(by=["item_id", "timestamp"])
        
        pred_scaled = pred_sorted["predictions"].values.reshape(-1, prediction_length)
        q10_scaled = pred_sorted["0.1"].values.reshape(-1, prediction_length)
        q90_scaled = pred_sorted["0.9"].values.reshape(-1, prediction_length)
        
        # Inverse Z-score: value * std + mean
        pred_orig = pred_scaled * target_std + target_mean
        q10_orig = q10_scaled * target_std + target_mean
        q90_orig = q90_scaled * target_std + target_mean
        
        return pred_orig, q10_orig, q90_orig
        
    actual_sorted = future_df_orig.sort_values(by=["item_id", "timestamp"])
    actual_values = actual_sorted["target"].values.reshape(-1, prediction_length)
    
    uni_pred, uni_q10, uni_q90 = extract_and_inverse_scale(uni_pred_df)
    no_fut_pred, no_fut_q10, no_fut_q90 = extract_and_inverse_scale(multi_no_future_pred_df)
    with_fut_pred, with_fut_q10, with_fut_q90 = extract_and_inverse_scale(multi_with_future_pred_df)
    
    # Save step 1 predictions in original units to CSV
    results_csv_df = pd.DataFrame({
        'time': test_timestamps,
        'actual': actual_values[:, 0],
        'pred_univariate': uni_pred[:, 0],
        'pred_multivariate_no_future': no_fut_pred[:, 0],
        'pred_multivariate_with_future': with_fut_pred[:, 0],
        'uni_q10': uni_q10[:, 0],
        'uni_q90': uni_q90[:, 0],
        'no_fut_q10': no_fut_q10[:, 0],
        'no_fut_q90': no_fut_q90[:, 0],
        'with_fut_q10': with_fut_q10[:, 0],
        'with_fut_q90': with_fut_q90[:, 0],
    })
    results_csv_df.to_csv(f"{RESULT_DIR}/pre_res_chronos2_norm_eval.csv", index=False)
    print(f"\nStep 1 prediction results (in original scale) saved to {RESULT_DIR}/pre_res_chronos2_norm_eval.csv")
    
    # Calculate metrics for each step and overall
    metrics_records = []
    for step in range(prediction_length):
        step_name = f"t+{5*(step+1)}min"
        
        m_uni = evaluate_predictions(actual_values[:, step], uni_pred[:, step], uni_q10[:, step], uni_q90[:, step])
        metrics_records.append({"Step": step_name, "Model": "Univariate (单变量)", **m_uni})
        
        m_no_fut = evaluate_predictions(actual_values[:, step], no_fut_pred[:, step], no_fut_q10[:, step], no_fut_q90[:, step])
        metrics_records.append({"Step": step_name, "Model": "Multivariate (无未来协变量)", **m_no_fut})
        
        m_with_fut = evaluate_predictions(actual_values[:, step], with_fut_pred[:, step], with_fut_q10[:, step], with_fut_q90[:, step])
        metrics_records.append({"Step": step_name, "Model": "Multivariate (有未来协变量)", **m_with_fut})
        
    m_uni_all = evaluate_predictions(actual_values.flatten(), uni_pred.flatten(), uni_q10.flatten(), uni_q90.flatten())
    metrics_records.append({"Step": "Overall (1-3步均值)", "Model": "Univariate (单变量)", **m_uni_all})
    
    m_no_fut_all = evaluate_predictions(actual_values.flatten(), no_fut_pred.flatten(), no_fut_q10.flatten(), no_fut_q90.flatten())
    metrics_records.append({"Step": "Overall (1-3步均值)", "Model": "Multivariate (无未来协变量)", **m_no_fut_all})
    
    m_with_fut_all = evaluate_predictions(actual_values.flatten(), with_fut_pred.flatten(), with_fut_q10.flatten(), with_fut_q90.flatten())
    metrics_records.append({"Step": "Overall (1-3步均值)", "Model": "Multivariate (有未来协变量)", **m_with_fut_all})
    
    metrics_df = pd.DataFrame(metrics_records)
    metrics_df.to_csv(f"{RESULT_DIR}/eval_chronos2_norm_metrics.csv", index=False)
    
    # 7. Print side-by-side comparison tables
    print("\n" + "="*80)
    print("                 CHRONOS-2 DATA NORMALIZATION EVALUATION SUMMARY")
    print("="*80)
    pivot_df = metrics_df.pivot(index="Step", columns="Model", values=["R2", "MAE", "RMSE", "Coverage"])
    step_order = [f"t+{5*(step+1)}min" for step in range(prediction_length)] + ["Overall (1-3步均值)"]
    pivot_df = pivot_df.reindex(step_order)
    print(pivot_df.to_string())
    print("="*80)
    
    # Load unaligned metrics to print a quick comparison
    old_metrics_file = f"{RESULT_DIR}/eval_chronos2_metrics.csv"
    if os.path.exists(old_metrics_file):
        old_metrics_df = pd.read_csv(old_metrics_file)
        print("\n" + "="*80)
        print("          COMPARISON OF OVERALL R² SCORE (BEFORE vs AFTER NORMALIZATION)")
        print("="*80)
        print(f"{'预测模式':<30} | {'未归一化 R²':<12} | {'归一化后 R²':<12} | {'提升大小':<10}")
        print("-" * 75)
        for model_name in ["Univariate (单变量)", "Multivariate (无未来协变量)", "Multivariate (有未来协变量)"]:
            old_r2 = old_metrics_df[(old_metrics_df["Step"] == "Overall (1-3步均值)") & (old_metrics_df["Model"] == model_name)]["R2"].values[0]
            new_r2 = metrics_df[(metrics_df["Step"] == "Overall (1-3步均值)") & (metrics_df["Model"] == model_name)]["R2"].values[0]
            diff = new_r2 - old_r2
            print(f"{model_name:<30} | {old_r2:<12.4f} | {new_r2:<12.4f} | {diff:<+10.4f}")
        print("="*80)
        
    # 8. Generate Charts
    print("\nGenerating charts...")
    
    # Plot 1: Forecast Tracking (t+1 Step) for the entire test set
    plt.figure(figsize=(15, 6))
    plt.plot(test_timestamps, actual_values[:, 0], label="真实值 (Actual)", color="black", linewidth=1.5)
    plt.plot(test_timestamps, uni_pred[:, 0], label="单变量 (Univariate)", color="#ff7f0e", linestyle="--", linewidth=1.2)
    plt.plot(test_timestamps, no_fut_pred[:, 0], label="多变量-归一化-无未来协变量", color="#1f77b4", alpha=0.9, linewidth=1.2)
    plt.plot(test_timestamps, with_fut_pred[:, 0], label="多变量-归一化-带未来协变量", color="#2ca02c", linestyle="-.", linewidth=1.2)
    
    plt.fill_between(
        test_timestamps, 
        no_fut_q10[:, 0], 
        no_fut_q90[:, 0], 
        color="#1f77b4", 
        alpha=0.15, 
        label="归一化-无未来 (10%-90% 置信区间)"
    )
    
    plt.title("归一化后：分解炉出口NOX浓度预测对比 (预测未来5分钟)", fontsize=14, fontweight='bold')
    plt.xlabel("时间", fontsize=12)
    plt.ylabel("NOX浓度", fontsize=12)
    plt.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="gray")
    plt.grid(True, alpha=0.3)
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/chronos2_norm_forecast.png", dpi=150)
    plt.close()
    
    # Plot 2: Scatter Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True, sharex=True)
    models_pred = [
        ("单变量 (Univariate)", uni_pred[:, 0], "#ff7f0e"),
        ("多变量 (归一化-无未来协变量)", no_fut_pred[:, 0], "#1f77b4"),
        ("多变量 (归一化-有未来协变量)", with_fut_pred[:, 0], "#2ca02c")
    ]
    
    min_val = min(actual_values[:, 0].min(), min(pred.min() for _, pred, _ in models_pred)) * 0.95
    max_val = max(actual_values[:, 0].max(), max(pred.max() for _, pred, _ in models_pred)) * 1.05
    
    for i, (title, pred, color) in enumerate(models_pred):
        axes[i].scatter(actual_values[:, 0], pred, alpha=0.5, color=color, edgecolors='none', s=20)
        axes[i].plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.7, label="y=x")
        
        step1_r2 = r2_score(actual_values[:, 0], pred)
        step1_mae = mean_absolute_error(actual_values[:, 0], pred)
        
        axes[i].set_title(f"{title}\n$R^2$ = {step1_r2:.3f}, MAE = {step1_mae:.1f}", fontsize=12, fontweight='bold')
        axes[i].set_xlabel("真实值 (Actual)", fontsize=10)
        if i == 0:
            axes[i].set_ylabel("预测值 (Predicted)", fontsize=10)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_xlim(min_val, max_val)
        axes[i].set_ylim(min_val, max_val)
        
    plt.suptitle("归一化后：实际值 vs 预测值散点对比 (预测未来5分钟)", fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/chronos2_norm_scatter.png", dpi=150)
    plt.close()
    
    # Plot 3: Metrics comparison over steps
    steps = [5, 10, 15]
    plt.figure(figsize=(10, 5))
    step_metrics = metrics_df[metrics_df["Step"] != "Overall (1-3步均值)"]
    
    uni_r2 = step_metrics[step_metrics["Model"] == "Univariate (单变量)"]["R2"].values
    no_fut_r2 = step_metrics[step_metrics["Model"] == "Multivariate (无未来协变量)"]["R2"].values
    with_fut_r2 = step_metrics[step_metrics["Model"] == "Multivariate (有未来协变量)"]["R2"].values
    
    plt.plot(steps, uni_r2, marker='o', label="单变量 (Univariate)", color="#ff7f0e", linewidth=2)
    plt.plot(steps, no_fut_r2, marker='s', label="多变量-归一化-无未来协变量", color="#1f77b4", linewidth=2)
    plt.plot(steps, with_fut_r2, marker='^', label="多变量-归一化-带未来协变量", color="#2ca02c", linewidth=2)
    
    plt.title("归一化后：R²指标随预测步长的恶化趋势", fontsize=12, fontweight='bold')
    plt.xlabel("预测提前时长 (分钟)", fontsize=10)
    plt.ylabel("R² Score", fontsize=10)
    plt.xticks(steps, [f"+5min", f"+10min", f"+15min"])
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/chronos2_norm_metrics_trend.png", dpi=150)
    plt.close()
    
    print(f"Normalized charts saved in {RESULT_DIR}/")
    print("Normalization evaluation completed successfully!")

if __name__ == '__main__':
    run_evaluation()
