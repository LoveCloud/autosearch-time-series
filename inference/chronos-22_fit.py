# todo 虚拟环境：C:\Users\ai2\.conda\envs\hltime_chronos2

import os
import time

# 如果可用，仅使用 1 个 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from chronos import BaseChronosPipeline, Chronos2Pipeline

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.dates as mdates
import torch

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

'''
    predict_df 支持以下参数：
        df：包含 ID、时间戳和目标列的长格式 DataFrame
        future_df：包含未来协变量的可选 DataFrame（同时存在于 df 和 future_df 中的列被视为已知未来协变量）
        id_column：包含时间序列标识符的列（默认："item_id"）
        timestamp_column：包含时间戳的列（默认："timestamp"）
        target：要预测的目标列名（默认："target"）
        prediction_length：预测的步数
        quantile_levels：要计算的分位数（默认：[0.1, 0.2, ..., 0.9]）
        返回包含预测结果的 DataFrame，包括点预测和分位数。
'''
# 在预测前后检查GPU使用
print(f"GPU内存使用前: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")

# 定义目标列
Y_name = "分解炉出口NOX浓度"
X_name = [
    '生料喂料反馈量', '二次风温', '窑头用煤反馈量', '窑电流', '窑尾烟气温度',
    # '一段篦速', '5号风机风压',
    #  '一段篦下压力',
    '窑尾用煤反馈量', "C6落料压力", "分解炉出口温度", "分解炉出口负压"
]

# 设置历史窗口大小
window_size = 96  # 50 100

# 限制窗口数量，加快测试速度
max_windows = 16508  # 16558  16508

prediction_length = 3  # 提前预测的步长


# 可视化辅助函数
def plot_forecast(
        context_df: pd.DataFrame,
        pred_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_column: str,
        timeseries_id: str,
        id_column: str = "id",
        timestamp_column: str = "timestamp",
        history_length: int = 256,
        title_suffix: str = "",
):
    ts_context = context_df.query(f"{id_column} == @timeseries_id").set_index(timestamp_column)[target_column]
    ts_pred = pred_df.query(f"{id_column} == @timeseries_id and target_name == @target_column").set_index(
        timestamp_column
    )[["0.1", "predictions", "0.9"]]
    ts_ground_truth = test_df.query(f"{id_column} == @timeseries_id").set_index(timestamp_column)[target_column]

    last_date = ts_context.index.max()
    start_idx = max(0, len(ts_context) - history_length)
    plot_cutoff = ts_context.index[start_idx]
    ts_context = ts_context[ts_context.index >= plot_cutoff]
    ts_pred = ts_pred[ts_pred.index >= plot_cutoff]
    ts_ground_truth = ts_ground_truth[ts_ground_truth.index >= plot_cutoff]

    fig = plt.figure(figsize=(12, 3))
    ax = fig.gca()
    ts_context.plot(ax=ax, label=f"historical {target_column}", color="xkcd:azure")
    ts_ground_truth.plot(ax=ax, label=f"future {target_column} (ground truth)", color="xkcd:grass green")
    ts_pred["predictions"].plot(ax=ax, label="forecast", color="xkcd:violet")
    ax.fill_between(
        ts_pred.index,
        ts_pred["0.1"],
        ts_pred["0.9"],
        alpha=0.7,
        label="prediction interval",
        color="xkcd:light lavender",
    )
    ax.axvline(x=last_date, color="black", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")
    ax.set_title(f"{target_column} forecast for {timeseries_id} {title_suffix}")
    # fig.show()
    plt.show()


if __name__ == '__main__':
    # 设置本地模型路径
    MODEL_PATH = "C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Chronos-2"

    # 加载 Chronos-2 管道
    # 推荐使用 GPU 以加速推理，但也支持 CPU

    # pipeline: Chronos2Pipeline = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cuda")

    # 直接从本地路径加载 Chronos-2 管道
    pipeline: Chronos2Pipeline = BaseChronosPipeline.from_pretrained(
        MODEL_PATH,
        device_map="cuda",
        local_files_only=True
    )

    #####  分解炉出口NOX预测场景-数据预处理#########
    # 读取数据并进行填充
    data = pd.read_csv('data/data_eo_kilnNOX.csv')
    data.loc[data["生料喂料反馈量"] < 385, "生料喂料反馈量"] = None
    data = (data
            .assign(time=pd.to_datetime(data['time']))  # 转换时间列
            .set_index('time')  # 设为索引
            .resample('5min')  # 5分钟重采样
            .ffill()  # 前向填充
            .bfill()  # 后向填充
            .reset_index())  # 重置索引
    # data = data.ffill().bfill()  # 前向填充 + 后向填充
    print(f"填充后数据形状: {data.shape}")

    # 分割数据：2025-09-27之前用于微调，之后用于测试
    cutoff_date = '2025-09-27 00:00:00'
    train_data = data[data['time'] < cutoff_date].copy()
    test_data = data[data['time'] >= cutoff_date].copy()

    print(f"微调数据形状 (2025-09-27之前): {train_data.shape}")
    print(f"测试数据形状 (2025-09-27之后): {test_data.shape}")

    # 准备 Chronos-2 格式的数据 - 微调数据
    finetune_context_df = pd.DataFrame()
    finetune_future_df = pd.DataFrame()

    # 为微调数据创建序列（使用2025-09-27之前的数据）
    for i in range(min(len(train_data) - window_size - prediction_length + 1, max_windows)):
        # 提取窗口数据
        window_data = train_data.iloc[i:i + window_size].copy()

        # 创建序列ID
        sequence_id = f"finetune_seq_{i}"

        # 使用数据中已有的时间戳
        if 'time' in train_data.columns:
            timestamps = window_data['time'].values

        # 创建序列数据
        seq_df = pd.DataFrame({
            "id": sequence_id,
            "timestamp": timestamps,
            "target": window_data[Y_name].values
        })

        for covariate in X_name:
            seq_df[covariate] = window_data[covariate].values

        finetune_context_df = pd.concat([finetune_context_df, seq_df], ignore_index=True)

        # 创建未来数据 - 包含要预测的下3个时间点
        future_records = []
        for j in range(1, prediction_length + 1):
            if i + window_size + j - 1 < len(train_data):
                future_index = i + window_size + j - 1
                future_timestamp = train_data['time'].iloc[future_index]
                future_data = train_data.iloc[future_index].copy()

                future_record = {
                    "id": sequence_id,
                    "timestamp": future_timestamp,
                    "target": future_data[Y_name]
                }

                for covariate in X_name:
                    future_record[covariate] = future_data[covariate]

                future_records.append(future_record)

        # 将未来记录添加到future_df
        if future_records:
            future_seq_df = pd.DataFrame(future_records)
            finetune_future_df = pd.concat([finetune_future_df, future_seq_df], ignore_index=True)

    print(f"微调输入数据形状: {finetune_context_df.shape}")
    print(f"微调未来数据形状: {finetune_future_df.shape}")

    # 准备 Chronos-2 格式的数据 - 测试数据（2025-09-27之后）
    test_context_df = pd.DataFrame()
    test_future_df = pd.DataFrame()

    # 为测试数据创建序列
    for i in range(min(len(test_data) - window_size - prediction_length + 1, max_windows)):
        # 提取窗口数据
        window_data = test_data.iloc[i:i + window_size].copy()

        # 创建序列ID
        sequence_id = f"test_seq_{i}"

        # 使用数据中已有的时间戳
        if 'time' in test_data.columns:
            timestamps = window_data['time'].values

        # 创建序列数据
        seq_df = pd.DataFrame({
            "id": sequence_id,
            "timestamp": timestamps,
            "target": window_data[Y_name].values
        })

        for covariate in X_name:
            seq_df[covariate] = window_data[covariate].values

        test_context_df = pd.concat([test_context_df, seq_df], ignore_index=True)

        # 创建未来数据 - 包含要预测的下3个时间点
        future_records = []
        for j in range(1, prediction_length + 1):
            if i + window_size + j - 1 < len(test_data):
                future_index = i + window_size + j - 1
                future_timestamp = test_data['time'].iloc[future_index]
                future_data = test_data.iloc[future_index].copy()

                future_record = {
                    "id": sequence_id,
                    "timestamp": future_timestamp,
                    "target": future_data[Y_name]
                }

                for covariate in X_name:
                    future_record[covariate] = future_data[covariate]

                future_records.append(future_record)

        # 将未来记录添加到future_df
        if future_records:
            future_seq_df = pd.DataFrame(future_records)
            test_future_df = pd.concat([test_future_df, future_seq_df], ignore_index=True)

    print(f"测试输入数据形状: {test_context_df.shape}")
    print(f"测试未来数据形状: {test_future_df.shape}")

    ################# todo 微调模型 ########################
    print("开始微调模型...")

    # 准备微调数据格式
    train_inputs = []
    for item_id, group in finetune_context_df.groupby("id"):
        train_inputs.append({
            "target": group["target"].values,
            "past_covariates": {col: group[col].values for col in X_name},
            # 未来协变量在训练时不需要实际值，但需要声明名称
            "future_covariates": {col: None for col in X_name},
        })

    # 微调模型
    start_time_finetune = time.time()
    finetuned_pipeline = pipeline.fit(
        inputs=train_inputs,
        prediction_length=prediction_length,
        num_steps=200,  # 少量微调步数用于演示
        learning_rate=5e-6,
        batch_size=16,
        logging_steps=20,
    )
    print(f"微调用时: {time.time() - start_time_finetune:.2f}秒")

    ################# todo 使用微调后的模型进行预测 ########################
    target = "target"
    id_column = "id"
    timestamp_column = "timestamp"
    timeseries_id = "test_seq_0"  # 使用测试数据的第一个序列进行可视化

    # 准备测试数据
    test_future_no_target = test_future_df.drop(columns="target")

    # 使用原始模型预测（作为对比）
    print("使用原始模型进行预测...")
    start_time_original = time.time()
    original_pred_df = pipeline.predict_df(
        test_context_df,
        future_df=test_future_no_target,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
        batch_size=100,
    )
    print(f"原始模型预测用时: {time.time() - start_time_original:.2f}秒")

    # 使用微调后的模型预测
    print("使用微调后的模型进行预测...")
    start_time_finetuned = time.time()
    finetuned_pred_df = finetuned_pipeline.predict_df(
        test_context_df,
        future_df=test_future_no_target,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
        batch_size=100,
    )
    print(f"微调模型预测用时: {time.time() - start_time_finetuned:.2f}秒")


    # 计算评估指标
    def calculate_metrics(pred_df, actual_df, id_col, target_col):
        first_step_pred = pred_df.groupby(id_col).first().reset_index()
        first_step_actual = actual_df.groupby(id_col).first().reset_index()

        r2 = r2_score(first_step_actual[target_col], first_step_pred["predictions"])
        mae = mean_absolute_error(first_step_actual[target_col], first_step_pred["predictions"])
        rmse = np.sqrt(mean_squared_error(first_step_actual[target_col], first_step_pred["predictions"]))

        return r2, mae, rmse, first_step_pred, first_step_actual


    # 计算原始模型指标
    r2_original, mae_original, rmse_original, original_first_pred, original_first_actual = calculate_metrics(
        original_pred_df, test_future_df, id_column, target
    )

    # 计算微调模型指标
    r2_finetuned, mae_finetuned, rmse_finetuned, finetuned_first_pred, finetuned_first_actual = calculate_metrics(
        finetuned_pred_df, test_future_df, id_column, target
    )

    print("\n模型性能对比:")
    print(f"原始模型 - R²: {r2_original:.4f}, MAE: {mae_original:.4f}, RMSE: {rmse_original:.4f}")
    print(f"微调模型 - R²: {r2_finetuned:.4f}, MAE: {mae_finetuned:.4f}, RMSE: {rmse_finetuned:.4f}")

    # 保存结果
    original_results_df = pd.DataFrame({
        'time': original_first_actual['timestamp'],
        'sequence_id': original_first_actual[id_column],
        'true_value': original_first_actual[target],
        'pre_Chronos2_original': original_first_pred["predictions"],
    })
    original_results_df.to_csv('data/result/pre_res_chronos_original.csv', index=False)

    finetuned_results_df = pd.DataFrame({
        'time': finetuned_first_actual['timestamp'],
        'sequence_id': finetuned_first_actual[id_column],
        'true_value': finetuned_first_actual[target],
        'pre_Chronos2_finetuned': finetuned_first_pred["predictions"],
    })
    finetuned_results_df.to_csv('data/result/pre_res_chronos_finetuned.csv', index=False)

    # 可视化对比
    print("\n生成可视化对比...")

    # 原始模型可视化
    plot_forecast(
        test_context_df,
        original_pred_df,
        test_future_df,
        id_column=id_column,
        target_column=target,
        timeseries_id=timeseries_id,
        title_suffix="(Original Model)",
    )

    # 微调模型可视化
    plot_forecast(
        test_context_df,
        finetuned_pred_df,
        test_future_df,
        id_column=id_column,
        target_column=target,
        timeseries_id=timeseries_id,
        title_suffix="(Fine-tuned Model)",
    )

    print(f"GPU内存使用后: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
    print("微调实验完成！")