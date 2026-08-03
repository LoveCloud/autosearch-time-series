import os
import time

# 如果可用，仅使用 1 个 GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from chronos import BaseChronosPipeline, Chronos2Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.dates as mdates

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


# 定义目标列和特征列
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
    print(f"GPU内存使用前: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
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
    data = data[data['time'] >= '2025-10-08 00:00:00']  # 2025-09-27 00:00:00

    # 准备 Chronos-2 格式的数据
    context_df = pd.DataFrame()
    future_df = pd.DataFrame()  # 专门用于预测的未来数据

    # 为每个窗口创建一个序列
    for i in range(min(len(data) - window_size - prediction_length + 1, max_windows)):
        # 提取窗口数据
        window_data = data.iloc[i:i + window_size].copy()

        # 创建序列ID
        sequence_id = f"seq_{i}"

        # 使用数据中已有的时间戳
        if 'time' in data.columns:
            timestamps = window_data['time'].values

        # 创建序列数据
        seq_df = pd.DataFrame({
            "item_id": sequence_id,
            "timestamp": timestamps,
            "target": window_data[Y_name].values
        })

        for covariate in X_name:
            seq_df[covariate] = window_data[covariate].values

        context_df = pd.concat([context_df, seq_df], ignore_index=True)

        # 创建未来数据 - 包含要预测的下3个时间点
        future_records = []
        for j in range(1, prediction_length + 1):  # 预测未来prediction_length个时间点
            if i + window_size + j - 1 < len(data):
                future_index = i + window_size + j - 1
                future_timestamp = data['time'].iloc[future_index]
                future_data = data.iloc[future_index].copy()  # 添加目标列

                future_record = {
                    "item_id": sequence_id,
                    "timestamp": future_timestamp,
                    "target": future_data[Y_name]
                }

                for covariate in X_name:
                    future_record[covariate] = future_data[covariate]

                future_records.append(future_record)

        # 将未来记录添加到future_df
        if future_records:
            future_seq_df = pd.DataFrame(future_records)
            future_df = pd.concat([future_df, future_seq_df], ignore_index=True)

    print(f"Chronos-2 输入数据形状: {context_df.shape}")
    print(f"唯一序列数量: {context_df['item_id'].nunique()}")
    print(context_df.head())
    print(f"Chronos-2 future_df 输入数据形状: {future_df.shape}")

    # ################# todo 使用协变量进行预测 - 改为循环预测 ########################

    target = "target"  # 包含要预测值的列名
    # prediction_length = 3  # 提前预测的小时数
    id_column = "item_id"  # 标识不同时间序列（国家/地区）的列
    timestamp_column = "timestamp"  # 包含日期时间信息的列
    timeseries_id = "seq_10"  # 要可视化的特定时间序列 【Windows=50 预测2025-10-01 20:25  seq_14307】   【Windows=100 预测2025-10-01 20:25  seq_14257】

    nox_context_df = context_df.copy()
    nox_test_df = future_df.copy()
    nox_future_df = nox_test_df.drop(columns=target)

    print("nox_future_df", nox_future_df.columns)
    # nox_context_df.to_csv('data/nox_context_df.csv', index=False)

    # 获取所有唯一的序列ID
    unique_ids = nox_context_df['item_id'].unique()
    print(f"总共有 {len(unique_ids)} 个序列需要预测")

    # 循环预测每个序列 - 使用协变量
    all_predictions = []
    start_time = time.time()

    for seq_id in unique_ids:
        # 提取当前序列的历史数据
        seq_context = nox_context_df[nox_context_df['item_id'] == seq_id]

        # 提取当前序列的未来协变量数据
        seq_future = nox_future_df[nox_future_df['item_id'] == seq_id]

        # 对单个序列进行预测
        starttime0 =time.time()
        seq_pred = pipeline.predict_df(
            seq_context,
            future_df=seq_future,
            prediction_length=prediction_length,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column=id_column,
            timestamp_column=timestamp_column,
            target=target,
            # predict_batches_jointly=True,
        )
        print("danci", time.time() - starttime0)
        all_predictions.append(seq_pred)

        # 可选：显示进度
        if len(all_predictions) % 100 == 0:
            print(f"已完成 {len(all_predictions)}/{len(unique_ids)} 个序列的预测")

    # 合并所有预测结果
    nox_pred_df = pd.concat(all_predictions, ignore_index=True)

    print(f"chronos-2 循环预测用时：{time.time() - start_time}")
    print(f"GPU内存使用后: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
    print(nox_pred_df.head())
    print(nox_pred_df.shape)

    # 计算第一步预测的评估指标
    # 对预测数据按item_id分组，取每组的第一行
    first_step_pred = nox_pred_df.groupby(id_column).first().reset_index()

    # 对真实数据按item_id分组，取每组的第一行
    first_step_actual = nox_test_df.groupby(id_column).first().reset_index()
    print(first_step_pred.columns)

    # 计算评估指标
    r2 = r2_score(first_step_actual[target], first_step_pred["predictions"])
    mae = mean_absolute_error(first_step_actual[target], first_step_pred["predictions"])
    rmse = np.sqrt(mean_squared_error(first_step_actual[target], first_step_pred["predictions"]))

    print("\n带未来协变量future_df的预测效果评估:")
    print(f"样本数量: {len(first_step_pred)}")
    print(f"R² Score: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'timestamp': first_step_actual['timestamp'],
        'sequence_id': first_step_actual[id_column],
        'actual_value': first_step_actual[target],
        'predicted_value': first_step_pred["predictions"],

    })
    results_df.to_csv('data/result/pre_res_chronos2.csv', index=False)

    # Visualize forecast with covariates
    plot_forecast(
        nox_context_df,
        nox_pred_df,
        nox_test_df,
        id_column="item_id",
        target_column=target,
        timeseries_id=timeseries_id,
        title_suffix="(with covariates)",
    )

    ############################ todo 循环预测每个序列 - 不使用未来协变量#######################
    print("执行不使用未来协变量")
    all_predictions_no_cov = []
    start_time2 = time.time()

    for seq_id in unique_ids:
        # 提取当前序列的历史数据
        seq_context = nox_context_df[nox_context_df['item_id'] == seq_id]

        # 对单个序列进行预测（不使用未来协变量）
        seq_pred = pipeline.predict_df(
            seq_context,
            future_df=None,
            prediction_length=prediction_length,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column=id_column,
            timestamp_column=timestamp_column,
            target=target,
        )

        all_predictions_no_cov.append(seq_pred)

        # 可选：显示进度
        if len(all_predictions_no_cov) % 100 == 0:
            print(f"已完成 {len(all_predictions_no_cov)}/{len(unique_ids)} 个序列的无未来协变量预测")

    # 合并所有预测结果
    nox_pred_no_cov_df = pd.concat(all_predictions_no_cov, ignore_index=True)

    print(f"chronos-2 future_df=None的循环预测用时：{time.time() - start_time2}")
    print(f"GPU内存使用后: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")

    # 添加无未来协变量预测的评估指标计算
    first_step_pred_no_cov = nox_pred_no_cov_df.groupby(id_column).first().reset_index()

    # 计算无协变量预测的评估指标
    r2_no_cov = r2_score(first_step_actual[target], first_step_pred_no_cov["predictions"])
    mae_no_cov = mean_absolute_error(first_step_actual[target], first_step_pred_no_cov["predictions"])
    rmse_no_cov = np.sqrt(mean_squared_error(first_step_actual[target], first_step_pred_no_cov["predictions"]))

    print("\n future_df=None 预测效果评估:")
    print(f"样本数量: {len(first_step_pred_no_cov)}")
    print(f"R² Score: {r2_no_cov:.4f}")
    print(f"MAE: {mae_no_cov:.4f}")
    print(f"RMSE: {rmse_no_cov:.4f}")

    # 对比两种方法的性能
    print("\n预测方法对比:")
    print(f"带协变量预测 - R²: {r2:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")
    print(f"无未来协变量预测 - R²: {r2_no_cov:.4f}, MAE: {mae_no_cov:.4f}, RMSE: {rmse_no_cov:.4f}")

    # 保存无未来协变量预测结果
    results_no_cov_df = pd.DataFrame({
        'timestamp': first_step_actual['timestamp'],
        'sequence_id': first_step_actual[id_column],
        'actual_value': first_step_actual[target],
        'predicted_value': first_step_pred_no_cov["predictions"],
    })
    results_no_cov_df.to_csv('data/result/pre_res_chronos2_no_future_cov.csv', index=False)

    plot_forecast(
        nox_context_df,
        nox_pred_no_cov_df,
        nox_test_df,
        id_column="item_id",
        target_column=target,
        timeseries_id=timeseries_id,
        title_suffix="(without future covariates)",
    )