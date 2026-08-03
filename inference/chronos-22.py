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
print(f"GPU内存使用前: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

# 定义目标列
Y_name = "分解炉出口NOX浓度"
X_name = [
    '生料喂料反馈量', '二次风温', '窑头用煤反馈量', '窑电流', '窑尾烟气温度',
    '一段篦速', '5号风机风压',
     '一段篦下压力',
    '窑尾用煤反馈量', "C6落料压力", "分解炉出口温度", "分解炉出口负压"

]

# 设置历史窗口大小
window_size = 96  # 50 100

# 限制窗口数量，加快测试速度
max_windows = 16508 # 16558  16508

prediction_length = 3 # 提前预测的步长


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
    # data = pd.read_csv('data/data_eo_kilnNOX_1.csv')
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
    data = data[data['time'] >= '2025-09-27 00:00:00'] # 2025-09-27 00:00:00

    # # 读取数据 游离氧化钙
    # data = pd.read_csv(r'data\fcao-2.csv')
    # data = data.ffill().bfill()
    # Y_name = "游离氧化钙"
    # X_name = [
    #     '窑头喂煤量', '窑尾喂煤量', '窑电流', '三次风温',
    #          '二次风温', '窑尾烟室温度', '一段篦速','二段篦速', '篦冷机出熟料温度'
    # ]
    # data = (data
    #         .assign(time=pd.to_datetime(data['time']))  # 转换时间列
    #         .set_index('time')  # 设为索引
    #         .resample('2h')  # 5分钟重采样
    #         .ffill()  # 前向填充
    #         .bfill()  # 后向填充
    #         .reset_index())  # 重置索引
    # data = data[data['time'] >= '2025-05-21 00:00:00']  # 2025-09-27 00:00:00

    # 准备 Chronos-2 格式的数据
    context_df = pd.DataFrame()
    future_df = pd.DataFrame()  # 专门用于预测的未来数据

    # 为每个窗口创建一个序列
    for i in range(min(len(data) - window_size - prediction_length + 1, max_windows)):
        # 提取窗口数据
        window_data = data.iloc[i:i + window_size].copy()

        # 创建序列ID
        sequence_id = f"seq_{i:05d}"  # 使用5位数字，不足前面补零，否则顺序可能不对

        # 使用数据中已有的时间戳
        if 'time' in data.columns:
            timestamps = window_data['time'].values

        # 创建序列数据
        seq_df = pd.DataFrame({
            "timestamp": timestamps,
            "item_id": sequence_id,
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
                    "timestamp": future_timestamp,
                    "item_id": sequence_id,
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


    # # ################# todo 单变量预测 ########################
    # # 准备仅包含目标变量的数据（不包含协变量）
    # univariate_context_df = context_df[["item_id", "timestamp", "target"]].copy()
    # print(f"单变量输入数据形状: {univariate_context_df.shape}")
    # print(univariate_context_df.head())
    #
    # # 进行单变量预测 - 每个序列预测未来1个时间点
    # start_time_univariate = time.time()
    # univariate_pred_df = pipeline.predict_df(
    #     univariate_context_df,
    #     prediction_length=1,  # 预测未来1个点
    #     quantile_levels=[0.1, 0.5, 0.9]  # 获取分位数预测
    # )
    # print(f"单变量预测用时: {time.time() - start_time_univariate:.2f}秒")
    # print(f"单变量预测结果形状: {univariate_pred_df.shape}")
    # print(univariate_pred_df.head())
    #
    # # 处理预测结果
    # # 提取点预测值（使用predictions列或0.5分位数）
    # if 'predictions' in univariate_pred_df.columns:
    #     univariate_predictions = univariate_pred_df['predictions'].values
    # else:
    #     univariate_predictions = univariate_pred_df['0.5'].values  # 使用中位数作为点预测
    #
    # # 获取对应的真实值（每个窗口后的第一个值）
    # univariate_true_values = data[Y_name].iloc[window_size:window_size + len(univariate_predictions)].values
    #
    # # 确保长度一致
    # min_length = min(len(univariate_predictions), len(univariate_true_values))
    # univariate_predictions = univariate_predictions[:min_length]
    # univariate_true_values = univariate_true_values[:min_length]
    #
    # # 创建结果DataFrame
    # univariate_results_df = pd.DataFrame({
    #     'index': range(min_length),
    #     'true_value': univariate_true_values,
    #     'pre_chronos2': univariate_predictions
    # })
    #
    # # 保存结果到CSV文件
    # univariate_output_path = 'data/result/pre_res_chronos_univariate.csv'
    # univariate_results_df.to_csv(univariate_output_path, index=False)
    # print(f"单变量预测结果已保存到: {univariate_output_path}")
    #
    # # 计算评估指标
    # r2_univariate = r2_score(univariate_true_values, univariate_predictions)
    # mae_univariate = mean_absolute_error(univariate_true_values, univariate_predictions)
    # rmse_univariate = np.sqrt(mean_squared_error(univariate_true_values, univariate_predictions))
    #
    # print("\nChronos-2 单变量预测效果评估:")
    # print(f"样本数量: {min_length}")
    # print(f"R² Score: {r2_univariate:.4f}")
    # print(f"MAE: {mae_univariate:.4f}")
    # print(f"RMSE: {rmse_univariate:.4f}")
    #
    # # 可视化前500个点的预测结果
    # plt.figure(figsize=(12, 6))
    #
    # # 获取时间点
    # time_points = data['time'].iloc[window_size:window_size + min_length]
    #
    # plt.plot(time_points, univariate_true_values, label='真实值', linewidth=1.5, color='blue')
    # plt.plot(time_points, univariate_predictions, label='预测值', linewidth=1.5, color='red')
    # plt.title('Chronos-2 单变量预测结果')
    # plt.xlabel('时间')
    # plt.ylabel(Y_name)
    # plt.legend()
    # plt.grid(True, alpha=0.3)
    #
    # # 设置日期格式
    # ax = plt.gca()
    # ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    # ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    # plt.gcf().autofmt_xdate()  # 自动旋转日期标签并调整间隔
    #
    # plt.tight_layout()
    # plt.show()
    # # ################# 单变量预测 ########################

    # ################# todo 使用协变量进行预测 ########################

    target = "target"  # 包含要预测值的列名
    # prediction_length = 3  # 提前预测的小时数
    id_column = "item_id"  # 标识不同时间序列（国家/地区）的列
    timestamp_column = "timestamp"  # 包含日期时间信息的列
    timeseries_id = "seq_00050"  # 要可视化的特定时间序列【Windows=100 预测2025-10-01 20:25  seq_14257】

    nox_context_df = context_df.copy()
    nox_test_df = future_df.copy()
    nox_future_df = nox_test_df.drop(columns=target)

    print("nox_future_df", nox_future_df.columns)
    # nox_context_df.to_csv('data/nox_context_df.csv', index=False)

    # Generate predictions with covariates  使用协变量生成预测
    start_time = time.time()
    nox_pred_df = pipeline.predict_df(
        nox_context_df,  # nox_context_df[nox_context_df["item_id"] == "seq_100"]
        future_df=nox_future_df,  # nox_future_df[nox_future_df["item_id"] == "seq_100"]
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
        # batch_size=100,
        # predict_batches_jointly=True,

    )
    print(f"chronos-2 带未来协变量的预测用时：{time.time()-start_time}")
    # 计算平均预测时间
    avg_time_per_sequence = (time.time()-start_time) / (nox_context_df['item_id'].nunique())
    print(f"平均每个序列预测时间: {avg_time_per_sequence:.4f} 秒")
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

    print("\n带future_df 的预测效果评估:")
    print(f"样本数量: {len(first_step_pred)}")
    print(f"R² Score: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'time': first_step_actual['timestamp'],
        'sequence_id': first_step_actual[id_column],  # 使用id_column而不是整个DataFrame
        'true_value': first_step_actual[target],  # 使用target列而不是整个DataFrame
        'pre_Chronos2': first_step_pred["predictions"],  # 使用predictions列
    })
    results_df.to_csv('data/result/pre_res_chronos.csv', index=False) # todo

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
    # 使用已有的结果DataFrame直接绘图全部预测结果
    plt.figure(figsize=(12, 6))
    plt.plot(results_df['true_value'], label='真实值')
    plt.plot(results_df['pre_Chronos2'], label='预测值')
    plt.legend()
    plt.title('Y+协变量')
    plt.show()


    # Compare: forecast without future covariates
    start_time2 = time.time()
    nox_pred_no_cov_df = pipeline.predict_df(
        nox_context_df, # nox_context_df[[id_column, timestamp_column, target]]
        future_df=None,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
        # batch_size=100,
        # predict_batches_jointly=True,
    )
    print(f"chronos-2 不带未来协变量的预测用时2：{time.time() - start_time2}")
    # 计算平均预测时间
    avg_time_per_sequence2 = (time.time()-start_time2) / (nox_context_df['item_id'].nunique())
    print(f"平均每个序列预测时间: {avg_time_per_sequence2:.4f} 秒")
    print(f"GPU内存使用后: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
    # 添加无未来协变量预测的评估指标计算
    # 对无未来协变量预测数据按item_id分组，取每组的第一行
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
    # 保存无未来协变量预测结果 - 新增这部分
    results_no_cov_df = pd.DataFrame({
        'time': first_step_actual['timestamp'],
        'sequence_id': first_step_actual[id_column],
        'true_value': first_step_actual[target],
        'pre_Chronos2': first_step_pred_no_cov["predictions"],
    })
    results_no_cov_df.to_csv('data/result/pre_res_chronos_no_future_cov.csv', index=False)  # 保存无未来协变量结果 # todo

    plot_forecast(
        nox_context_df,
        nox_pred_no_cov_df,
        nox_test_df,
        id_column="item_id",
        target_column=target,
        timeseries_id=timeseries_id,
        title_suffix="(without  future covariates)",
    )

    # 无未来协变量的预测结果
    plt.figure(figsize=(12, 6))
    plt.plot( results_no_cov_df['true_value'], label='真实值')
    plt.plot( results_no_cov_df['pre_Chronos2'], label='预测值')
    plt.legend()
    plt.title('Y+协变量(无未来值)')
    plt.show()

