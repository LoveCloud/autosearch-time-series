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

    ################# todo 单变量预测 ########################
    # 加载长格式的 pandas 数据框
    context_df = pd.read_csv("data/m4_hourly/train.csv")
    print("输入数据框形状:", context_df.shape)
    print(context_df.head())

    pred_df = pipeline.predict_df(context_df, prediction_length=1, quantile_levels=[0.1, 0.5, 0.9])

    print("输出数据框形状:", pred_df.shape)
    print(pred_df.columns)
    print(pred_df.head())

    ################# todo 使用协变量进行预测--能源价格预测 ########################
    ## 使用历史价格以及负荷（Ampirion 负荷预测）和可再生能源发电（光伏+风电预测）的日前预测，预测未来一天的每小时能源价格。############

    # 能源价格预测配置
    target = "target"  # 包含要预测值（能源价格）的列名
    prediction_length = 24  # 提前预测的小时数
    id_column = "id"  # 标识不同时间序列（国家/地区）的列
    timestamp_column = "timestamp"  # 包含日期时间信息的列
    timeseries_id = "DE"  # 要可视化的特定时间序列（德国）

    # 加载历史能源价格和协变量的过去值
    # energy_context_df = pd.read_parquet(
    #     "https://autogluon.s3.amazonaws.com/datasets/timeseries/electricity_price/train.parquet"
    # )
    energy_context_df = pd.read_parquet(
        "data/electricity_price/train.parquet"  # 修改为本地路径
    )
    print(energy_context_df.head())

    # 加载协变量的未来值
    # energy_test_df = pd.read_parquet(
    #     "https://autogluon.s3.amazonaws.com/datasets/timeseries/electricity_price/test.parquet"
    # )
    energy_test_df = pd.read_parquet(
        "data/electricity_price/test.parquet"  # 修改为本地路径
    )
    energy_future_df = energy_test_df.drop(columns=target)
    print(energy_future_df.head())

    # 使用协变量生成预测
    energy_pred_df = pipeline.predict_df(
        energy_context_df,
        future_df=energy_future_df,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
    )
    print(energy_pred_df.head())

    ################# 能源价格预测可视化与对比 ########################
    # 可视化带协变量的预测
    plot_forecast(
        energy_context_df,
        energy_pred_df,
        energy_test_df,
        target_column=target,
        timeseries_id=timeseries_id,
        title_suffix="(with covariates)",
    )

    # VS对比：无协变量的预测
    energy_pred_no_cov_df = pipeline.predict_df(
        energy_context_df[[id_column, timestamp_column, target]],
        future_df=None,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
    )

    plot_forecast(
        energy_context_df,
        energy_pred_no_cov_df,
        energy_test_df,
        target_column=target,
        timeseries_id=timeseries_id,
        title_suffix="(without covariates)",
    )

    #### 对比表明，Chronos-2 在单变量模式下能够做出合理但不够精确的预测。
    # 然而当加入协变量后，Chronos-2 能有效利用负载和可再生能源发电预测数据，从而显著提高了预测准确性。

    ################# todo 零售需求预测 ########################
    # 预测下季度每周门店销售额，使用历史销售数据、历史客流量（Customers）数据，
    # 以及已知的店铺营业状态（Open）、促销期（Promo）、节假日（SchoolHoliday, StateHoliday）等协变量。

    # Retail forecasting configuration
    target = "Sales"  # Column name containing sales values to forecast
    prediction_length = 13  # Number of days to forecast ahead
    id_column = "id"  # Column identifying different products/stores
    timestamp_column = "timestamp"  # Column containing datetime information
    timeseries_id = "1"  # Specific time series to visualize (product/store ID)

    # Load historical sales and past values of covariates
    # sales_context_df = pd.read_parquet(
    #     "https://autogluon.s3.amazonaws.com/datasets/timeseries/retail_sales/train.parquet")
    sales_context_df = pd.read_parquet(
        "data/retail_sales/train.parquet")
    print("sales_context_df.columns", sales_context_df.columns)
    print("sales_context_df", sales_context_df.head())

    # Load future values of covariates
    # sales_test_df = pd.read_parquet("https://autogluon.s3.amazonaws.com/datasets/timeseries/retail_sales/test.parquet")
    sales_test_df = pd.read_parquet("data/retail_sales/test.parquet")
    sales_future_df = sales_test_df.drop(columns=target)
    print("sales_future_df.columns", sales_future_df.columns)
    print("sales_future_df", sales_future_df.head())

    # Generate predictions with covariates
    sales_pred_df = pipeline.predict_df(
        sales_context_df,
        future_df=sales_future_df,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
    )
    print(sales_pred_df.head())

    # Visualize forecast with covariates
    plot_forecast(
        sales_context_df,
        sales_pred_df,
        sales_test_df,
        target_column=target,
        timeseries_id=timeseries_id,
        title_suffix="(with covariates)",
    )

    # Compare: forecast without covariates
    sales_pred_no_cov_df = pipeline.predict_df(
        sales_context_df[[id_column, timestamp_column, target]],
        future_df=None,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column=id_column,
        timestamp_column=timestamp_column,
        target=target,
    )

    plot_forecast(
        sales_context_df,
        sales_pred_no_cov_df,
        sales_test_df,
        target_column=target,
        timeseries_id=timeseries_id,
        title_suffix="(without covariates)",
    )

    # # Chronos-2的单变量预测结果近乎平缓且具有较高不确定性。
    # # 相比之下，包含协变量的预测通过利用促销和节假日信息，能够准确捕捉预测期内真实的销售动态。

    # ################# todo 联合预测的跨学习机制 ########################
    # # Chronos-2 通过设置 `predict_batches_jointly=True` 参数支持**跨学习**功能，
    # # 该参数使模型能够在预测过程中跨批次共享所有时间序列的信息。
    # # 这项特性对于历史数据有限但存在关联关系的多个时间序列预测场景尤其有效。
    #
    # # Example: Enable cross-learning for joint prediction
    # # This assigns the same group ID to all time series, allowing information sharing
    # joint_pred_df = pipeline.predict_df(
    #     context_df,
    #     prediction_length=1,
    #     quantile_levels=[0.1, 0.5, 0.9],
    #     predict_batches_jointly=True,  # Enable cross-learning
    #     batch_size=100,
    # )
    # print("joint_pred_df输出数据框形状:", joint_pred_df.shape)
    # print(joint_pred_df.columns)
    # print(joint_pred_df.head())
    # '''
    #     跨学习的重要注意事项
    #     当使用 predict_batches_jointly=True 时，请牢记以下注意事项：
    #
    #         任务依赖性结果：交叉学习并非总能改进预测效果，对于某些任务反而可能导致性能下降。请针对您的具体使用场景评估此功能。
    #         批次大小依赖性：结果会变得依赖于批次大小。过大的批次规模可能无法带来益处，因为它们会偏离预训练时使用的最大组规模。为获得最佳结果，建议使用约100的批次大小（如论文中所述）。
    #         输入同质性：此功能在处理同质性输入时效果最佳（例如，同一类型的多个单变量时间序列）。混合不同类型的任务可能导致意外行为。
    #         短上下文优势：当单个时间序列的历史上下文有限时，交叉学习最为有效，因为模型能够利用批次中相关序列的模式。
    # '''

    # ################# todo （高级）Numpy/torch API ########################
    # '''
    #     针对高级使用场景，Chronos-2 通过 predict_quantiles 方法提供了更低层级的 numpy/torch API。
    #
    #     predict_quantiles 方法接受以下参数：
    #
    #         inputs：需要预测的时间序列（参见下方格式说明）
    #         prediction_length：需要预测的时间步数
    #         quantile_levels：需要计算的分位数列表
    #
    #     支持两种输入格式：
    #
    #         3D数组：（批次大小, 变量数, 历史长度）——用于无协变量的预测
    #         字典列表：每个字典包含：
    #             target：形状为（历史长度,）或（变量数, 历史长度）的1D或2D数组
    #             past_covariates（可选）：将协变量名称映射到长度为历史长度的1D数组的字典
    #             future_covariates（可选）：将协变量名称映射到长度为预测长度的1D数组的字典
    #
    #
    #     predict_quantiles 和 predict_df 功能特性对比:
    #     +------------------+--------------------------+-----------------------+
    #     | 特性             | predict_quantiles()    | predict_df()            |
    #     +------------------+--------------------------+-----------------------+
    #     | 输入格式         | 数值数组/字典            | DataFrame             |
    #     | 输出格式         | torch.Tensor           | DataFrame             |
    #     | 数据预处理       | 无                      | 自动处理时间戳、ID等  |
    #     | 结果格式化       | 原始数值                 | 带时间戳的完整预测表  |
    #     | 性能            | 更高                    | 有转换开销            |
    #     | 易用性          | 需要数值处理知识           | 对数据分析师友好      |
    #     | 灵活性          | 高（支持复杂协变量）        | 中等                  |
    #     +------------------+--------------------------+-----------------------+
    #
    # '''
    #
    # # Univariate forecasting 单变量预测
    # inputs = np.random.randn(32, 1, 100)
    # quantiles, mean = pipeline.predict_quantiles(
    #     inputs, prediction_length=24, quantile_levels=[0.1, 0.5, 0.9]
    # )
    # print("Univariate output shapes:", quantiles[0].shape, mean[0].shape)
    #
    # # Multivariate forecasting 多变量预测
    # inputs = np.random.randn(32, 3, 512)
    # quantiles, mean = pipeline.predict_quantiles(
    #     inputs, prediction_length=48, quantile_levels=[0.1, 0.5, 0.9]
    # )
    # print("Multivariate output shapes:", quantiles[0].shape, mean[0].shape)
    #
    # # Univariate forecasting with covariates 带有协变量的单变量预测
    # prediction_length = 64
    # inputs = [
    #     {
    #         "target": np.random.randn(200),
    #         "past_covariates": {"temperature": np.random.randn(200), "precipitation": np.random.randn(200)},
    #         "future_covariates": {"temperature": np.random.randn(prediction_length)},
    #     }
    #     for _ in range(16)
    # ]
    # quantiles, mean = pipeline.predict_quantiles(
    #     inputs, prediction_length=prediction_length, quantile_levels=[0.1, 0.5, 0.9]
    # )
    # print("Univariate with covariates output shapes:", quantiles[0].shape, mean[0].shape)
    #
    # # Multivariate forecasting with categorical covariates  带有分类协变量的多变量预测
    # prediction_length = 96
    # inputs = [
    #     {
    #         "target": np.random.randn(2, 1000),
    #         "past_covariates": {
    #             "temperature": np.random.randn(1000),
    #             "weather_type": np.random.choice(["sunny", "cloudy", "rainy"], size=1000),
    #         },
    #         "future_covariates": {
    #             "temperature": np.random.randn(prediction_length),
    #             "weather_type": np.random.choice(["sunny", "cloudy", "rainy"], size=prediction_length),
    #         },
    #     }
    #     for _ in range(10)
    # ]
    # quantiles, mean = pipeline.predict_quantiles(
    #     inputs, prediction_length=prediction_length, quantile_levels=[0.1, 0.5, 0.9]
    # )
    # print("Multivariate with categorical covariates output shapes:", quantiles[0].shape, mean[0].shape)

    # ################# todo （实验性功能）微调 ########################
    # '''
    #     （实验性功能）微调
    #     Chronos-2 支持在您自有数据上进行微调。此为实验性功能，未来版本中可能发生变化。
    #
    #     微调 API
    #     fit 方法接受以下参数：
    #
    #         inputs：用于微调的时间序列（格式与 predict_quantiles 相同）
    #         prediction_length：微调使用的预测时间范围
    #         validation_inputs：可选的验证数据（格式与 inputs 相同）
    #         learning_rate：优化器学习率（默认值：1e-5）
    #         num_steps：训练步数（默认值：1000）
    #         batch_size：训练批次大小（默认值：256）
    #
    #     该方法将返回一个包含微调后模型的新管道。
    # '''
    #
    # # Prepare data for fine-tuning using the retail sales dataset
    # known_covariates = ["Open", "Promo", "SchoolHoliday", "StateHoliday"]
    # past_covariates = ["Customers"]
    #
    # train_inputs = []
    # for item_id, group in sales_context_df.groupby("id"):
    #     train_inputs.append({
    #         "target": group[target].values,
    #         "past_covariates": {col: group[col].values for col in past_covariates + known_covariates},
    #         # Future values of covariates are not used during training.
    #         # However, we need to include their names to indicate that these columns will be available at prediction time
    #         "future_covariates": {col: None for col in known_covariates},
    #     })
    #
    # # Fine-tune the model
    # finetuned_pipeline = pipeline.fit(
    #     inputs=train_inputs,
    #     prediction_length=13,
    #     num_steps=50,  # few fine-tuning steps for a quick demo
    #     learning_rate=1e-5,
    #     batch_size=32,
    #     logging_steps=10,
    # )
    #
    # # Use the fine-tuned model for predictions
    # finetuned_pred_df = finetuned_pipeline.predict_df(
    #     sales_context_df,
    #     future_df=sales_future_df,
    #     prediction_length=13,
    #     quantile_levels=[0.1, 0.5, 0.9],
    #     id_column="id",
    #     timestamp_column="timestamp",
    #     target="Sales",
    # )
    #
    # plot_forecast(
    #     sales_context_df,
    #     finetuned_pred_df,
    #     sales_test_df,
    #     target_column="Sales",
    #     timeseries_id="1",
    #     title_suffix="(fine-tuned)",
    # )
    #
