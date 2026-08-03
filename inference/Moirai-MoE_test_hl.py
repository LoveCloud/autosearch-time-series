# todo 虚拟环境：C:\Users\ai2\.conda\envs\hltime2

import torch
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from gluonts.dataset.pandas import PandasDataset
from gluonts.dataset.common import ListDataset
from gluonts.dataset.split import split
from huggingface_hub import hf_hub_download
import warnings
import random
import time

from uni2ts.eval_util.plot import plot_single
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule

warnings.filterwarnings('ignore')

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

Y_name = "分解炉出口NOX浓度"
X_name = [
    '生料喂料反馈量', '二次风温', '窑头用煤反馈量', '窑电流', '窑尾烟气温度',
    # '一段篦速', '5号风机风压',
    #  '一段篦下压力',
    '窑尾用煤反馈量', "C6落料压力", "分解炉出口温度", "分解炉出口负压"
]


if __name__ == '__main__':

    MODEL = "moirai-moe"  # model name: choose from {'moirai', 'moirai-moe', 'moirai2'}
    SIZE = "small"  # model size: choose from {'small', 'base', 'large'}
    PDT = 1  # 每次只预测1个时间点
    CTX = 100  # context length: 使用CTX个历史点
    PSZ = 16  # patch size
    BSZ = 32  # batch size
    TEST = 1000  # test set length

    # 设置本地模型路径
    MODEL_PATH_MOE = "C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai-MoE"

    # 读取数据
    # df = pd.read_csv("data/data_eo_kilnNOX - 副本.csv", index_col=0, parse_dates=True)
    # df = df[[Y_name] + X_name]
    # print(f"数据形状: {df.shape}")
    # print(df.head())

    # 读取数据并进行填充
    # data = pd.read_csv('data/data_eo_kilnNOX.csv')
    # data.loc[data["生料喂料反馈量"] < 385, "生料喂料反馈量"] = None
    # df = (data
    #         .assign(time=pd.to_datetime(data['time']))  # 转换时间列
    #         .set_index('time')  # 设为索引
    #         .resample('5min')  # 5分钟重采样
    #         .ffill()  # 前向填充
    #         .bfill()  # 后向填充
    #         .reset_index())  # 重置索引
    #
    # df = df[[Y_name] + X_name]
    # df = df[df['time'] >= '2025-09-27 00:00:00']  # 2025-09-27 00:00:00
    # print(f"数据形状: {df.shape}")

    df = pd.read_csv('data/data_eo_kilnNOX.csv')
    # df.loc[df["生料喂料反馈量"] < 385, "生料喂料反馈量"] = None
    df = (df
            .assign(time=pd.to_datetime(df['time']))  # 转换时间列
            .set_index('time')  # 设为索引
            .resample('5min')  # 5分钟重采样
            .ffill()  # 前向填充
            .bfill()  # 后向填充
            .reset_index())  # 重置索引
    # data = data.ffill().bfill()  # 前向填充 + 后向填充
    # df.dropna(inplace=True)
    # df.index = range(len(df))
    print(f"填充后数据形状: {df.shape}")
    # df = df[df['time'] >= '2025-09-27 00:00:00']  # 2025-09-27 00:00:00


    # 确定数据的频率
    freq = '5T'

    # Prepare pre-trained model by downloading model weights from huggingface hub
    if MODEL == "moirai":
        model = MoiraiForecast(
            # module=MoiraiModule.from_pretrained(f"Salesforce/moirai-1.1-R-{SIZE}"),
            module=MoiraiModule.from_pretrained("C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai"),
            prediction_length=PDT,
            context_length=CTX,
            patch_size=PSZ,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=1,
            past_feat_dynamic_real_dim=len(X_name),
        )
    elif MODEL == "moirai-moe":
        model = MoiraiMoEForecast(
            # module=MoiraiMoEModule.from_pretrained(f"Salesforce/moirai-moe-1.0-R-{SIZE}"),
            module=MoiraiMoEModule.from_pretrained(MODEL_PATH_MOE, local_files_only=True),
            prediction_length=PDT,
            context_length=CTX,
            patch_size=16,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=0,  # ds.num_feat_dynamic_real,
            past_feat_dynamic_real_dim=len(X_name),  # ds.num_past_feat_dynamic_real,
        )
    elif MODEL == "moirai2":
        model = Moirai2Forecast(
            # module=Moirai2Module.from_pretrained(
            #     f"Salesforce/moirai-2.0-R-small",
            # ),
            module=Moirai2Module.from_pretrained("C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai2"),
            prediction_length=100,
            context_length=1680,
            target_dim=1,
            feat_dynamic_real_dim=0,  # ds.num_feat_dynamic_real,
            past_feat_dynamic_real_dim=len(X_name),  # ds.num_past_feat_dynamic_real,
        )
    # # 创建模型 - 使用Moirai-MoE
    # model = MoiraiMoEForecast(
    #     module=MoiraiMoEModule.from_pretrained(MODEL_PATH_MOE),
    #     prediction_length=PDT,
    #     context_length=CTX,
    #     patch_size=16,
    #     num_samples=100,
    #     target_dim=1,
    #     feat_dynamic_real_dim=0,
    #     past_feat_dynamic_real_dim=0,
    # )

    predictor = model.create_predictor(batch_size=BSZ)

    # 实现滚动预测
    all_predictions = []
    all_targets = []

    # 从第CTX个点开始滚动预测到数据末尾
    total_points = len(df)
    print(f"开始滚动预测，总数据点: {total_points}")

    for i in range(CTX, total_points):
        if i % 100 == 0:
            print(f"预测进度: {i}/{total_points}")

        # 获取当前窗口的数据
        start_idx = i - CTX
        end_idx = i

        # 构建输入数据
        window_data = {
            "start": pd.Timestamp(df["time"].iloc[start_idx]),
            "target": df[Y_name].values[start_idx:end_idx],
            "feat_dynamic_real": df[X_name].values[end_idx].reshape(-1,1),
            "past_feat_dynamic_real": df[X_name].values[start_idx:end_idx].T,
        }

        # 创建数据集
        ds = ListDataset([window_data], freq=freq)

        # predict进行预测
        forecasts = list(predictor.predict(ds))

        if forecasts:
            forecast = forecasts[0]
            # 取中位数作为预测值
            mean_pred = forecast.mean
            all_predictions.append(mean_pred[0])  # 取第一个点
            all_targets.append(df[Y_name].values[i])

    # 转换为numpy数组
    predictions = np.array(all_predictions)
    targets = np.array(all_targets)

    print(f"预测完成! 预测点数: {len(predictions)}")

    # 计算评估指标
    r2 = r2_score(targets, predictions)
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mean_squared_error(targets, predictions))

    print(f"评估指标:")
    print(f"R²: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # 绘制预测结果
    plt.figure(figsize=(15, 10))

    # 绘制完整的时间序列对比
    plt.subplot(2, 1, 1)
    time_index = df.index[CTX:CTX + len(predictions)]
    plt.plot(time_index, targets, label='真实值', color='blue', alpha=0.7)
    plt.plot(time_index, predictions, label='预测值', color='red', alpha=0.7)
    plt.title(f'Moirai-MoE模型滚动预测结果 (R2={r2:.4f})')
    plt.xlabel('时间')
    plt.ylabel(Y_name)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 绘制散点图
    plt.subplot(2, 1, 2)
    plt.scatter(targets, predictions, alpha=0.6)
    plt.plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--', lw=2)
    plt.xlabel('真实值')
    plt.ylabel('预测值')
    plt.title('预测值 vs 真实值散点图')
    plt.grid(True, alpha=0.3)

    # 添加统计信息文本框
    textstr = f'R2 = {r2:.4f}\nMAE = {mae:.4f}\nRMSE = {rmse:.4f}\n样本数 = {len(predictions)}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='top', bbox=props)

    plt.tight_layout()
    plt.show()

    # 绘制部分区域的详细对比（前1000个点）
    if len(predictions) > 1000:
        plt.figure(figsize=(15, 6))
        end_idx = min(1000, len(predictions))
        partial_time = time_index[:end_idx]
        partial_targets = targets[:end_idx]
        partial_predictions = predictions[:end_idx]

        plt.plot(partial_time, partial_targets, label='真实值', color='blue', linewidth=1)
        plt.plot(partial_time, partial_predictions, label='预测值', color='red', linewidth=1, alpha=0.8)
        plt.title('Moirai-MoE模型滚动预测结果 (前1000个点)')
        plt.xlabel('时间')
        plt.ylabel(Y_name)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    # 保存预测结果
    result_df = pd.DataFrame({
        '时间': time_index,
        '真实值': targets,
        '预测值': predictions
    })
    result_df.to_csv('data/result/pre-moirai-moe.csv', index=False, encoding='utf-8-sig')
    print("预测结果已保存到 '滚动预测结果.csv'")