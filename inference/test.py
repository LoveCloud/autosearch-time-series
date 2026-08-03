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
    '窑尾用煤反馈量', "C6落料压力", "分解炉出口温度", "分解炉出口负压"
]


def difference_data(df, columns):
    """对数据进行一阶差分，消除趋势"""
    df_diff = df.copy()
    for col in columns:
        df_diff[col] = df[col].diff()
    return df_diff


def inverse_difference(last_actual, diff_predictions):
    """将差分预测还原为原始值"""
    predictions_restored = []
    current = last_actual

    for diff_pred in diff_predictions:
        current = current + diff_pred
        predictions_restored.append(current)

    return np.array(predictions_restored)


if __name__ == '__main__':
    # 在预测前后检查GPU使用
    print(f"GPU内存使用前: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")

    MODEL = "moirai-moe"  # model name: choose from {'moirai', 'moirai-moe', 'moirai2'}
    SIZE = "small"  # model size: choose from {'small', 'base', 'large'}
    PDT = 1  # 每次只预测1个时间点
    CTX = 48  # context length: 使用CTX个历史点
    PSZ = 8  # patch size
    BSZ = 16  # batch size
    TEST = 1000  # test set length
    # 确定数据的频率
    freq = '5T'

    # 设置本地模型路径
    MODEL_PATH_MOE = "C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai-MoE"

    # 读取数据并进行填充
    df = pd.read_csv('data/data_eo_kilnNOX.csv')
    df.loc[df["生料喂料反馈量"] < 385, "生料喂料反馈量"] = None
    df = (df
          .assign(time=pd.to_datetime(df['time']))  # 转换时间列
          .set_index('time')  # 设为索引
          .resample('5min')  # 5分钟重采样
          .ffill()  # 前向填充
          .bfill()  # 后向填充
          .reset_index())  # 重置索引
    print(f"填充后数据形状: {df.shape}")
    df = df[df['time'] >= '2025-09-27 00:00:00']  # 2025-09-27 00:00:00

    # ========== 方案3：数据预处理改进（差分处理） ==========
    # 对目标变量进行差分处理
    df_diff = difference_data(df, [Y_name])

    # 填充差分后的NaN值（第一个点）
    df_diff = df_diff.fillna(method='bfill')
    print("已完成数据差分处理")
    # =================================================

    # Prepare pre-trained model by downloading model weights from huggingface hub
    if MODEL == "moirai":
        model = MoiraiForecast(
            module=MoiraiModule.from_pretrained("C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai"),
            prediction_length=PDT,
            context_length=CTX,
            patch_size=PSZ,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=len(X_name),
        )
    elif MODEL == "moirai-moe":
        model = MoiraiMoEForecast(
            module=MoiraiMoEModule.from_pretrained(MODEL_PATH_MOE),
            prediction_length=PDT,
            context_length=CTX,
            patch_size=PSZ,
            num_samples=100,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=len(X_name),
        )
    elif MODEL == "moirai2":
        model = Moirai2Forecast(
            module=Moirai2Module.from_pretrained("C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai2"),
            prediction_length=PDT,
            context_length=CTX,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=len(X_name),
        )

    predictor = model.create_predictor(batch_size=BSZ)

    # 实现滚动预测
    all_diff_predictions = []  # 保存差分预测值
    last_actual_values = []  # 保存前一个时间点的实际值（用于还原）
    all_targets = []  # 保存真实目标值

    # 从第CTX个点开始滚动预测到数据末尾
    total_points = len(df)
    print(f"开始滚动预测，总数据点: {total_points}")
    start_time = time.time()

    for i in range(CTX, total_points):
        if i % 100 == 0:
            print(f"预测进度: {i}/{total_points}")

        # 获取当前窗口的数据
        start_idx = i - CTX
        end_idx = i

        # 构建输入数据 - 使用差分数据
        window_data = {
            "start": pd.Timestamp(df["time"].iloc[start_idx]),
            "target": df_diff[Y_name].values[start_idx:end_idx],  # 使用差分目标值
            "past_feat_dynamic_real": df[X_name].values[start_idx:end_idx].T,  # 使用差分协变量
        }

        # 创建数据集
        ds = ListDataset([window_data], freq=freq)

        # predict进行预测
        forecasts = list(predictor.predict(ds))

        if forecasts:
            forecast = forecasts[0]
            # 取中位数作为预测值
            median_pred = forecast.quantile(0.5)
            diff_pred = median_pred[0]  # 这是差分预测值

            all_diff_predictions.append(diff_pred)
            # 保存前一个时间点的实际值用于还原
            last_actual_values.append(df[Y_name].values[i - 1])
            all_targets.append(df[Y_name].values[i])

    # 将差分预测还原为原始值
    predictions = inverse_difference(last_actual_values[0], all_diff_predictions)
    targets = np.array(all_targets)

    print(f"预测完成! 预测点数: {len(predictions)}")
    print(f"model={MODEL},用时{time.time() - start_time}")
    print(f"GPU内存使用后: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")

    # 计算评估指标
    r2 = r2_score(targets, predictions)
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mean_squared_error(targets, predictions))

    print(f"评估指标:")
    print(f"R²: {r2:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # 绘制预测结果
    plt.figure(figsize=(15, 6))

    # 绘图
    time_index = df['time'].iloc[CTX:CTX + len(predictions)].values
    plt.plot(time_index, targets, label='真实值', color='blue', alpha=0.7, linewidth=1)
    plt.plot(time_index, predictions, label='预测值', color='red', alpha=0.7, linewidth=1)
    plt.title(f'{MODEL}模型预测 (差分处理) - R²={r2:.4f}')
    plt.xlabel('时间')
    plt.ylabel(Y_name)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # 保存预测结果
    result_df = pd.DataFrame({
        'time': time_index,
        'true_value': targets,
        'pre_MOE': predictions
    })
    result_df.to_csv(f'data/result/pre-{MODEL}-diff.csv', index=False, encoding='utf-8-sig')
    print(f"预测结果已保存到 'pre-{MODEL}-diff.csv'")