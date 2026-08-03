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
    # 在预测前后检查GPU使用
    print(f"GPU内存使用前: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")

    MODEL = "moirai-moe"  # model name: choose from {'moirai', 'moirai-moe', 'moirai2'}
    SIZE = "small"  # model size: choose from {'small', 'base', 'large'}
    PDT = 1  # 每次只预测1个时间点
    CTX = 96 # context length: 使用CTX个历史点
    PSZ = "auto"  # patch size
    BSZ = 16 # batch size
    # TEST = 1000  # test set length
    # 确定数据的频率
    freq = '5T'


    # 设置本地模型路径
    MODEL_PATH_MOE = "C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai-MoE"

    # # 读取数据并进行填充
    # df = pd.read_csv('data/data_eo_kilnNOX.csv')
    # # df = pd.read_csv('data/data_eo_kilnNOX_1.csv')
    # df.loc[df["生料喂料反馈量"] < 385, "生料喂料反馈量"] = None
    # df = (df
    #         .assign(time=pd.to_datetime(df['time']))  # 转换时间列
    #         .set_index('time')  # 设为索引
    #         .resample('5min')  # 5分钟重采样
    #         .ffill()  # 前向填充
    #         .bfill()  # 后向填充
    #         .reset_index())  # 重置索引
    # # data = data.ffill().bfill()  # 前向填充 + 后向填充
    # print(f"填充后数据形状: {df.shape}")
    # df = df[df['time'] >= '2025-09-27 00:00:00']  # 2025-09-27 00:00:00

    # 读取数据 游离氧化钙
    df = pd.read_csv(r'data\fcao-2.csv')
    df = df.ffill().bfill()
    Y_name = "游离氧化钙"
    X_name = [
        '窑头喂煤量', '窑尾喂煤量', '窑电流', '三次风温',
             '二次风温', '窑尾烟室温度', '一段篦速','二段篦速', '篦冷机出熟料温度'
    ]
    freq = '2h'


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
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=len(X_name),
        )
    elif MODEL == "moirai-moe":
        model = MoiraiMoEForecast(
            # module=MoiraiMoEModule.from_pretrained(f"Salesforce/moirai-moe-1.0-R-{SIZE}"),
            module=MoiraiMoEModule.from_pretrained(
                "C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/Moirai-MoE"),
            prediction_length=PDT,
            context_length=CTX,
            patch_size=16,  #  Moirai-MoE 用作基本单位的连续时间点的数量
            num_samples=100, # 概率预测，该参数表示它对预测分布进行采样的次数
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
            prediction_length=PDT,
            context_length=CTX,
            target_dim=1,
            feat_dynamic_real_dim=0,  # 此参数对应于已知未来值的动态特征的数量。
            past_feat_dynamic_real_dim=len(X_name),  # 此参数对应于未来值未知的动态特征的数量。
        )

    predictor = model.create_predictor(batch_size=BSZ)

    # 实现滚动预测
    all_predictions = []
    all_targets = []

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

        # 构建输入数据
        window_data = {
            "start":pd.Timestamp(df["time"].iloc[start_idx]), # df.index[start_idx],
            "target": df[Y_name].values[start_idx:end_idx],
            "past_feat_dynamic_real": df[X_name].values[start_idx:end_idx].T,
        }

        # 创建数据集
        ds = ListDataset([window_data], freq=freq)

        # predict进行预测
        start_time0 = time.time()
        forecasts = list(predictor.predict(ds))
        print("单次运行时长：",time.time()-start_time0)

        if forecasts:
            forecast = forecasts[0]
            # 取中位数作为预测值
            median_pred = forecast.quantile(0.5)
            all_predictions.append(median_pred[0])  # 取第一个点
            all_targets.append(df[Y_name].values[i])

    # 转换为numpy数组
    predictions = np.array(all_predictions)
    targets = np.array(all_targets)

    print(f"预测完成! 预测点数: {len(predictions)}")
    total_time = time.time()-start_time
    print(f"model={MODEL},用时{total_time}")
    print(f"model={MODEL},平均用时{total_time/(total_points-CTX)}")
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
    time_index = df['time'].iloc[CTX:CTX + len(predictions)].values  # df.index[CTX:CTX + len(predictions)]
    plt.plot(time_index, targets, label='真实值', color='blue', alpha=0.7)
    plt.plot(time_index, predictions, label='预测值', color='red', alpha=0.7)
    plt.title(f'{MODEL}模型预测')
    plt.xlabel('时间')
    plt.ylabel(Y_name)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)  # 添加这行让x轴标签旋转，避免重叠
    plt.tight_layout()
    plt.show()


    # 保存预测结果
    result_df = pd.DataFrame({
        'time': time_index,
        'true_value': targets,
        'pre_MOE': predictions
    })
    result_df.to_csv(f'data/result/pre-{MODEL}.csv', index=False, encoding='utf-8-sig')
    print(f"预测结果已保存到 'pre-{MODEL}.csv'")