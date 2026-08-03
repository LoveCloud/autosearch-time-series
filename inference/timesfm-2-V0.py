# import timesfm
# import numpy as np
# import os
# import matplotlib.pyplot as plt
# # 解决中文显示问题
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
# plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
#
#
# # 设置本地模型路径
# MODEL_PATH = "C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/TimesFM"
#
# # 初始化模型 - 使用本地模型文件
# tfm = timesfm.TimesFm(
#     hparams=timesfm.TimesFmHparams(
#         backend="gpu",  # 或 "cpu" 如果没有 GPU
#         per_core_batch_size=32,
#         horizon_len=1,
#         input_patch_len=32,
#         output_patch_len=128,
#         num_layers=50,
#         model_dims=1280,
#         use_positional_embedding=False,
#     ),
#     # 使用本地模型文件而不是 Hugging Face 仓库
#     checkpoint=timesfm.TimesFmCheckpoint(
#         huggingface_repo_id="1" ,
#         local_dir=MODEL_PATH  # 指定本地目录
#     ),
# )
#
# # 准备输入数据
# forecast_input = [
#     np.sin(np.linspace(0, 20, 100)),
#     np.sin(np.linspace(0, 20, 200)),
#     np.sin(np.linspace(0, 20, 400)),
# ]
# frequency_input = [0, 1, 2]  # 频率标识符
#
#
# # 进行预测
# point_forecast, experimental_quantile_forecast = tfm.forecast(
#     forecast_input,
#     freq=frequency_input,
# )
#
# print("点预测结果:", point_forecast)
# print("分位数预测结果:", experimental_quantile_forecast)





##############  todo TimesFM-2.5 ##################
import torch
import numpy as np
import timesfm
from timesfm.timesfm_2p5.timesfm_2p5_torch import TimesFM_2p5_200M_torch

# remote download and load
# model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", torch_compile=True)

# local load
model = TimesFM_2p5_200M_torch.from_pretrained(
    pretrained_model_name_or_path="C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/TimesFM-2.5",
    torch_compile=True,
    local_files_only=True
)

model.compile(
    timesfm.ForecastConfig(
        max_context=2048, # 最大上下文长度
        max_horizon=2048,  # 最大预测步长
        normalize_inputs=True, # 归一化
        use_continuous_quantile_head=True, # 使用连续的分位数
        force_flip_invariance=True, # 强制翻转不变性,保证 TimesFM(aX + b) = a * TimesFM(x) + b 对所有实数a成立
        infer_is_positive=True, #当输入非负时，保证输出也非负
        fix_quantile_crossing=True, # 修复分位数交叉问题
    )
)
point_forecast, quantile_forecast = model.forecast(
    horizon=12,
    inputs=[
        np.linspace(0, 1, 100), #  # 输入序列1: 0到1的100个等间距点
        np.sin(np.linspace(0, 20, 67)), # 输入序列2: 正弦波序列
    ],  # Two dummy inputs
)
print(point_forecast.shape)  # (2, 12)
print(point_forecast)
print(quantile_forecast.shape)  # (2, 12, 10): mean, then 10th to 90th quantiles.

# # 加载TimesFM 2.5模型
# model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
#
# # 配置预测参数
# model.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=256))
#
# # 使用协变量进行预测
# cov_forecast, ols_forecast = model.forecast_with_covariates(
#     inputs=historical_data,
#     dynamic_numerical_covariates={"gen_forecast": generation_forecast},
#     dynamic_categorical_covariates={"week_day": weekday_data},
#     static_categorical_covariates={"country": country_codes},
#     xreg_mode="xreg + timesfm"
# )



