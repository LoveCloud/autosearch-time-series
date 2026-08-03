# import timesfm
# import numpy as np
# import os
# import matplotlib.pyplot as plt
# 解决中文显示问题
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


# ################    使用TimesFM模型预测   ####################

import timesfm
import numpy as np
import time
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


# 设置本地模型路径
MODEL_PATH = "C:/Users/ai2/PycharmProjects/PythonProject/TimeForecasting/TimesFM"

# 初始化模型 - 使用本地模型文件
tfm = timesfm.TimesFm(
    hparams=timesfm.TimesFmHparams(
        backend="gpu",  # 或 "cpu" 如果没有 GPU
        per_core_batch_size=32,
        horizon_len=1,  # 预测未来一个时间点
        input_patch_len=32,
        output_patch_len=128,
        num_layers=50,
        model_dims=1280,
        use_positional_embedding=False,
        point_forecast_mode="mean"
    ),
    # 使用本地模型文件而不是 Hugging Face 仓库
    checkpoint=timesfm.TimesFmCheckpoint(
        huggingface_repo_id="1",
        local_dir=MODEL_PATH  # 指定本地目录
    ),
)

# 读取数据
data = pd.read_csv('data/data_eo_kilnNOX.csv')  # data_eo_kilnNOX.csv  data_merge
print(data.shape)
# 定义目标列和特征列
Y_name = "分解炉出口NOX浓度"
X_name = [
    '生料喂料反馈量', '二次风温', '窑头用煤反馈量', '窑电流', '窑尾烟气温度',
    # '一段篦速', '5号风机风压', ,
    # '窑头排风机频率反馈', '一段篦下压力',
    '窑尾用煤反馈量', "C6落料压力", "分解炉出口温度", "分解炉出口负压"
]
# 剔除 X Y 任一为空的数据
# data = data.dropna(subset=[Y_name] + X_name, how='any')
data = data.ffill().bfill()
data= data[data["time"]>="2025-09-27 00:00:00"] #
# 重置索引
data = data.reset_index(drop=True)
# 提取目标变量
nox_data = data[Y_name].values

# 设置历史窗口大小
window_size = 96

# =============================================================================
# 方式1：只使用Y值进行预测
# =============================================================================
# print("=" * 50)
# print("方式1：只使用Y值进行预测")
# print("=" * 50)
#
# # 准备预测输入 - 创建多个长度为100的滑动窗口
# forecast_input = []
# true_y = []
# pre_y = []
# for i in range(len(nox_data) - window_size):
#     window = nox_data[i:i + window_size]
#     forecast_input.append(window)
#     true_y.append(nox_data[i + window_size])
#
# # 转换为numpy数组
# forecast_input = [np.array(seq) for seq in forecast_input]
#
# frequency_input = [0] * len(forecast_input)  # 频率标识符
#
# # 进行预测
# start_time = time.time()
# for i in range(0, len(forecast_input)):
#     point_forecast, experimental_quantile_forecast = tfm.forecast(
#         [forecast_input[i]],
#         freq=[0],
#         normalize=True
#     )
#     pre_y.append(point_forecast[0][0])
# print("方式1 耗时：", time.time()-start_time)
# # 提取预测结果
# # predictions_method1 = np.array(point_forecast).flatten()
#
# # 获取对应的真实值（每个窗口后的第一个值）
# # true_values = nox_data[window_size:]
#
# # # 确保长度一致
# # min_length = min(len(predictions_method1), len(true_values))
# # predictions_method1 = predictions_method1[:min_length]
# # true_values_method1 = true_values[:min_length]
#
# # 计算评估指标
# r1 = r2_score(true_y, pre_y)
# mae1 = mean_absolute_error(true_y, pre_y)
# rmse1 = np.sqrt(mean_squared_error(true_y, pre_y))
#
# print("方式1预测效果评估:")
# print(f"R² Score: {r1:.4f}")
# print(f"MAE: {mae1:.4f}")
# print(f"RMSE: {rmse1:.4f}")
#
# plt.figure(figsize=(12, 6))
# plt.plot(true_y, label='真实值')
# plt.plot(pre_y, label='预测值')
# plt.legend()
# plt.title('方式1预测效果评估')
# plt.show()

# =============================================================================
# 方式2：使用Y+协变量进行预测
# =============================================================================
print("\n" + "=" * 50)
print("方式2：使用Y+协变量进行预测")
print("=" * 50)

# 准备协变量数据
dynamic_numerical_covariates = {}

# 为每个特征准备协变量数据
for feature in X_name:
    dynamic_numerical_covariates[feature] = []

    # 提取该特征的所有数据
    feature_data = data[feature].values

    # 为每个窗口准备协变量数据
    for i in range(len(nox_data) - window_size):
        # 协变量需要包含历史数据（与目标变量相同窗口）和未来一个时间点
        # 因为 horizon_len=1，所以需要 window_size + 1 个时间点的协变量数据
        covariate_window = feature_data[i:i + window_size + 1]
        dynamic_numerical_covariates[feature].append(covariate_window)

# 重新准备目标变量输入（与方式1相同）
forecast_input_method2 = []
true_y = []
pre_y = []
timestamps = []  # 新增：存储时间戳
for i in range(len(nox_data) - window_size):
    window = nox_data[i:i + window_size]
    forecast_input_method2.append(window)
    true_y.append(nox_data[i + window_size])
    # 新增：记录每个预测点对应的时间戳
    timestamps.append(data['time'].iloc[i + window_size])

# todo 使用协变量进行预测
start_time2 = time.time()
for i in range(0, len(forecast_input_method2)):
    tmp_cov = {}
    for feature in X_name:
        tmp_cov[feature] = [dynamic_numerical_covariates[feature][i]]

    outputs, xreg_outputs = tfm.forecast_with_covariates(
        inputs=[forecast_input_method2[i]],
        dynamic_numerical_covariates=tmp_cov,
        freq=[0],
        xreg_mode="xreg + timesfm",  # "xreg + timesfm":线性模型预测 → 计算残差 → TimesFM修正残差; "timesfm + xreg":时序预测 → 计算残差 → 线性模型修正
        normalize_xreg_target_per_input=True,
        ridge=0.1,  # 添加一些正则化防止过拟合
    ) # 如果协变量与目标变量的线性关系很强，而时间序列的固有模式较弱，则模式"xreg + timesfm"可能更合适。
    pre_y.append(outputs[0][0])
    # 打印当前进度
    print(f"已处理 {i+1}/{len(forecast_input_method2)} 个样本")
print("方式2 耗时：", time.time() - start_time2)

# 计算评估指标
r2 = r2_score(true_y, pre_y)
mae2 = mean_absolute_error(true_y, pre_y)
rmse2 = np.sqrt(mean_squared_error(true_y, pre_y))

print("方式2预测效果评估:")
print(f"R² Score: {r2:.4f}")
print(f"MAE: {mae2:.4f}")
print(f"RMSE: {rmse2:.4f}")

plt.figure(figsize=(12, 6))
plt.plot(true_y, label='真实值')
plt.plot(pre_y, label='预测值')
plt.legend()
plt.title('方式2预测效果评估')
plt.show()

# 新增：创建结果DataFrame并保存到CSV
results_df = pd.DataFrame({
    'timestamp': timestamps,
    'true_value': true_y,
    'predicted_value': pre_y
})

# 设置时间戳为索引
results_df = results_df.set_index('timestamp')

# 保存到CSV文件
results_df.to_csv('data/result/pred-timesfm-hl.csv', encoding='utf-8-sig')
print("预测结果已保存到 prediction_results_method2.csv")


    # # 比较两种方法
    # print("\n" + "=" * 50)
    # print("方法对比:")
    # print("=" * 50)
    # print(f"R² 提升: {r2 - r1:+.4f}")
    # print(f"MAE 改善: {mae1 - mae2:+.4f} (负值表示变差)")
    # print(f"RMSE 改善: {rmse1 - rmse2:+.4f} (负值表示变差)")



# # =============================================================================
# # 可视化比较结果
# # =============================================================================
# plt.figure(figsize=(15, 10))
#
# # 绘制方式1的结果
# plt.subplot(2, 1, 1)
# plt.plot(true_values_method1[:400], label='真实值', linewidth=2)
# plt.plot(predictions_method1[:400], label='方式1预测值', alpha=0.8)
# plt.title('方式1: 只使用Y值预测')
# plt.legend()
# plt.grid(True, alpha=0.3)
#
# # 绘制方式2的结果（如果成功）
# if predictions_method2 is not None:
#     plt.subplot(2, 1, 2)
#     plt.plot(true_values_method2[:400], label='真实值', linewidth=2)
#     plt.plot(predictions_method2[:400], label='方式2预测值', alpha=0.8)
#     plt.title('方式2: 使用Y+协变量预测')
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#
# plt.tight_layout()
# plt.show()
#
# # =============================================================================
# # 保存结果到CSV文件
# # =============================================================================
# # 获取对应的时间列
# time_values = data["time"].iloc[window_size:window_size + min_length].values
#
# # 创建结果DataFrame
# results_df = pd.DataFrame({
#     'time': time_values,
#     'true_value': true_values_method1,
#     'predicted_method1': predictions_method1,
# })
#
# # 如果方式2成功，添加到DataFrame
# if predictions_method2 is not None:
#     results_df['predicted_method2'] = predictions_method2
#
# # 保存结果到CSV文件
# output_path = 'data/result/pre_res_timesfm.csv'
# results_df.to_csv(output_path, index=False)
# print(f"\n预测结果已保存到: {output_path}")
#
# # 打印数据统计信息
# print("\n数据统计信息:")
# print(f"总样本数: {len(data)}")
# print(f"有效样本数: {len(nox_data)}")
# print(f"预测样本数: {min_length}")
# print(f"窗口大小: {window_size}")
# print(f"特征数量: {len(X_name)}")
