# todo 虚拟环境：C:\Users\ai2\.conda\envs\hltime3

# ################  todo 使用TimesFM2.5模型预测   ####################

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
        max_context=1024, # 最大上下文长度
        max_horizon=256,  # 最大预测步长
        normalize_inputs=True, # 归一化
        use_continuous_quantile_head=True, # 使用连续的分位数
        force_flip_invariance=True, # 强制翻转不变性,保证 TimesFM(aX + b) = a * TimesFM(x) + b 对所有实数a成立
        infer_is_positive=True, #当输入非负时，保证输出也非负
        fix_quantile_crossing=True, # 修复分位数交叉问题
    )
)

# 读取数据 分解炉出口NOX浓度
data = pd.read_csv('data/data_eo_kilnNOX_c.csv')  # data_eo_kilnNOX.csv  data_merge
print(data.shape)
# 定义目标列和特征列
Y_name = "分解炉出口NOX浓度"
X_name = [
    '生料喂料反馈量', '二次风温', '窑头用煤反馈量', '窑电流', '窑尾烟气温度',
    # '一段篦速', '5号风机风压',
    #  '一段篦下压力',
    '窑尾用煤反馈量', "C6落料压力", "分解炉出口温度", "分解炉出口负压"
]
# 剔除 X Y 任一为空的数据
# data = data.dropna(subset=[Y_name] + X_name, how='any')
data.loc[data["生料喂料反馈量"] < 385, "生料喂料反馈量"] = None
data = data.ffill().bfill()
data = data[data["time"] >= "2025-09-27 00:00:00"]  # 只测验一部分尽量连续的数据集
# 重置索引
data = data.reset_index(drop=True)
# 提取目标变量
nox_data = data[Y_name].values

# # 读取数据 游离氧化钙
# data = pd.read_csv(r'data\fcao-2.csv')
# data = data.ffill().bfill()
# Y_name = "游离氧化钙"
# X_name = [
#     '窑头喂煤量', '窑尾喂煤量', '窑电流', '三次风温',
#          '二次风温', '窑尾烟室温度', '一段篦速','二段篦速', '篦冷机出熟料温度'
# ]
# # 提取目标变量
# nox_data = data[Y_name].values


# 设置历史窗口大小
window_size = 96

# # =============================================================================
# # todo 方式1：只使用Y值进行预测
# # =============================================================================
# print("=" * 50)
# print("方式1：只使用Y值进行预测")
# print("=" * 50)
#
# # 准备预测输入 - 创建多个长度为window_size的滑动窗口
# forecast_input = []
# true_y = []
# pre_y = []
# timestamps = []  # 存储时间戳
#
# for i in range(len(nox_data) - window_size):
#     window = nox_data[i:i + window_size]
#     forecast_input.append(window)
#     true_y.append(nox_data[i + window_size])
#     # 记录每个预测点对应的时间戳
#     timestamps.append(data['time'].iloc[i + window_size])
#
# # 进行循环预测
# start_time = time.time()
# for i in range(0, len(forecast_input)):
#     point_forecast, experimental_quantile_forecast = model.forecast(
#         horizon=1,
#         inputs=[forecast_input[i]],
#     )
#     pre_y.append(point_forecast[0][0])
#
#     # 打印当前进度
#     if (i + 1) % 100 == 0:  # 每100个样本打印一次进度
#         print(f"已处理 {i + 1}/{len(forecast_input)} 个样本")
#
# print("方式1 耗时：", time.time() - start_time)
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
# plt.title('方式1-只使用Y值')
# plt.show()
#
# # 保存方式1的预测结果
# results_df_method1 = pd.DataFrame({
#     'time': timestamps,
#     'true_value': true_y,
#     'pre_TF2_5': pre_y
# })
#
# # 设置时间戳为索引
# results_df_method1 = results_df_method1.set_index('timestamp')
#
# # 保存到CSV文件
# results_df_method1.to_csv('data/result/pred-timesfm2.5-method1.csv', encoding='utf-8-sig')
# print("方式1预测结果已保存到 pred-timesfm2.5-method1.csv")

# =============================================================================
# todo 方式2：使用Y+协变量进行预测
# =============================================================================
print("\n" + "=" * 50)
print("方式2：使用Y+协变量进行预测")
print("=" * 50)

# 重新编译模型，需要添加入参return_backcast=True
model.compile(
    timesfm.ForecastConfig(
        max_context=1024, # 最大上下文长度
        max_horizon=256,  # 最大预测步长
        normalize_inputs=True, # 归一化
        use_continuous_quantile_head=True, # 使用连续的分位数
        force_flip_invariance=True, # 强制翻转不变性,保证 TimesFM(aX + b) = a * TimesFM(x) + b 对所有实数a成立
        infer_is_positive=True, #当输入非负时，保证输出也非负
        fix_quantile_crossing=True, # 修复分位数交叉问题
        return_backcast=True,  # 是否返回历史回测值
    )
)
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
timestamps = []  # 存储时间戳
for i in range(len(nox_data) - window_size):
    window = nox_data[i:i + window_size]
    forecast_input_method2.append(window)
    true_y.append(nox_data[i + window_size])
    # 记录每个预测点对应的时间戳
    timestamps.append(data['time'].iloc[i + window_size])

# todo 使用协变量进行循环预测；
start_time2 = time.time()
for i in range(0, len(forecast_input_method2)):
    tmp_cov = {}
    for feature in X_name:
        tmp_cov[feature] = [dynamic_numerical_covariates[feature][i]]
    start_time0 = time.time()
    outputs, xreg_outputs = model.forecast_with_covariates(
        inputs=[forecast_input_method2[i]],
        dynamic_numerical_covariates=tmp_cov,
        xreg_mode="xreg + timesfm",
        # "xreg + timesfm":线性模型预测 → 计算残差 → TimesFM修正残差; "timesfm + xreg":时序预测 → 计算残差 → 线性模型修正
        normalize_xreg_target_per_input=True,
        ridge=0.1,  # 添加一些正则化防止过拟合
    )  # 如果协变量与目标变量的线性关系很强，而时间序列的固有模式较弱，则模式"xreg + timesfm"可能更合适。
    pre_y.append(outputs[0][0])
    print(f"方式2 单次耗时：{(time.time()-start_time0):.4f} 秒")
    # 打印当前进度
    if (i + 1) % 100 == 0:  # 每100个样本打印一次进度
        print(f"已处理 {i + 1}/{len(forecast_input_method2)} 个样本")
# 计算并显示耗时信息
total_time2 = time.time() - start_time2
avg_time2 = total_time2 / len(forecast_input_method2)
print(f"方式2 总耗时：{total_time2:.4f} 秒")
print(f"方式2 平均单次耗时：{avg_time2:.6f} 秒")
print(f"方式2 处理样本数：{len(forecast_input_method2)}")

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
plt.title('方式2-Y+协变量')
plt.show()

# 创建结果DataFrame并保存到CSV
results_df = pd.DataFrame({
    'time': timestamps,
    'true_value': true_y,
    'pre_TF2_5': pre_y
})

# 设置时间戳为索引
results_df = results_df.set_index('time')

# 保存到CSV文件
results_df.to_csv('data/result/pred-timesfm2.5--method2.csv', encoding='utf-8-sig')
print("方式2预测结果已保存到 pred-timesfm2.5--method2.csv")