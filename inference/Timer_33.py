# -*- coding: utf-8 -*-

# todo 虚拟环境：C:\Users\ai2\.conda\envs\hltime_timer

# # ###################  todo Timer 3.0 模型  thuml/sundial-base-128m #################



# # ###################  todo Timer 3.0 模型  thuml/sundial-base-128m  单变量 #################
#
# -*- coding: utf-8 -*-
import warnings
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings, os, math
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')


# 1. 检查设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. 加载数据
print("加载数据...")
# 请确保路径正确
data = pd.read_csv('data/data_eo_kilnNOX.csv')

# 数据预处理
data.loc[data["生料喂料反馈量"] < 385, "生料喂料反馈量"] = None
data = (data
        .assign(time=pd.to_datetime(data['time']))
        .set_index('time')
        .resample('5min')
        .ffill()
        .bfill()
        .reset_index())
data = data[data['time'] >= '2025-09-27 00:00:00'].reset_index(drop=True)

# 3. 准备单变量数据 (Sundial 是单变量模型)
target_column = '分解炉出口NOX浓度'
print(f"目标变量: {target_column}")
series_data = data[target_column].values.astype(np.float32)

# 4. 加载模型
print("\n加载 Sundial 模型...")
model_path = r"C:\Users\ai2\PycharmProjects\PythonProject\TimeForecasting\Sundial"
try:
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float32  # 强制使用 float32 避免类型冲突
    ).to(device)
except OSError:
    print("本地路径加载失败，尝试从 HuggingFace 加载...")
    model = AutoModelForCausalLM.from_pretrained(
        'thuml/sundial-base-128m',
        trust_remote_code=True,
        torch_dtype=torch.float32
    ).to(device)

model.eval()

# 5. 设置参数
lookback_length = 128  # 建议增加长度，Sundial 这种大模型在长窗口下表现更好(例如 2880)，96太短可能导致Patch切分问题
forecast_horizon = 1  # 预测步长
num_samples = 10  # 采样次数

true_values = []
predictions = []

print(f"\n开始滚动预测 (Lookback: {lookback_length})...")

# 为了演示，只取最后 100 个点进行测试，避免跑太久
start_index = len(series_data) - 3000
if start_index < lookback_length:
    start_index = lookback_length

for i in range(start_index, len(series_data) - forecast_horizon):
    # 1. 准备输入: [Batch=1, Seq_Len]
    # 取出历史窗口数据
    history_seq = series_data[i - lookback_length: i]

    # 转为 Tensor 并移至 GPU
    input_tensor = torch.tensor(history_seq).unsqueeze(0).to(device)  # Shape: [1, lookback_length]

    # 2. 获取真实值
    true_val = series_data[i]

    # 3. 预测
    with torch.no_grad():
        # 注意：Sundial 的 generate 通常不需要太复杂的参数，保持简单
        # 它返回的是 [Batch, Input_Len + Output_Len] 或者 [Batch, Num_Samples, Input_Len + Output_Len]
        output = model.generate(
            input_tensor,
            max_new_tokens=forecast_horizon,
            num_samples=num_samples,
            temperature=0.1,  # 降低随机性
            top_k=5,  # 限制采样范围
            revin=True  # 开启 RevIN 标准化
        )

    # 4. 提取预测结果
    # 输出通常包含历史+预测。我们需要截取最后的部分。
    # 假设 output 维度是 [Batch, Num_Samples, Total_Len]
    if output.dim() == 3:
        # 取所有样本的均值，取最后一个时间步
        # output shape: [1, num_samples, lookback + horizon]
        pred_val = output[0, :, -1].mean().item()
    else:
        # output shape: [1, lookback + horizon]
        pred_val = output[0, -1].item()

    predictions.append(pred_val)
    true_values.append(true_val)

    if (i - start_index) % 10 == 0:
        print(f"Step {i}/{len(series_data)}: True={true_val:.2f}, Pred={pred_val:.2f}")

# 6. 评估
print("\n评估结果:")
mae = mean_absolute_error(true_values, predictions)
mse = mean_squared_error(true_values, predictions)
r2 = r2_score(true_values, predictions)

print(f"MAE: {mae:.4f}")
print(f"RMSE: {np.sqrt(mse):.4f}")
print(f"R2: {r2:.4f}")

# 7. 绘图
plt.figure(figsize=(12, 6))
plt.plot(true_values, label='真实值 (True)', color='black')
plt.plot(predictions, label='预测值 (Pred)', color='red', linestyle='--')
plt.title(f'Sundial 预测结果 (NOX浓度) - R2: {r2:.2f}')
plt.legend()
plt.show()