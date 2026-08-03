
#
# # Use Python 3.10 and this transformers==4.40.1 for stable compatibility
# # pip install transformers==4.40.1

import torch
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM
# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# ###################  todo Timer-XL 模型  thuml/timer-base-84m #################
# # load model and dataset
# # model = AutoModelForCausalLM.from_pretrained('thuml/timer-base-84m', trust_remote_code=True)
# # df = pd.read_csv("https://raw.githubusercontent.com/WenWeiTHU/TimeSeriesDatasets/refs/heads/main/ETT-small/ETTh2.csv")
#
# model = AutoModelForCausalLM.from_pretrained(
#     r"C:\Users\ai2\PycharmProjects\PythonProject\TimeForecasting\Timer-XL",  # ← 本地路径
#     trust_remote_code=True
# )
# df = pd.read_csv("data/ETTh2.csv")
#
# # perpare input
# lookback_length = 1440      # support the maximum context length up to 2880
# seqs = torch.tensor(df["OT"][:lookback_length]).unsqueeze(0).float()
#
# # generate forecast
# prediction_length = 96     # forecast the next 96 timestamps, supporting maximum prediction length encompassed in the context length
# output = model.generate(seqs, max_new_tokens=prediction_length)
# print(output.shape)
#
# # plot the prediction
# plt.figure(figsize=(12, 4))
# plt.plot(df["OT"][:lookback_length + prediction_length], color="limegreen", label="Groundtruth")
# plt.plot(range(lookback_length, lookback_length + prediction_length), output[0], color="tomato", label="Prediction")
# plt.plot(df["OT"][:lookback_length], color="royalblue", label="Lookback")
# plt.legend()
# plt.grid()
# plt.show()


# ###################  todo Timer 3.0 模型  thuml/sundial-base-128m #################
# import torch
# from transformers import AutoModelForCausalLM
#
# # load pretrain model
# # supports different lookback/forecast lengths
#
# # model = AutoModelForCausalLM.from_pretrained('thuml/sundial-base-128m', trust_remote_code=True)
# model = AutoModelForCausalLM.from_pretrained(
#     r"C:\Users\ai2\PycharmProjects\PythonProject\TimeForecasting\Sundial",  # ← 本地路径
#     trust_remote_code=True
# )
# # prepare input
# batch_size, lookback_length = 1, 2880
# seqs = torch.randn(batch_size, lookback_length)
#
# # Note that Sundial can generate multiple probable predictions
# forecast_length = 96
# num_samples = 20 # 每个输入序列生成的预测样本数（用于估计分布）
#
# output = model.generate(seqs, max_new_tokens=forecast_length, num_samples=num_samples)
#
# # use raw predictions for mean/quantiles/confidence-interval estimation
# print(output.shape)
# print(output)

###################  todo Timer-XL 模型   虚拟环境 hltime_timer-xl #################
import torch
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'OpenLTM')))

from OpenLTM.models import timer_xl
import time

# init the args of pre-trained Timer-XL
args = argparse.Namespace()
args.input_token_len = 96
args.output_token_len = 96
args.d_model = 1024
args.n_heads = 8
args.e_layers = 8
args.d_ff = 2048
args.dropout = 0.1
args.activation = 'relu'
args.use_norm = True
args.flash_attention = True
args.covariate = True
args.output_attention = True

model = timer_xl.Model(args)
model = model.to('cuda')

# download the checkpoint from https://cloud.tsinghua.edu.cn/f/01c35ca13f474176be7b/
model.load_state_dict(torch.load('checkpoint.pth'))

df = pd.read_csv(r'data\data_bx_ban.csv') # 清洗
# df = pd.read_csv(r'data\干燥机数据_all.csv') # 未清洗
# df['一区风机总电流'] = df["一区东风机电流"] + df["一区西风机电流"]
df.rename(columns={'时间': 'time'}, inplace=True)
# 简单清洗
#df.loc[df["生料喂料反馈量"] < 384, "生料喂料反馈量"] = None
df = df.ffill().bfill()
#df = df[df["time"] >= "2026-05-19 00:00:00"].reset_index(drop=True)
df = df[(df["time"] >= "2026-05-24 00:00:00") & (df["time"] <= "2026-05-29 00:00:00")].reset_index(drop=True)
all_timestamps = df['time'].values
df = df[['干燥机一区出口温度1', '主传速度', '湿板单重', '水膏比', '主蒸汽压力',
         '干燥机一区进口温度', '纸浆水', '蒸汽温度', '一区风机总电流']]

# df = df[['干燥机一区出口温度1',  '湿板单重', '水膏比', '主蒸汽压力',
#           '蒸汽温度', '一区风机总电流']] # 删减协变量
# df = df[['干燥机二区出口温度',  '湿板单重', '水膏比', '主蒸汽压力',
#           '蒸汽温度', '一区风机总电流','二区风机总电流','干燥机一区出口温度1','干燥机二区进口温度']] # 明显滞后

# df = pd.read_csv(r'data\fcao-2.csv')
# df = df.ffill().bfill()
# df = df[['游离氧化钙', '窑头喂煤量', '窑尾喂煤量', '窑电流', '三次风温',
#          '二次风温', '窑尾烟室温度', '一段篦速','二段篦速', '篦冷机出熟料温度']]

# df.pop('time')
df.index = range(len(df))
lookback_length = 96    # support the maximum context length up to 2880
# generate forecast
prediction_length = 1     # forecast the next 96 timestamps, supporting maximum prediction length encompassed in the context length
true_list = []
pred_list = []
total_time = 0  # 用于累加总耗时
time_list = [] # 【新增步骤 2】: 用于存储对应的时间戳

for i in range(0, len(df) - lookback_length):
    start_time =   time.time()
    # tmp_df = df['分解炉出口NOX浓度'][i:i+lookback_length]
    tmp_df = df[i:i + lookback_length]
    # tmp_df = df['游离氧化钙'][i:i + lookback_length]
    numpy_array = tmp_df.values
    tmp_df.index = range(len(tmp_df))
    # y = df['分解炉出口NOX浓度'][i:i+lookback_length]
    # y = torch.tensor(y.values).unsqueeze(0).float().to('cuda')
    # cov_v = torch.tensor(numpy_array[:, 1:]).unsqueeze(0).float().to('cuda')
    input = torch.tensor(numpy_array).unsqueeze(0).float().to('cuda')
    # input = torch.tensor(tmp_df).unsqueeze(0).float().to('cuda')
    # output =  model(input, None, None)
    output = model(input, None, None)
    pred = output[0][:, 0, 0].squeeze().detach().cpu().numpy()
    true_list.append(df['干燥机一区出口温度1'][i+lookback_length])
    # true_list.append(df['游离氧化钙'][i + lookback_length])
    single_time = time.time() - start_time
    total_time += single_time

    avg_time = total_time / (i + 1)  # i+1表示当前已完成的迭代次数
    # 打印耗时信息
    print(f"第{i + 1}次 - 单次耗时: {single_time:.4f}s")
    pred_list.append(pred)
    # 既然我们预测的是 target_index 这一时刻的值，就取这一时刻的时间
    time_list.append(all_timestamps[i+lookback_length])
avg_time = total_time / (len(df)-lookback_length)
print(f"平均耗时: {avg_time:.4f}s")

r2 = r2_score(true_list, pred_list)
mse = mean_squared_error(true_list, pred_list)
rmse = np.sqrt(mse)
mae = mean_absolute_error(true_list, pred_list)
print("=" * 50)
print("模型性能评估:")
print("=" * 50)
print(f"R² : {r2:.6f}")
print(f"均方误差 (MSE): {mse:.6f}")
print(f"均方根误差 (RMSE): {rmse:.6f}")
print(f"平均绝对误差 (MAE): {mae:.6f}")
print("=" * 50)
# ================= 保存CSV (新增功能) =================
print("正在保存结果到 CSV...")
result_df = pd.DataFrame({
    'time': time_list,
    'true_value': true_list,
    'prediction': pred_list
})
result_df.to_csv('data/result/pre_tem.csv', index=False, encoding='utf-8-sig')
plt.plot(true_list, color="limegreen", label="Groundtruth")
plt.plot(pred_list, color="tomato", label="Prediction")

# plt.plot(input.squeeze().detach().numpy())
#
# plt.plot(output.squeeze().detach().numpy())
#
#
#
# plt.figure(figsize=(12, 4))
# plt.plot(df["分解炉出口NOX浓度"][:lookback_length + prediction_length], color="limegreen", label="Groundtruth")
# plt.plot(range(lookback_length, lookback_length + prediction_length), pred, color="tomato", label="Prediction")
# plt.plot(df["分解炉出口NOX浓度"][:lookback_length], color="royalblue", label="Lookback")
plt.legend()
plt.grid()
plt.show()


