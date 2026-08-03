"""
时序模型微调 - 快速参考与配置文件

这个文件包含了各种场景下的推荐配置
"""

# ============= 配置模板 =============

# 1. 股票/汇率预测配置
STOCK_PRICE_CONFIG = {
    'name': '股票/汇率价格预测',
    'model': 'Transformer 或 Informer',
    'data_requirements': {
        'lookback': 120,  # 120天历史数据
        'lookforward': 10,  # 预测未来10天
        'frequency': 'D',  # 日频
        'min_samples': 5000,
    },
    'data_prep': {
        'missing_value_method': 'linear',
        'outlier_method': 'clip',
        'normalization': 'minmax',
        'features': [
            'close',  # 收盘价
            'volume',  # 成交量
            'rsi',  # 相对强弱指标
            'macd',  # MACD指标
            'time_features'  # 时间特征
        ]
    },
    'finetune': {
        'strategy': 'layer_wise',
        'lr': 1e-4,
        'batch_size': 32,
        'epochs': 50,
        'patience': 10,
    },
    'eval_metrics': ['MAE', 'RMSE', 'MAPE', 'DA']
}

# 2. 电力/能源负荷预测配置
POWER_LOAD_CONFIG = {
    'name': '电力/能源负荷预测',
    'model': 'TimesNet 或 Prophet',
    'data_requirements': {
        'lookback': 168,  # 7天 * 24小时
        'lookforward': 24,  # 预测未来1天
        'frequency': 'H',  # 小时频
        'min_samples': 2000,
    },
    'data_prep': {
        'missing_value_method': 'linear',
        'outlier_method': 'median',
        'normalization': 'zscore',
        'features': [
            'load',  # 负荷
            'temperature',  # 温度
            'humidity',  # 湿度
            'is_weekend',  # 是否周末
            'holiday_flag',  # 假期标记
            'hour_sin', 'hour_cos',  # 小时周期编码
            'dayofweek_sin', 'dayofweek_cos'  # 周几周期编码
        ]
    },
    'finetune': {
        'strategy': 'layer_wise',
        'lr': 1e-3,
        'batch_size': 64,
        'epochs': 100,
        'patience': 20,
    },
    'eval_metrics': ['MAE', 'RMSE', 'MAPE', 'R²']
}

# 3. 流量/PV预测配置
TRAFFIC_CONFIG = {
    'name': '流量/页面浏览预测',
    'model': 'LSTM + 注意力机制',
    'data_requirements': {
        'lookback': 90,  # 90天历史
        'lookforward': 30,  # 预测30天
        'frequency': 'D',  # 日频
        'min_samples': 1000,
    },
    'data_prep': {
        'missing_value_method': 'forward',
        'outlier_method': 'clip',
        'normalization': 'robust',
        'features': [
            'pv',  # 页面浏览
            'uv',  # 独立访客
            'session',  # 会话数
            'bounce_rate',  # 跳出率
            'campaign_flag',  # 营销活动标记
            'month_sin', 'month_cos',  # 月周期
            'dayofweek_sin', 'dayofweek_cos'  # 周几周期
        ]
    },
    'finetune': {
        'strategy': 'adapter',
        'lr': 1e-2,
        'batch_size': 16,
        'epochs': 30,
        'patience': 5,
    },
    'eval_metrics': ['MAPE', 'R²']
}

# 4. 传感器数据预测配置
SENSOR_CONFIG = {
    'name': '传感器数据预测',
    'model': 'Transformer 或 Informer',
    'data_requirements': {
        'lookback': 1440,  # 24小时 * 60分钟
        'lookforward': 360,  # 6小时
        'frequency': 'T',  # 分钟频
        'min_samples': 10000,
    },
    'data_prep': {
        'missing_value_method': 'linear',
        'outlier_method': 'robust',
        'normalization': 'zscore',
        'features': [
            'temperature',
            'pressure',
            'humidity',
            'co2',
            'noise_level',
            'rolling_mean_60',  # 60分钟滑动均值
            'rolling_std_60'  # 60分钟滑动方差
        ]
    },
    'finetune': {
        'strategy': 'lora',  # 资源受限，使用LoRA
        'lr': 1e-3,
        'batch_size': 128,
        'epochs': 20,
        'patience': 8,
    },
    'eval_metrics': ['MAE', 'RMSE']
}

# ============= 快速选择指南 =============

QUICK_START_GUIDE = """
时序模型微调 - 30秒快速开始

第1步: 确定你的数据特征
  □ 数据量少(<1000)        → 用Prophet或LSTM
  □ 数据量中(1000-5000)    → 用LSTM/GRU/TimesNet
  □ 数据量大(>5000)        → 用Transformer/Informer
  □ 有强季节性             → 加时间特征编码
  □ 多变量/关联强           → 用Transformer注意力

第2步: 准备数据
  ✓ 处理缺失值 (线性插值)
  ✓ 处理异常值 (IQR或3σ)
  ✓ 添加时间特征 (sin/cos编码周期)
  ✓ 添加统计特征 (滑动窗口)
  ✓ 归一化/标准化 (用训练集统计量)
  ✓ 时间顺序划分 (不能随机!)

第3步: 选择微调策略
  • 数据足够(>5000): 全量微调 (Full Fine-tuning)
  • 数据中等(1000-5000): 层级微调 (Layer-wise)
  • 数据少(<1000): 适配器/LoRA微调

第4步: 配置超参数
  • 学习率: 从1e-4开始，逐步调整
  • Batch Size: 16-32 (防止过拟合)
  • Epochs: 20-50 (使用早停)
  • Patience: 5-10 (早停耐心值)

第5步: 训练与评估
  ✓ 监控训练/验证损失
  ✓ 检查梯度是否正常
  ✓ 计算MAE/RMSE/MAPE等指标
  ✓ 对比不同微调策略

第6步: 部署
  ✓ 保存最佳模型
  ✓ 定期重训模型
  ✓ 监测预测漂移
"""

# ============= 故障排查表 =============

TROUBLESHOOTING = {
    '问题1: 损失下降缓慢': {
        '可能原因': [
            '学习率过低',
            '数据预处理不足',
            '模型容量不足'
        ],
        '解决方案': [
            '增大学习率（5倍尝试）',
            '检查数据是否已正确归一化',
            '增加隐层单元数'
        ]
    },
    '问题2: 快速过拟合': {
        '可能原因': [
            '训练数据太少',
            '模型太复杂',
            '正则化不足'
        ],
        '解决方案': [
            '增加数据或数据增强',
            '使用更小的模型',
            '增加dropout, 增大weight_decay'
        ]
    },
    '问题3: 梯度爆炸': {
        '可能原因': [
            '学习率过高',
            '权重初始化不当',
            '序列太长'
        ],
        '解决方案': [
            '降低学习率',
            '使用梯度剪裁 (grad_clip=1.0)',
            '减少lookback长度'
        ]
    },
    '问题4: 显存不足': {
        '可能原因': [
            'batch_size过大',
            'lookback太长',
            '模型太大'
        ],
        '解决方案': [
            '减小batch_size',
            '减小序列长度',
            '使用梯度累积或混合精度训练'
        ]
    },
    '问题5: 验证集误差大': {
        '可能原因': [
            '训练/验证分布不一致',
            '缺乏外部特征',
            '数据泄露'
        ],
        '解决方案': [
            '检查数据划分是否正确',
            '添加更多外部特征',
            '确保缩放参数只用训练集'
        ]
    }
}

# ============= 推荐工具链 =============

TOOL_CHAIN = {
    '数据处理': {
        'pandas': '数据加载和处理',
        'numpy': '数值计算',
        'scikit-learn': '数据预处理和指标',
        'scipy': '信号处理',
    },
    '模型框架': {
        'PyTorch': '灵活、广泛使用',
        'TensorFlow/Keras': '简化API、易用',
        'JAX': '高性能、研究友好',
    },
    '时序专用': {
        'statsmodels': 'Prophet、ARIMA等',
        'NeuralForecast': '多种神经网络模型',
        'Darts': '多变量时序库',
        'GluonTS': '亚马逊深度学习时序库',
    },
    '自动化': {
        'AutoGluon': '自动选择与调参',
        'Ray Tune': '分布式超参数调优',
        'Optuna': '贝叶斯超参数优化',
    },
    '可视化': {
        'matplotlib': '基础绘图',
        'plotly': '交互式可视化',
        'seaborn': '统计绘图',
    }
}

# ============= 性能对标 =============

PERFORMANCE_BENCHMARKS = {
    '股票预测': {
        'Prophet': {'MAE': 0.85, 'RMSE': 1.2, 'MAPE': 2.3},
        'LSTM': {'MAE': 0.72, 'RMSE': 0.95, 'MAPE': 1.8},
        'Transformer': {'MAE': 0.68, 'RMSE': 0.88, 'MAPE': 1.6},
    },
    '电力负荷': {
        'Prophet': {'MAE': 120, 'RMSE': 150, 'MAPE': 3.2},
        'LSTM': {'MAE': 95, 'RMSE': 120, 'MAPE': 2.5},
        'TimesNet': {'MAE': 88, 'RMSE': 110, 'MAPE': 2.1},
    },
    '流量预测': {
        'Prophet': {'MAPE': 15, 'R²': 0.78},
        'LSTM': {'MAPE': 8, 'R²': 0.88},
        'Transformer': {'MAPE': 6, 'R²': 0.92},
    }
}

# ============= 代码片段库 =============

CODE_SNIPPETS = {
    '快速加载数据': """
import pandas as pd
import numpy as np

df = pd.read_csv('data.csv', parse_dates=['date'])
df.sort_values('date', inplace=True)
df.set_index('date', inplace=True)
print(f"Data shape: {df.shape}")
    """,

    '快速归一化': """
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df[['target']])
# 反归一化
df_original = scaler.inverse_transform(df_scaled)
    """,

    '创建序列': """
def create_sequences(data, lookback, lookforward):
    X, y = [], []
    for i in range(len(data) - lookback - lookforward):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback:i+lookback+lookforward])
    return np.array(X), np.array(y)

X, y = create_sequences(df.values, lookback=96, lookforward=24)
    """,

    '快速训练': """
import torch
from torch.utils.data import DataLoader, TensorDataset

loader = DataLoader(
    TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y)),
    batch_size=32, shuffle=True
)

for epoch in range(num_epochs):
    for X_batch, y_batch in loader:
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
    """,

    '快速评估': """
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
r2 = 1 - (np.sum((y_true - y_pred)**2) / np.sum((y_true - y_true.mean())**2))

print(f"MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.2f}%, R²: {r2:.4f}")
    """
}

# ============= 打印辅助信息 =============

if __name__ == "__main__":
    print("\n" + "="*70)
    print("时序模型微调 - 快速参考")
    print("="*70)

    print("\n" + QUICK_START_GUIDE)

    print("\n" + "="*70)
    print("推荐配置")
    print("="*70)

    for config_name, config in [
        ('股票预测', STOCK_PRICE_CONFIG),
        ('电力负荷', POWER_LOAD_CONFIG),
        ('流量预测', TRAFFIC_CONFIG),
        ('传感器', SENSOR_CONFIG)
    ]:
        print(f"\n【{config['name']}】")
        print(f"  模型: {config['model']}")
        print(f"  lookback: {config['data_requirements']['lookback']}")
        print(f"  lookforward: {config['data_requirements']['lookforward']}")
        print(f"  微调策略: {config['finetune']['strategy']}")
        print(f"  学习率: {config['finetune']['lr']}")

    print("\n" + "="*70)
    print("工具推荐")
    print("="*70)

    for category, tools in TOOL_CHAIN.items():
        print(f"\n{category}:")
        for tool, desc in tools.items():
            print(f"  • {tool}: {desc}")

    print("\n" + "="*70)
    print("故障排查")
    print("="*70)

    for problem, solutions in TROUBLESHOOTING.items():
        print(f"\n{problem}")
        print(f"  原因: {', '.join(solutions['可能原因'])}")
        print(f"  解决: {', '.join(solutions['解决方案'][:1])}")

    print("\n" + "="*70)
    print("性能对标 (仅供参考)")
    print("="*70)

    for task, results in PERFORMANCE_BENCHMARKS.items():
        print(f"\n{task}:")
        for model, metrics in results.items():
            print(f"  {model}: {metrics}")

    print("\n" + "="*70)
