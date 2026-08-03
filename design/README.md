# 时序模型微调完整调研与实现

## 📋 项目概述

本项目提供了时序模型微调的完整工作流指南，包括：
- ✅ 数据准备与预处理
- ✅ 模型选择与对比
- ✅ 微调策略详解
- ✅ 完整的Python实现代码
- ✅ 典型场景配置

**最后更新**: 2026年8月  
**版本**: 1.0

---

## 📁 项目结构

```
time-model-finetune/
├── 时序模型微调调研报告.md          # 完整调研报告（强烈推荐先读）
├── 01_数据准备.py                  # 数据处理完整代码
├── 02_模型微调.py                  # 微调训练完整代码
├── 03_配置与参考.py                # 快速参考与配置
└── README.md                        # 本文件
```

---

## 🚀 快速开始（5分钟）

### 1️⃣ 理解核心概念

从这个决策树开始：

```
你有多少数据?
├─ < 500条:       使用 Prophet 或 LSTM + 小batch
├─ 500-5000:      使用 LSTM/GRU/TimesNet + 层级微调
└─ > 5000:        使用 Transformer/Informer + 适配器微调
```

### 2️⃣ 准备数据

```python
from 01_数据准备 import TimeSeriesDataPreparer

# 初始化
preparer = TimeSeriesDataPreparer(df, target_col='value', date_col='date')

# 关键步骤
preparer.handle_missing_values(method='linear')
preparer.handle_outliers(method='clip')
preparer.add_time_features()
preparer.add_statistical_features()
preparer.normalize(method='minmax')

# 创建序列
X, y = preparer.create_sequences(lookback=96, lookforward=24)
data_split = preparer.train_test_split(X, y)
```

### 3️⃣ 微调模型

```python
from 02_模型微调 import LSTMTimeSeriesModel, FineTuneManager

# 创建模型
model = LSTMTimeSeriesModel(input_size=7, hidden_size=64)
manager = FineTuneManager(model)

# 训练
results = manager.train(
    train_loader=train_loader,
    val_loader=val_loader,
    num_epochs=50,
    lr=1e-4,
    patience=10,
    finetune_strategy='layer_wise'  # 或 'full', 'adapter'
)
```

### 4️⃣ 评估效果

```python
from 02_模型微调 import calculate_metrics

y_pred = manager.predict(X_test)
metrics = calculate_metrics(y_test, y_pred)

print(f"MAE: {metrics['MAE']:.4f}")
print(f"RMSE: {metrics['RMSE']:.4f}")
print(f"MAPE: {metrics['MAPE']:.2f}%")
print(f"R²: {metrics['R²']:.4f}")
```

---

## 📊 模型选择对比

| 模型 | 数据需求 | 速度 | 长期依赖 | 季节性 | 推荐场景 |
|------|--------|------|---------|--------|---------|
| **Prophet** | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐ | ⭐⭐⭐⭐⭐ | 商业数据、强季节性 |
| **LSTM** | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | 标准时序预测 |
| **GRU** | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | 资源受限 |
| **Transformer** | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 大数据、复杂模式 |
| **Informer** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 长序列预测 ⭐推荐 |
| **TimesNet** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 平衡方案 ⭐推荐 |

---

## 🔧 微调策略对比

### 4种微调策略

| 策略 | 冻结比例 | 训练时间 | 过拟合风险 | 数据需求 | 适用场景 |
|------|---------|---------|----------|---------|---------|
| **全量微调** | 0% | 慢 | 高 | 多(>5000) | 大数据集 |
| **层级微调** | 渐进 | 中等 | 低 | 中(1000-5000) | 标准场景 ⭐推荐 |
| **适配器** | 95%+ | 快 | 极低 | 少(<1000) | 小数据集 |
| **LoRA** | 99%+ | 很快 | 极低 | 少(<1000) | 资源限制 |

### 层级微调流程（推荐）

```
阶段1: 冻结编码器 (1-5个epoch)
    - 只训练预测头和解码器
    - 学习率: 1e-2
    
      ↓
      
阶段2: 解冻部分编码器 (5-15个epoch)
    - 解冻最后4层
    - 学习率: 1e-3
    
      ↓
      
阶段3: 全量解冻 (15-50个epoch)
    - 训练所有层
    - 学习率: 1e-4
    - 使用早停机制
```

---

## 📈 数据准备最佳实践

### 关键步骤顺序

```
1. 数据验证
   ├─ 检查缺失率 (应<5%)
   ├─ 检查异常值 (应<3%)
   └─ 检查时间连续性
   
2. 缺失值处理
   ├─ 缺失<2%: 线性插值
   ├─ 缺失2-5%: Kalman/MICE
   └─ 缺失>10%: 滑动平均/季节分解
   
3. 异常值处理
   ├─ 检测: IQR / 3σ / Isolation Forest
   └─ 处理: clip / median / drop
   
4. 特征工程
   ├─ 时间特征 (sin/cos编码周期性)
   ├─ 统计特征 (滑动窗口)
   └─ 外部特征 (如可得)
   
5. 归一化/标准化
   ├─ 选择方法 (MinMax/Z-score/Robust)
   └─ ⚠️ 仅用训练集计算参数!
   
6. 序列化
   ├─ 设置lookback (1-4个周期)
   ├─ 设置lookforward (0.1-0.5倍lookback)
   └─ 时间顺序划分 (⚠️ 不能随机!)
```

### 验证清单

- [ ] 缺失率 ≤ 5%
- [ ] 异常值已处理
- [ ] 特征已工程化
- [ ] 数据已归一化
- [ ] 用训练集计算缩放参数 ✓
- [ ] 时间顺序划分 ✓
- [ ] 包含≥2个完整周期 ✓

---

## 🎯 典型场景推荐

### 场景1: 股票/汇率预测
```
模型: Informer / Transformer
lookback: 120天
lookforward: 10天
微调策略: 全量或层级
特征: 日K线 + 技术指标 + 时间编码
```

### 场景2: 电力负荷预测
```
模型: TimesNet / Prophet
lookback: 168小时 (1周)
lookforward: 24小时 (1天)
微调策略: 层级微调
特征: 小时数据 + 温度 + 假期标记
```

### 场景3: 流量/PV预测
```
模型: LSTM / Transformer
lookback: 90天
lookforward: 30天
微调策略: 适配器微调
特征: 日数据 + 营销活动标记
```

### 场景4: 传感器数据预测
```
模型: Transformer / Informer
lookback: 1440分钟 (1天)
lookforward: 360分钟 (6小时)
微调策略: LoRA微调
特征: 多维传感器数据 + 统计特征
```

---

## ⚠️ 常见陷阱

| 陷阱 | 影响 | 解决 |
|------|------|------|
| 数据泄露 (全局统计量) | 高估性能 | 仅用训练集 |
| 随机划分 | 破坏时间关系 | 时间顺序划分 |
| 异常值直接删除 | 丧失信息 | 保留并标记 |
| 过多特征工程 | 过拟合 | 特征选择 |
| 学习率不合适 | 收敛缓慢/不稳定 | 从1e-4开始调整 |
| 模型太大 | 过拟合 | 与数据量匹配 |

---

## 📖 超参数快速参考

### 关键超参数设置

```python
# 数据参数
lookback: 96              # 1-4个完整周期
lookforward: 24           # 0.1-0.5倍lookback
batch_size: 16-32         # 小一点避免过拟合

# 优化参数
learning_rate: 1e-4       # 对于微调，1e-4 ~ 1e-3
optimizer: AdamW          # 推荐AdamW而非Adam
weight_decay: 1e-4        # L2正则化

# 训练参数
max_epochs: 50            # 20-50
patience: 10              # 早停耐心值
gradient_clip: 1.0        # 防止梯度爆炸
warmup_epochs: 2-3        # 学习率预热

# 正则化参数
dropout: 0.2-0.5          # 增加防止过拟合
dropout_increase: 0.05    # 如果过拟合，递增

# 学习率衰减
lr_decay: 0.9-0.95        # 每个epoch乘以该因子
decay_frequency: 5-10     # 多少个epoch后衰减一次
```

---

## 🛠️ 故障排查

### 问题1: 损失下降缓慢

**检查清单**:
- [ ] 学习率太低? (尝试5倍增加)
- [ ] 数据未归一化? (检查输入范围)
- [ ] 模型容量不足? (增加隐层单元)

### 问题2: 快速过拟合

**检查清单**:
- [ ] 数据太少? (增加数据或增强)
- [ ] 模型太复杂? (减少层数或单元)
- [ ] 正则化不足? (增加dropout和weight_decay)

### 问题3: 显存不足

**解决方案**:
1. 减小batch_size (16→8)
2. 减小lookback长度
3. 使用梯度累积
4. 尝试混合精度训练 (amp)

### 问题4: NaN损失

**检查清单**:
- [ ] 学习率太高? (降低10倍)
- [ ] 梯度爆炸? (添加梯度剪裁)
- [ ] 异常值未处理? (重新检查数据)

---

## 📚 推荐资源

### 学术论文
- **Informer**: Zhou et al., 2021 - "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting"
- **TimesNet**: Wu et al., 2023 - "TimesNet: Redesigning Transformers for Time Series Forecasting"
- **Transformer**: Vaswani et al., 2017 - "Attention is All You Need"

### 开源项目
- Informer官方: https://github.com/zhouhaoyi/Informer
- Hugging Face时序模型: https://huggingface.co/models?pipeline_tag=time-series-forecasting
- NeuralForecast: https://github.com/Nixtla/neuralforecast

### 库与框架
- **数据处理**: pandas, numpy, scikit-learn
- **深度学习**: PyTorch, TensorFlow
- **时序预测**: statsmodels, darts, gluonts
- **自动优化**: AutoGluon, Ray Tune, Optuna

---

## 💡 关键建议

### Do's ✅
- ✅ 时间顺序划分数据
- ✅ 用训练集计算缩放参数
- ✅ 监控训练和验证损失
- ✅ 使用早停机制
- ✅ 尝试多个微调策略
- ✅ 定期保存最佳模型
- ✅ 在测试集上最终评估

### Don'ts ❌
- ❌ 随机划分时序数据
- ❌ 使用全局统计量 (数据泄露)
- ❌ 忽视季节性和趋势
- ❌ 过度拟合小规模数据
- ❌ 只看训练损失
- ❌ 直接删除异常值
- ❌ 在验证集上超参数调优

---

## 📞 技术支持

如有问题，按以下顺序检查：

1. **阅读完整报告**: `时序模型微调调研报告.md`
2. **查看示例代码**: `01_数据准备.py`, `02_模型微调.py`
3. **参考快速指南**: `03_配置与参考.py`
4. **检查故障排查**: 本文件下方的常见问题

---

## 📝 更新日志

| 版本 | 日期 | 更新内容 |
|------|------|---------|
| 1.0 | 2026-08 | 初始发布，包含完整指南和代码 |

---

## 📄 文件说明

### 1. 时序模型微调调研报告.md
- **内容**: 完整的调研报告
- **长度**: ~8000字
- **涵盖**: 模型对比、数据准备、微调策略、最佳实践
- **适合**: 想深入了解的用户

### 2. 01_数据准备.py
- **功能**: 时序数据完整处理
- **包含**: TimeSeriesDataPreparer类
- **方法**: 
  - `handle_missing_values()` - 缺失值处理
  - `handle_outliers()` - 异常值处理
  - `normalize()` - 归一化
  - `create_sequences()` - 序列创建
  - `train_test_split()` - 数据划分
- **使用**: `python 01_数据准备.py`

### 3. 02_模型微调.py
- **功能**: 模型微调和训练
- **包含**: 
  - `LSTMTimeSeriesModel` - LSTM模型
  - `TransformerTimeSeriesModel` - Transformer模型
  - `FineTuneManager` - 微调管理器
- **方法**:
  - `freeze_encoder()` / `unfreeze_encoder()` - 层冻结/解冻
  - `train()` - 完整训练循环
  - `predict()` - 预测
- **使用**: `python 02_模型微调.py`

### 4. 03_配置与参考.py
- **功能**: 配置模板和快速参考
- **包含**:
  - 4个典型场景配置
  - 快速开始指南
  - 故障排查表
  - 工具链推荐
  - 代码片段库
- **使用**: `python 03_配置与参考.py`

---

## 🎓 学习路径

**初级** (1-2天)
1. 读本README和快速开始部分
2. 运行`01_数据准备.py`示例
3. 理解数据处理流程

**中级** (3-5天)
1. 读完整调研报告
2. 运行`02_模型微调.py`示例
3. 尝试不同微调策略

**高级** (1-2周)
1. 在自己的数据上运行完整流程
2. 尝试多个模型和配置
3. 优化超参数
4. 部署到生产环境

---

**祝你使用愉快！** 🚀

如有问题，请参考文档或代码注释。
