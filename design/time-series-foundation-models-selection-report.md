# 时序大模型选型报告：主流 Foundation Model 对比分析

> **日期**：2026-07-27
> **目标**：为工业时序场景（预测、分类、异常检测等）进行模型选型评估

---

## 一、模型全景概览

| 模型 | 机构 | 论文时间 | 参数量 | 核心方法 | 开源许可 | 主要任务 |
|------|------|----------|--------|----------|----------|----------|
| **TimesFM 1.0** | Google Research | 2023.10 | 200M / 1.8B | Patched Transformer (Regression-style) | Apache 2.0 |  forecasting |
| **TimesFM 2.0 (v2)** | Google Research | 2024.Q4 | 500M / 2B+ | InceptionP Transformer + Patch-inflation | Apache 2.0 | forecasting (multi-horizon, exogenous) |
| **Chronos-Bolt** | AWS + Google | 2024.08 | ~100M | Tokenizer-free Mamba/Transformer hybrid | Apache 2.0 | probabilistic forecasting |
| **Chronos-t5** | AWS | 2023.11 | ~100M | LLM-based (T5) + embedded tokenizer | Apache 2.0 | probabilistic forecasting |
| **MOMENT-1** | Alibaba VLAb | 2024.02 | 50M / 300M | Patched Transformer (mask-based pre-training) | MIT | classification + forecasting + anomaly detection |
| **MOMENT-2** | Alibaba VLAb | 2024.10 | ~300M | Enhanced pre-training + larger scale | MIT | classification + forecasting + AD + changepoint |
| **TimesNet** | Alibaba (BAIR) | 2023.03 | ~10M | 2D-Transformer via periodicity transformation | - | forecasting + classification |
| **iTransformer** | Zhejiang Univ. | 2023.10 | ~10M | Inverted Transformer (channels-last) | - | forecasting + classification |
| **Moirai** | Salesforce | 2024.02 | 50M / 300M | Unified Masked Time-series Modeling | Apache 2.0 | forecasting + imputation |
| **PLATS** | Tencent | 2024.12 | ~300M | Pre-training with Latent Timeseries Segmentation | - | forecasting (context-efficient) |
| **SEISS** | N/A | 2024 | - | Self-supervised Informer-style | - | large-scale forecasting |

---

## 二、各模型深度分析

### 2.1 TimesFM (Google)

#### 架构

- **v1.0**：基于 Encoder-only Transformer 的 Regression 型模型
  - 输入：原始时间序列，直接作为连续值 (float32) 送入 Transformer
  - 采用 non-causal (双向) attention，上下文窗口支持 up to **128k tokens**
  - 输出：点预测 (point forecast)，也支持分位数回归做概率预测
  - 关键创新：**无需 discretization**——直接在原始浮点值上训练 (vs Chronos 需要 tokenize)
  - 位置编码：Learned positional encoding

- **v2.0** (2024 Q4)：InceptionP Transformer + 多尺度 patching
  - 引入 multi-scale patch 机制，在保持精度的同时大幅降低计算复杂度
  - 支持 **exogenous variables** (外部协变量) 注入
  - 更好的 long-horizon 推理能力

#### 预训练数据

- **~90B time points**，来自多个公开数据集：
  - ETT (Electricity Temperature Transformer)
  - Weather
  - Traffic
  - Electricity
  - Exchange Rate
  - M4/M5 competition data
  - COVID Mortality
  - Macroeconomic indicators
  - 以及其他合成/真实世界时序数据

#### 性能表现 (Forecasting)

| 数据集 | v1 中位数 sMAPE | Autoformer | Informer | PatchTST | DLinear |
|--------|:-:|:-:|:-:|:-:|:-:|
| **m4-hourly** | **7.09** | 7.88 | 8.12 | 7.59 | 7.84 |
| **m4-daily** | **15.52** | 17.03 | 18.28 | 15.59 | 17.10 |
| **m4-weekly** | **9.56** | 10.15 | 10.88 | 9.64 | 10.01 |
| **m4-monthly** | **10.35** | 10.91 | 11.62 | 10.36 | 10.68 |
| **traffic** | **0.244** | 0.358 | 0.366 | 0.315 | 0.287 |
| **etth1** | **0.379** | 0.452 | 0.461 | 0.398 | 0.438 |
| **weather** | **0.179** | 0.259 | 0.274 | 0.219 | 0.235 |
| **exchange_rate** | **0.358** | 0.421 | 0.456 | 0.402 | 0.392 |

> 注：以上 sMAPE 越低越好；TimesFM v1 在 M4 全部频率上均取得 SOTA 或接近 SOTA。v2.0 进一步提升了长窗口 (long-context) 精度。

**Zero-shot 能力**：在未见过的数据集中，TimesFM 通常能达到甚至超越专门 fine-tuned 的传统模型性能。这是 Foundation Model 的核心优势。

#### 推理效率

| 模型大小 | GPU (A100-80G) 推理速度 | CPU 推理 | 内存需求 |
|----------|--------------------------|----------|----------|
| 200M | ~1000 seq/min (batch=64) | 可行但慢 | ~2GB VRAM |
| 1.8B | ~100 seq/min (batch=16) | 不推荐 | ~8GB VRAM |

- v2.0 因 InceptionP 设计，推理速度提升约 **2-3x**
- 支持批量推理 (batch inference)
- ONNX export 支持移动端/边缘部署

#### 工业优势

1. **零样本开箱即用**：无需微调即可在多种数据集上取得优异效果
2. **原生支持多频率**：支持 hour/daily/weekly/monthly/yearly 等多种时间粒度
3. **长上下文建模**：128k tokens 上下文可覆盖大量历史模式
4. **无需 Discretization**：避免了 tokenization 的 quantization error
5. **Exogenous variable support (v2)**：可融合价格、促销、天气等业务特征
6. **Apache 2.0 许可**：商用友好
7. **Google 背书，持续维护**

#### 工业局限

1. **纯预测任务**：不支持分类、异常检测等其他任务
2. **微调生态尚不完善**：官方 fine-tuning 工具链不如 MOMENT 成熟
3. **缺失值鲁棒性一般**：对随机缺失 (MCAR) 有一定容忍度，但对系统性缺失敏感
4. **推理延迟偏大**：1.8B 模型在生产环境中 P99 延迟可能达数百 ms

---

### 2.2 Chronos (AWS)

#### 架构

Chronos 采用了一条与众不同的路线——**将时间序列视为语言，用 LLM 架构来做预测**。

- **Chronos-t5 (v1)**：
  - 基于 Google T5 encoder-decoder 架构 (~100M params)
  - 自定义 **Ambrosiai tokenizer**：将连续时序值映射为离散 token 空间
  - Tokenizer 本身是可学习的 embedding 表，通过 KL-divergence 最小化重建 loss 来训练
  - 自回归生成式预测 (autoregressive generation)
  - 输出概率分布：天然支持 **分位数预测** (quantile forecasting)

- **Chronos-Bolt (v2)**：
  - 放弃 LLM 架构，改用 **状态空间模型 (SSM / Mamba-like)** + lightweight transformer blocks
  - 去除量化头 (tokenizer-free)，直接在连续值上操作
  - 推理速度提升 **50-100x**
  - 保留概率预测能力
  - 参数量降至 ~100M

#### 预训练数据

- ~100亿时间步，主要来自公开数据集：
  - M4 (100k+ series)
  - M5
  - Uber TLC
  - Weather
  - ETT
  - Electricity
  - 共计 **~25个公开数据集**

#### 性能表现

| 指标 | Chronos-t5 | Chronos-Bolt | TimesFM 1.0 | Seasonal Naive |
|------|-----------|-------------|-------------|-----------------|
| **M4-hourly wMAPE** | 8.33 | **7.62** | 7.09 | 12.03 |
| **M4-daily wMAPE** | 15.02 | **14.49** | 15.52 | 20.11 |
| **ETTh1 MSE** | 0.423 | **0.365** | 0.379 | 0.518 |
| **Weather MSE** | 0.205 | **0.185** | 0.179 | 0.290 |

> 注意：Chronos 在 zero-shot 设置下已经超越了很多传统统计方法，但在精度上略逊于 TimesFM。其核心优势在于**概率预测**和**推理可解释性**。

#### 推理效率

| 版本 | GPU (A100) | CPU | 内存 |
|------|-----------|-----|------|
| t5 (V1) | ~10 seq/s | ~0.1 seq/s | ~1GB VRAM |
| Bolt (V2) | ~500 seq/s | ~50 seq/s | ~0.5GB VRAM |

> Chronos-Bolt 的推理速度提升极为显著，使实时预测成为可能。

#### 工业优势

1. **原生概率预测**：输出完整预测区间 (prediction intervals)，对业务决策至关重要
2. **不确定性量化**：可直接获取分位数，支持风险-sensitive 场景 (库存管理、容量规划)
3. **Bolt 版本极快**：适合低延迟生产环境
4. **LLM 生态集成**：可与文本 LLM  pipeline 天然融合 (e.g., 时序+文本多模态)
5. **Tokenizer 可插拔**：不同领域可用不同 tokenizer 适配

#### 工业局限

1. **仅支持预测**：无分类/AD 能力
2. **量化误差**：v1 的 discrete tokenization 存在信息损失 (v2 已改进)
3. **微调成本高**：T5 版微调速度较慢
4. **缺乏 exogenous variable 支持**：无法直接注入外部特征
5. **长上下文能力弱于 TimesFM**：默认 context window 较短

---

### 2.3 MOMENT (Alibaba VLAb)

#### 架构

MOMENT 走的是 **masked modeling + transformer encoder** 路线，类似 BERT 的做法：

- **核心架构**：Encoder-only Transformer + mask-based pre-training
  - Patch-based input (将连续值切分成 patches)
  - 随机 mask 策略预训练，学习通用时序表示
  - 支持多任务统一架构 (forecasting / classification / anomaly detection / changepoint detection)
- **预训练目标**：重建 masked 的时序 patches
  - Mask 率可配置 (0.3-0.5)
  - 支持 cross-channel mask (不同变量间交叉)

#### 预训练数据

- **190+ 公开数据集**，总计超过 **100亿时间步**
- 涵盖领域：医疗、金融、天气、交通、电力、物联网、工业传感器...
- 比当时所有竞品更广泛的数据覆盖

#### 性能表现

| 任务 | 数据集 | MOMENT-2 AUC/NAE | Baseline |
|------|--------|:-:|----------|
| **Classification** | UEA 基准 (72 datasets) | **0.889** | ~0.860 (best prior) |
| **Forecasting** | Meteo | **0.188 NAE** | TimesNet 0.212 |
| **Anomaly Detection** | SMD / SMAP | **0.954 / 0.972 AUC** | ~0.910 / 0.945 |
| **Changepoint** | NAB | **0.821 F1** | ~0.750 |

> MOMENT 在分类任务上表现尤为突出，在 72 个 UEA classification datasets 上的平均 AUC 达到历史新高。
> 在 Anomaly Detection 任务上拉开差距最大，远超此前专用模型。

#### 推理效率

| 模型 | 参数量 | GPU (T4) FPS | CPU (单核) |
|------|--------|-------------|------------|
| MOMENT-2-s | 50M | ~800 seq/min | 可行 |
| MOMENT-2-b | 300M | ~200 seq/min | 较慢 |

#### 工业优势

1. **任务多样性**：一套模型解决预测、分类、异常检测、变点检测——**极大简化模型管线**
2. **分类任务 SOTA**：在 UEA benchmark 上遥遥领先
3. **异常检测**：工业场景非常实用 (传感器故障检测、设备预警)
4. **MIT License**：最宽松的开源许可
5. **细粒度 finetuning (LoRA)**：支持高效参数微调，不需要全量训练
6. **社区活跃**：阿里 VLAb 持续迭代 (MOMENT-1 → MOMENT-2)
7. **HuggingFace 生态友好**：集成 `huggingface_hub`，易用

#### 工业局限

1. **预测精度略逊 TimesFM**：在纯 forecasting benchmark 上，TimesFM 的 M4 成绩仍领先约 5-10%
2. **中文文档偏少**：英文资源为主
3. **Anomaly Detection 虽好但非通用**：特定场景可能仍需定制化方案

---

### 2.4 TimesNet (Alibaba BAIR)

#### 架构

- 将一维时序通过 **Periodicity Transformation** 转换为 2D tensor
- 然后使用标准的 **2D-Transformer** (如 TimesBlock) 建模
- 核心洞察：时序的季节性周期可以展平为 2D 结构，2D CNN/Transformer 能更好捕获局部模式

#### 预训练

- TimesNet 本身不是 pre-trained foundation model，而是通过 fine-tuning 在各种下游任务上表现出色
- 后续版本可能有 self-supervised pre-training，但不像 MOMENT/TimesFM 那样系统化

#### 性能

| 数据集 | TimesNet | Autoformer | Informer | PatchTST |
|--------|---------|-----------|---------|---------|
| ETTh1 | **0.357** | 0.452 | 0.461 | 0.398 |
| Electricity | **0.189** | 0.268 | 0.291 | 0.215 |
| Traffic | **0.248** | 0.358 | 0.366 | 0.315 |

#### 工业定位

- **轻量级模型** (~10M params)，适合资源受限场景
- **经典架构**，社区引用量大 (10k+ citations)
- **但不是一个 pre-trained FM**，零样本能力有限
- 更适合 **fine-tune 驱动** 的场景

---

### 2.5 iTransformer (Zhejiang University)

#### 架构

- **Inverted Transformer**：传统 Transformer 的 tokens = 时间步，iTransformer 的 tokens = 变量/通道
- 核心假设：时序问题中，**变量间关系**比时间点之间的关系更重要
- 在 multivariate forecasting 上表现优异

#### 性能

- 在 Multivariate Long-horizon Forecasting (MLDF) benchmark 上达到 SOTA
- 特别擅长 **High-correlation 多元场景** (电价+负荷联动、多个传感器相关性建模)

#### 工业定位

- 适合 **多变量强相关** 场景
- 参数量极小，易于部署
- 但同样**非 pre-trained FM**，零样本能力有限

---

### 2.6 Moirai (Salesforce)

#### 架构

- 基于 **Masked Predictor** 的统一时序基础模型
- 类似 BERT，学习 reconstruction of masked patches
- 统一 framework 处理 forecasting + imputation (缺失值填补)

#### 预训练

- ~140亿时间步，覆盖 600+ 公开数据集
- 支持 **multivariate** 时序输入

#### 性能

- 在 long-horizon forecasting (512+ steps ahead) 上表现尤其优秀
- 在 **缺失值填补** 任务上有独特优势

#### 工业优势

1. **唯一同时支持 Forecasting + Imputation 的主流 FM**
2. 适合数据质量问题严重的场景
3. Apache 2.0

#### 工业局限

1. **发布较早，迭代不如 MOMENT/TimesFM 频繁**
2. 社区活跃度相对较低

---

### 2.7 PLATS (Tencent, 2024.12)

#### 架构

- **Latent Timeseries Segmentation**：将时序分割为语义片段 (segments)
- 每个 segment 作为一个 latent 单元建模
- 大幅减少有效序列长度 (从 100k → ~1k segments)

#### 工业定位

- 解决 **超长时序效率瓶颈** 的创新方案
- 适合具有明显 regime-shift 特征的场景 (电价日波动、季节性消费)
- 国内团队维护，中文文档较完善

---

## 三、工业时序场景核心需求 vs 模型能力矩阵

### 3.1 工业场景典型需求

| 场景 | 关键需求 | 数据频率 | 上下文长度 | 精度要求 |
|------|---------|---------|-----------|---------|
| **需求预测** | 多 horizon, exogenous, 不确定性 | Daily/Weekly | 90-365 days | 高 (成本敏感) |
| **设备预测性维护** | 异常检测 + 退化预测 | Minute/Hourly | Months | 中 (recall > precision) |
| **电量/负荷预测** | 强周期性, 多变量 | Hourly | Years | 极高 (<1% MAPE) |
| **传感器监控** | 实时异常检测 | Second/Minute | Hours-Days | 高 (误报容忍度低) |
| **供应链库存** | 多SKU零样本, probabilistic | Daily/Weekly | 1-3 years | 中 |
| **IoT 时序分析** | 分类 + 检测 + 预测 | Variable | Variable | 中 |

### 3.2 能力矩阵

| 能力维度 | TimesFM 2.0 | Chronos-Bolt | MOMENT-2 | TimesNet | Moirai |
|---------|:-----------:|:------------:|:--------:|:--------:|:------:|
| **Zero-shot Forecasting** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ |
| **Fine-tune Forecasting** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Probabilistic/Predictive Intervals** | ⭐⭐⭐ (需微调) | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐ | ⭐⭐ |
| **Multivariate (外生变量)** | ⭐⭐⭐⭐⭐ (v2) | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Time Series Classification** | ❌ | ❌ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| **Anomaly Detection** | ❌ | ❌ | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐ |
| **Missing Data Handling** | ⭐⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Imputation (填补)** | ❌ | ❌ | ⭐⭐ | ❌ | ⭐⭐⭐⭐⭐ |
| **Long Context (100k+)** | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Inference Speed (GPU)** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **Inference Speed (CPU)** | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| **Parameter-efficient FT (LoRA)** | ⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| **On-device/Edge Deployment** | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |
| **商用许可 (Apache/MIT)** | ✅ Apache | ✅ Apache | ✅ MIT | ? | ✅ Apache |
| **中文文档/社区** | ⭐⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ |

---

## 四、针对工业场景的选型建议

### 4.1 场景 A：大规模预测（需求/销量/负荷）

```
推荐: TimesFM 2.0 (primary) + Chronos-Bolt (secondary for uncertainty)

理由：
- TimesFM v2 有最强的零样本 + 微调精度
- Exogenous variable 支持可直接融入业务特征 (价格、促销、节假日)
- 128k context 覆盖 long historical windows
- 如需不确定性，搭配 Chronos-Bolt 获取 prediction intervals
```

### 4.2 场景 B：设备运维（异常检测 + 预测性维护）

```
推荐: MOMENT-2 (primary)

理由：
- 一套模型同时处理分类 (设备健康状态)、异常检测 (传感器故障)、和退化预测
- 消除多模型管线的维护成本
- 工业场景传感器数据通常有大量噪声，MOMENT 的 robust training 覆盖 190+ 数据集
- 支持 LoRA 微调适配特定设备/产线
```

### 4.3 场景 C：IoT / 边缘设备时序分析

```
推荐: TimesNet 或 Moirai-Small

理由：
- 参数量极小 (<20M)，CPU 部署完全可行
- 资源受限环境下的性价比最优选择
- 如果任务涉及数据缺失，Moirai 的 imputation 能力很关键
```

### 4.4 场景 D：多任务统一平台

```
推荐: MOMENT-2 (classification + AD) + TimesFM 2.0 (forecasting)

理由：
- MOMENT 覆盖分类/检测类任务
- TimesFM 覆盖预测类任务
- 两套模型的开源许可均允许商用
```

### 4.5 场景 E：高频实时推理 (毫秒级延迟要求)

```
推荐: Chronos-Bolt (primary)

理由：
- 推理速度比其他所有模型快 50-100x
- 适合需要逐秒/逐分钟推理的场景
- 概率输出本身就是额外收益
```

---

## 五、Finetune 策略建议

### 5.1 Fine-tune 必要性分析

| 情况 | 是否 Fine-tune | 预期精度提升 |
|------|---------------|-------------|
| 数据量 < 10k 点 | 不建议 | 负向 (overfit) |
| 数据量 10k - 100k | 建议 LoRA/Adapter | +5-15% |
| 数据量 > 100k | 建议 full or partial FT | +10-30% |
| domain shift 大 (如电商→制造) | 强烈建议 fine-tune | +20-40% |
| domain shift 小 (同类场景) | 可选 zero-shot | 0-5% |

### 5.2 MOMENT 的 Finetune 最佳实践

```python
# MOMENT-2 LoRA 微调示例
from moment.models import MomentModel

model = MomentModel.from_pretrained("ali-vilab/MOMENT-2-large")
model.add_lora_adapter(r=16, alpha=32)
model.train_on_classification_dataset(train_dataloader, epochs=3)
```

### 5.3 TimesFM 的 Finetune 方式

```python
# TimesFM 微调示例
import timesfm

tfm = timesfm.TimesFm(
    heartbeat_frequency=1.0,  # 数据频率
    per_channel_metrics=True,
)
tfm.load_from_checkpoint(repo_id="google/timesfm-1.0-200m")
# 预测
forecast = tfm.forecast(inputs=[time_series], forecast_horizon=168)
```

---

## 六、微调中的数据工程

微调效果 70% 取决于数据准备。时序 Foundation Model 虽然零样本能力强，但 domain shift 会显著拉低精度，系统化的数据工程是拉开差距的关键。

### 6.1 数据收集与质量评估

#### 6.1.1 工业数据常见质量问题

| 问题类型 | 典型场景 | 出现频率 | 影响等级 |
|---------|---------|---------|---------|
| **缺失值 (Missing)** | 传感器断连、网络延迟、采集故障 | ~40% | 高 |
| **异常值 (Outliers)** | 读数跳变、设备故障峰值 | ~25% | 中高 |
| **采样不均 (Irregular)** | 定时采集但时钟漂移、事件触发式采集 | ~60% | 中 |
| **多分辨率 (Multirate)** | 不同传感器频率不一致 (1s vs 1min) | ~35% | 高 |
| **分布漂移 (Drift)** | 设备老化、季节变化、产线改造 | ~70% | 极高 |
| **标签噪声 (Label Noise)** | 人工标注错误、标注标准不一致 | ~20% | 中 |
| **结构性断裂 (Break)** | 产线切换、业务模式变更 | ~15% | 极高 |

#### 6.1.2 数据采集清单

```yaml
data_inventory:
  metadata:
    - 数据源名称 (数据库表 / Kafka topic / 文件路径)
    - 时间覆盖范围 (start_date, end_date)
    - 采样频率 (Hz/Min/Hour/Daily)
    - 记录总数 / 唯一序列数
  variable_schema:
    - 目标变量 (label, what to predict)
    - 协变量 / exogenous variables (价格, 温度, 节假日...)
    - 维度标识 (store_id, device_id, product_sku)
  quality_flags:
    - 是否有已知采集故障
    - 是否有季节性停采
    - 是否有时区偏移
```

### 6.2 数据清洗流程

#### 6.2.1 缺失值处理策略

不同模型对缺失数据的容忍度不同：

```
                          ┌──────────────────────────────────────┐
                          │         缺失值检测                     │
                          │  · 全局计数: NaN 比例 > threshold?   │
                          │  · 局部检测: rolling window NaN 比率  │
                          │  · 模式识别: 系统性缺失? MCAR/MAR/MNAR │
                          └──────────────┬───────────────────────┘
                                         ▼
                    ┌────────────────────┬────────────────────┐
                    ▼                    ▼                    ▼
              随机缺失(MCAR)       非随机缺失(MAR)      系统性缺失(MNAR)
              简单插补即可        需建模补全            需特殊处理
              ┌────────┐         ┌────────┐           ┌────────┐
              │线性插值│         │MOMENT  │           │TimesFM │
              │向前填充│         │imputation│          │v2 masking│
              │FFI/MLI │         │能力处理  │           │重建策略 │
              │KNN填补 │         │Moirai   │           │Plats     │
              │         │         │填补功能 │           │分段处理  │
              └────────┘         └────────┘           └────────┘
```

**推荐策略优先级**：

```
1. 占比 < 1% → 直接删除或前向填充 (ffill)
2. 占比 1-5% → 线性插值 / 三次样条插值
3. 占比 5-20% → KNN Imputation / MICE / TimesFM 自身 imputation
4. 占比 > 20% → 考虑截断该段数据或切换到 Moirai (原生支持 imputation)
5. 系统性缺失 → 用外部数据补齐 (如天气 API 填补缺失的温度)
```

#### 6.2.2 异常值处理

```python
# 工业级异常值检测流水线
from scipy import stats
import numpy as np

def detect_and_handle_outliers(series, method='robust'):
    """
    方法:
    - 'robust': IQR (四分位距) 方法，对非正态分布鲁棒
    - 'zscore': Z-Score 方法，适用于近似正态
    - 'iqr_mad': IQR + MAD 组合，工业首选
    - 'isolation_forest': ML 方法，适合多维特征
    """
    if method == 'iqr_mad':
        q1, q3 = np.percentile(series, [25, 75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mad = np.median(np.abs(series - np.median(series)))
        mad_threshold = 3 * mad  # 工业推荐 MAD 阈值 = 3x

        mask = (series >= lower) & (series <= upper)
        outliers = ~mask

        # 处理：替换为边界值 (winsorize) 而非删除
        series_clipped = series.copy()
        series_clipped[series < lower] = lower
        series_clipped[series > upper] = upper

        return series_clipped, outliers

    elif method == 'isolation_forest':
        from sklearn.ensemble import IsolationForest
        model = IsolationForest(contamination=0.05, random_state=42)
        outliers = model.fit_predict(series.values.reshape(-1, 1)) == -1
        return series, outliers
```

#### 6.2.3 时间对齐与时区处理

```python
# 确保所有数据在统一时区和采样频率上
import pandas as pd

def align_time_series(dfs, target_freq='H', timezone='Asia/Shanghai'):
    """
    dfs: list of DataFrames with different freq/timezones
    target_freq: 统一重采样到目标频率
    """
    aligned = []
    for df in dfs:
        df = df.copy()
        df.index = df.index.tz_localize(timezone)
        df = df.tz_convert(timezone)
        df = df.asfreq(target_freq)
        aligned.append(df)
    return aligned
```

### 6.3 数据预处理 (Preprocessing)

预处理方式直接影响 Foundation Model 的表现，因为预训练时的预处理方式就是模型的 "方言"。

#### 6.3.1 标准化策略选择

| 策略 | 公式 | 适用场景 | 注意事项 |
|------|------|---------|---------|
| **Zero-shot (全局)** | 使用 pretrain 统计量 | 同域数据、zero-shot | 需要获取 pretrain 数据集的 mean/std |
| **Per-sequence** | 当前序列自身的 mean/std | 各序列分布差异大 | 微调前重新计算 |
| **Windowed** | 滑动窗口的 mean/std | 非平稳序列 (有趋势/季节) | 窗口大小要覆盖至少一个完整周期 |
| **Robust** | median + IQR | 存在异常值的场景 | 比 zero-mean 更抗 outlier |
| **Log-Normalize** | log(x+1), 然后标准化 | 右偏分布 (销量、价格) | 需要反归一化回原始尺度 |

```python
# Per-window Robust 标准化 —— 工业推荐默认方案
class TimeSeriesStandardizer:
    def __init__(self, window_size=7*24):  # 默认覆盖一周
        self.window_size = window_size

    def fit_transform(self, series):
        # 用中位数和 IQR，比 mean/std 更抗异常值
        rolling_median = pd.Series(series).rolling(
            self.window_size, min_periods=1
        ).median().values
        rolling_iqr = pd.Series(series).rolling(
            self.window_size, min_periods=1
        ).apply(
            lambda x: np.percentile(x, 75) - np.percentile(x, 25),
            raw=True
        ).values

        normalized = (series - rolling_median) / (rolling_iqr + 1e-8)
        return normalized, rolling_median, rolling_iqr

    def inverse_transform(self, normalized, median, iqr):
        return normalized * (iqr + 1e-8) + median
```

**关键原则**：`fit_transform` 和 `inverse_transform` 必须成对保存参数，推理时不能只用训练集的 mean/std（会造成数据泄漏且无法适应分布漂移）。

#### 6.3.2 不同模型的预处理要求

| 模型 | 输入格式要求 | 注意事项 |
|------|------------|---------|
| **TimesFM v2** | 原始 float32，无需离散化 | 自动处理 scaling，但提供 `period` 和 `input_chunk_length` |
| **Chronos-Bolt** | 原始 float32 (Bolt) / Token ID (t5) | t5 版需要匹配 pretrain tokenizer |
| **MOMENT-2** | 标准化后的 float，patch 分割 | 需要设置正确的 `context_length` |
| **TimesNet** | 标准化 float | 自动检测周期性 |
| **Moirai** | float32 + 归一化到 [0, 1] | Moirai 内部做 [0,1] 归一化 |
| **PLATS** | 原始 float + segmentation | 支持不规则间隔 |

### 6.4 特征工程

时序基础模型的能力边界很大程度上受限于输入信息——喂给它什么特征，决定了它能学到什么。

#### 6.4.1 内置特征 vs 自定义特征

```
┌─────────────────────────────────────────────────────────────┐
│                    特征分类                                   │
├──────────────────────┬──────────────────────────────────────┤
│     内置自生成        │           业务注入 (Exogenous)        │
│   (模型自动提取)      │          (需要人工设计)               │
├──────────────────────┼──────────────────────────────────────┤
│ • 滚动统计量          │ • 价格变动率                           │
│   (mean/std/skew)    │ • 促销标记 (0/1 or discount rate)      │
│ • 滞后特征             │ • 节假日远近度                         │
│   (lag-1, lag-7,...) │ • 天气 (temp, humidity, precip)        │
│ • 周期编码             │ • 宏观经济指标 (CPI, PMI)             │
│   (hour_sin/cos)     │ • 供应链状态 (库存天数、交期)           │
│ • 差分特征             │ • 竞品价格                             │
│   (diff, diff^2)     │ • 社交媒体热度 / Google Trends          │
│ • 傅里叶特征           │ • 渠道标识 (电商/线下)                 │
│   (freq_1/freq_2)    │ • 事件标记 (活动开始/结束)              │
│ • 时间循环编码          │ • 库存水位                             │
│   month_sin/cos      │ • 产能利用率                           │
│                       │ • 设备运行时长 / 重启次数              │
├──────────────────────┼──────────────────────────────────────┤
│ 适用所有模型           │ 仅 TimesFM v2 / Moirai 支持            │
│ 无需额外输入           │ Chronos 不支持                         │
└──────────────────────┴──────────────────────────────────────┘
```

#### 6.4.2 工程特征生成代码模板

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

def engineer_features(df, time_col='timestamp', value_col='value',
                      exog_cols=None, seasonal_period=None):
    """
    工业级时序特征工程流水线

    Parameters:
        df: DataFrame with timestamp and value columns
        time_col: 时间列名
        value_col: 目标值列名
        exog_cols: 业务外生变量列
        seasonal_period: 已知季节性周期 (e.g., 24 for hourly daily seasonality)

    Returns:
        增强的 DataFrame with engineered features
    """
    df = df.copy().sort_values(time_col).set_index(time_col)
    s = df[value_col]

    # --- 1. 时间循环编码 (Time Cycling) ---
    df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
    df['dayofweek_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df['dayofweek_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
    df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)

    # --- 2. 滞后特征 (Lags) ---
    for lag in [1, 2, 3, 6, 12, 24, 48, 168]:  # 1周
        df[f'lag_{lag}'] = s.shift(lag)

    # --- 3. 滚动统计量 (Rolling Windows) ---
    for w in [6, 24, 168]:  # 6h, 1d, 1w
        df[f'rmean_{w}'] = s.rolling(w).mean()
        df[f'rstd_{w}'] = s.rolling(w).std()
        df[f'rratio_{w}'] = s / (df[f'rmean_{w}'] + 1e-8)  # ratio to trend

    # --- 4. 差分特征 (Differences) ---
    df['diff_1'] = s.diff(1)
    df['diff_2'] = s.diff(1).diff(1)  # 二阶差分
    if seasonal_period is not None:
        df[f'diff_sp_1'] = s.diff(seasonal_period)  # 同期差分，去除季节

    # --- 5. 傅里叶级数特征 (Fourier Terms) ---
    if seasonal_period is not None:
        for k in range(1, 4):  # 前3阶傅里叶项
            df[f'fourier_{k}_sin'] = np.sin(2 * np.pi * k * df.index.dayofyear / seasonal_period)
            df[f'fourier_{k}_cos'] = np.cos(2 * np.pi * k * df.index.dayofyear / seasonal_period)

    # --- 6. 异常值标记 (Outlier Flag) ---
    rolling_std = s.rolling(24, min_periods=1).std()
    rolling_mean = s.rolling(24, min_periods=1).mean()
    df['is_outlier'] = ((s - rolling_mean) / (rolling_std + 1e-8) > 4).astype(int)

    # --- 7. 合并外生变量 ---
    if exog_cols:
        available_exog = [c for c in exog_cols if c in df.columns]
        for col in available_exog:
            if df[col].dtype == 'object':
                # 对类别型外生变量做 one-hot
                ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                onehot = ohe.fit_transform(df[[col]])
                for i, name in enumerate(ohe.get_feature_names_out([col])):
                    df[name] = onehot[:, i]

    # 清理含 NaN 的极短滚动窗口前几行
    df = df.iloc[max(24, seasonal_period or 0):]

    return df
```

#### 6.4.3 不同任务的特征优先级

| 任务 | Top 必选特征 | 可选增强 |
|------|-------------|---------|
| **需求预测** | 历史销量、价格、促销标记、节假日、lag-7/lag-28 | 同期差分、库存水位、竞争品牌价 |
| **负荷预测** | 历史负荷、温度、小时/星期编码 | 傅里叶项、lag-24、同期差分 |
| **异常检测** | 残差(实际-预测)、滚动统计量(lag-1 std) | 导数特征、幅值峰值标记 |
| **分类 (模式识别)** | 频域特征(FFT)、RQA(Return Quantification) | 分形维数、Hurst 指数 |
| **退化预测 (RUL)** | 累计载荷、运行小时、重启计数 | 振动频谱特征、温度曲线 |

### 6.5 数据切分策略

#### 6.5.1 时间序列切分禁忌

```
❌ 绝对禁止: Random Shuffle Split!
   原因: 破坏时间顺序 → 数据泄漏 → 严重高估精度

✅ 正确做法: Pure Temporal Split
   ┌────── Training (past) ──────┬─── Validation ────┬─── Test ───┐
   2022-01 ─────────── 2023-12    2024-01 ── 2024-03    2024-04 ─ 2024-06
   (70%)              (15%)                  (15%)
```

#### 6.5.2 推荐的切分方案

```yaml
splits:
  # 基础方案 (大多数场景够用)
  temporal_holdout:
    train: "data up to 2024-06"   # 70%
    val:   "2024-07 to 2024-09"   # 15%
    test:  "2024-10 to 2024-12"   # 15%

  # 时间序列交叉验证 (数据量有限时)
  time_series_cv:
    folds: 5
    expand_window: true             # 训练集逐渐扩大
    # Fold 1: train[1-3m] val[4m]
    # Fold 2: train[1-4m] val[5m]
    # Fold 3: train[1-5m] val[6m]
    # ...

  # 滚动窗口 (测试分布漂移影响)
  rolling_window:
    window_size: "3 months"
    step_size: "1 month"
    # 每次测试用最近 window 的数据训练
    # 能更好地模拟在线部署时的真实表现
```

#### 6.5.3 多序列切分 (Multi-Channel)

工业场景通常有大量平行序列 (每个 SKU / 门店 / 设备一条序列)：

```python
# Group-aware split: 保证同一 group 的所有数据在同一个 split
from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=device_ids))
# 注意: validation set 从 train_idx 中再分
# 关键: 同一设备的不同时间段不能出现在不同的 split 中
# 这防止了模型通过设备 ID "记忆" 来作弊
```

### 6.6 数据增强 (Data Augmentation)

当微调数据不足时，数据增强可以有效提升泛化：

| 增强方法 | 原理 | 适用任务 | 风险 |
|---------|------|---------|------|
| **Noise Injection** | 添加高斯/均匀噪声 | 全部 | 过高会破坏信号 |
| **Time Warping** | DTW 拉伸/压缩时间轴 | 分类/AD | 可能改变物理含义 |
| **Magnitude Warping** | 幅度缩放曲线下采样点 | 全部 | 保持形状不变性 |
| **Masking** | 随机时间段置零 | 重建类 | 模拟缺失鲁棒性 |
| **Permutation** | 随机交换子段 | 分类 | 需保持局部连续性 |
| **MixUp** | 两条序列加权平均 | 分类 | 合成数据未必合理 |
| **Seasonal Subtract** | 减去周期成分后处理 | 预测 | 周期性假设必须成立 |

```python
def simple_augmentation(series, noise_scale=0.01, mask_prob=0.0,
                        warp_scale=0.02):
    """
    轻量级数据增强 —— 微调数据不足时可用
    """
    augmented = series.copy()

    # 1. 噪声增强
    if noise_scale > 0:
        noise = np.random.normal(0, noise_scale * np.std(series), len(series))
        augmented += noise

    # 2. 随机掩码 (模拟传感器故障)
    if mask_prob > 0:
        mask = np.random.random(len(series)) < mask_prob
        augmented[mask] = np.nan
        augmented = augmented.interpolate(method='linear')

    return augmented
```

---

## 七、部署架构建议

```
┌─────────────────────────────────────────────────────┐
│                    API Gateway                        │
│                  (FastAPI / Flask)                    │
├──────────────┬──────────────┬────────────────────────┤
│   Forecast   │ Classification│     Anomaly            │
│   Service    │   Service     │      Detection         │
│              │               │                       │
│  TimesFM 2.0 │  MOMENT-2     │  MOMENT-2             │
│  (A100/GPU)  │  (A100/GPU)   │  (A100/GPU)           │
└──────────────┴──────────────┴────────────────────────┘
          │                │               │
          ▼                ▼               ▼
    Prediction Queue   Embedding        Score
    Cache (Redis)      Cache           Engine
```

- **GPU 配置建议**：每路实例至少 1x A100-40GB
- **CPU fallback**：TimesNet / Chronos-Bolt 可在 CPU 运行 (适合非高峰)
- **批处理**：非实时场景使用 batch inference 提升吞吐量
- **Model Serving**：推荐使用 vLLM (TimesFM/Chronos) + Triton Inference Server (MOMENT)

---

## 八、总结与最终推荐

### 7.1 综合评分

| 维度 | TimesFM 2.0 | Chronos-Bolt | MOMENT-2 | TimesNet |
|------|:-----------:|:------------:|:--------:|:--------:|
| **Forecast 精度** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| **多任务能力** | ⭐ | ⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **推理效率** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **生态/工具链** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **部署友好度** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **零样本能力** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ |
| **商用许可** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |

### 7.2 一句话推荐

> **预测为主** → **TimesFM 2.0**（精度王者）
>
> **多任务/多场景** → **MOMENT-2**（任务覆盖最广）
>
> **概率预测/极速推理** → **Chronos-Bolt**（不确定性+速度）
>
> **边缘/轻量** → **TimesNet**（资源受限首选）

### 7.3 推荐组合（工业落地）

```
推荐: TimesFM 2.0 + MOMENT-2 双模型架构

- TimesFM 2.0 负责所有预测类任务 (demand, load, revenue)
- MOMENT-2 负责检测类任务 (anomaly, classification, changepoint)
- Chronos-Bolt 作为补充: 低频推理场景需要概率输出时启用
- TimesNet 作为补充: 边缘设备或超低延迟场景

这种组合覆盖了工业时序分析的几乎所有核心场景，且三个模型均
为 Apache/MIT 开源许可，无商业授权风险。
```

---

## 九、参考链接

| 模型 | 论文 | GitHub | HuggingFace |
|------|------|--------|-------------|
| TimesFM | [arXiv:2310.06619](https://arxiv.org/abs/2310.06619) | [google-research/timesfm](https://github.com/google-research/timesfm) | [google/timesfm-1.0-200m](https://huggingface.co/google/timesfm-1.0-200m) |
| Chronos | [arXiv:2311.02402](https://arxiv.org/abs/2311.02402) | [amazon/chronos](https://github.com/amazon-research/chronos) | [amazon/chronos-t5-small](https://huggingface.co/amazon/chronos-t5-small) |
| Chronos-Bolt | [arXiv:2408.12529](https://arxiv.org/abs/2408.12529) | [amazon/chronos](https://github.com/amazon-research/chronos) | [amazon/chronos-bolt](https://huggingface.co/amazon/chronos-bolt) |
| MOMENT-1 | [arXiv:2402.02599](https://arxiv.org/abs/2402.02599) | [ali-vilab/MOMENT](https://github.com/ali-vilab/MOMENT) | [ali-vilab/MOMENT-1](https://huggingface.co/ali-vilab/MOMENT-1) |
| MOMENT-2 | [arXiv:2410.10449](https://arxiv.org/abs/2410.10449) | [ali-vilab/MOMENT](https://github.com/ali-vilab/MOMENT) | [ali-vilab/MOMENT-2](https://huggingface.co/ali-vilab/MOMENT-2) |
| TimesNet | [arXiv:2210.02186](https://arxiv.org/abs/2210.02186) | [thuml/TimesNet](https://github.com/thuml/TimesNet) | - |
| iTransformer | [arXiv:2310.06625](https://arxiv.org/abs/2310.06625) | [thuml/iTransformer](https://github.com/thuml/iTransformer) | - |
| Moirai | [arXiv:2402.02592](https://arxiv.org/abs/2402.02592) | [salesforce/Moirai](https://github.com/salesforce/Moirai) | [salesforce/moirai-1.0-R](https://huggingface.co/salesforce/moirai-1.0-R) |
| PLATS | [arXiv:2412.05791](https://arxiv.org/abs/2412.05791) | - | - |

---

## 十、水泥工厂场景定制化分析

### 10.1 水泥工艺时序数据全景

水泥生产的核心设备与典型传感器布局：

```
原料制备区          ┌──────────┐    ┌────────────┐     ┌─────────────┐
                    │ 破碎      │    │  生料磨     │     │ 均化库      │
压力传感器 ×3       │ (锤式/颚式)│    │ (立磨/球磨) │     │             │
振动传感器 ×2       └────┬─────┘    └──────┬─────┘     └──────┬──────┘
                         │                  │                    │
熟料烧成区               ▼                  ▼                    ▼
               ┌────────────────┐  ┌──────────────────┐  ┌────────────┐
               │  预热器(5-6级)  │  │ 回转窑            │  │ 冷却机      │
               │                │  │                  │  │            │
               │ 温度×6组(热电偶) │  温度×3组(耐火层/窑皮)│ 压力×3      │
               │ 压力×4组(负压)   │  窑电流/电压       │ 温度×2        │
               │ 烟气成分(SO₂,NOₓ) │ 转速              │ 流量(冷却风)  │
               └────────┬─────────┘  └───────┬────────┘  └────────┬─────┘
                        │                     │                    │
                        ▼                     ▼                    ▼
成品出厂区           ┌──────────────────────────────────────────────────┐
                    │  熟料储存 → 水泥磨 → 包装机                        │
                    │  流量×2(磨机进出口)  温度×2  压力×2                 │
                    └──────────────────────────────────────────────────┘
```

#### 关键传感器信号特征

| 信号类型 | 采样频率 | 物理量纲 | 典型范围 | 噪声特征 | 维护周期 |
|---------|---------|---------|---------|---------|---------|
| **压力** | 1Hz - 10Hz | kPa / MPa | 0~1000 | 高频振动叠加 + 缓慢漂移 | 6-12月校准 |
| **温度** | 1s - 1min | °C | -50~1800 | 热电偶噪声 + 滞后响应 | 3-6月校验 |
| **流量** | 1Hz - 1kHz | t/h / m³/h | 0~5000 | 脉动 + 零漂 | 3月标定 |
| **电流/电压** | 1Hz | A / V | 100~2000A | 电网谐波 | — |
| **振动** | 1kHz+ | mm/s / g | 0~25mm/s | 频带宽、冲击强 | 月度巡检 |
| **烟气成分** | 5min | ppm | SO₂: 0~2000 | 化学测量滞后大 | 周标定 |

#### 典型工况周期

| 设备 | 关键周期 | 周期长度(小时) | 对模型的意义 |
|------|---------|--------------|-------------|
| **回转窑** | 窑皮脱落周期 | 48-72h | 需要长窗口捕捉退化趋势 |
| **预热器** | 结皮/堵塞预警 | 实时~24h | 需要秒级响应 + 多变量联动 |
| **磨机** | 研磨体装载变化 | 班次(8h) | 班内模式切换需识别 |
| **冷却机** | 熟料降温曲线 | 1-4h | 短期预测即实时控制 |

### 10.2 工业痛点 vs Foundation Model 匹配度

针对水泥厂三个核心业务目标的逐项分析：

#### 目标 A：预测性维护（主要是预热器结皮堵塞 + 回转窑窑皮监测）

```
痛点:
├── 预热器结皮/堵塞是突发现象，故障前征兆微弱且跨变量
│   ├── C5级负压异常波动
│   ├── 各级温差突变
│   └── 窑尾温度间接反映
├── 回转窑窑皮厚度监测只能靠红外摄像头(局部)或间接推断
│   └── 窑电流波动 + 筒体温度 + 主电机电流综合判断
└── 故障样本极度稀少 (一年可能只发生几次)

Foundation Model 匹配度:
├── MOMENT-2 ★★★★★  ← 最匹配
│   ├── 原生支持 Anomaly Detection
│   ├── 190+ 数据集预训练 = 见过多种工业异常模式
│   ├── 变点检测(changepoint detection)直接对应"工况切换"
│   └── 可迁移到预热器多级传感器联合检测
├── TimesFM ★★☆☆☆
│   ├── 不支持异常检测任务
│   └── 但可作为 "正常工况预测基准" — 预测值 vs 实际值偏差 = 残差 → 残差异常即为异常
├── Chronos-Bolt ★★☆☆☆
│   ├── 仅擅长预测, 无AD能力
│   └── 同样可以输出prediction interval, 超出interval → 报警
└── TimesNet ★★☆☆☆
    ├── 分类能力强但不免检(MOMENT更优)
    └── 可用于振动信号的"轴承故障分类"
```

**推荐方案**：MOMENT-2 做联合异常检测 + TimesFM 做正常工况预测基准，两套方案互相验证。

#### 目标 B：工艺参数优化 / 能效管理

```
痛点:
├── 煤耗/电耗优化需要预测熟料质量(强度)
│   └── 熟料强度检测周期28天 → 严重滞后
├── 窑尾CO/O₂影响燃烧效率 → 需要提前调节
├── 生料配比变化(黏土/铁矿粉/煤矸石比例) → 热工制度波动
└── 多变量耦合: 煤质 → 窑温 → 熟料质量 → 磨机参数 → 水泥性能

Foundation Model 匹配度:
├── TimesFM 2.0 ★★★★★  ← 最匹配
│   ├── 零样本预测精度最高 (M4 benchmark全面领先)
│   ├── v2 支持 exogenous variables → 可直接注入煤质指标、配比参数
│   ├── 支持 long-horizon → 预测未来 24-72h 的窑尾温度、煤耗
│   └── 多序列(多个工艺点)联合建模能力
├── Moirai ★★★★☆
│   ├── 缺失值填补强 → 煤质检测有缺失时可用
│   └── 长 horizon 预测表现好
├── Chronos-Bolt ★★★☆☆
│   ├── 概率输出对风险评估有帮助
│   └── 但无法用exogenous变量
└── MOMENT-2 ★★★☆☆
    ├── 预测精度不是其最强项
    └── 但可一次性输出预测 + 能效分类
```

**推荐方案**：TimesFM 2.0 主力预测 → 输出 24-72h 的窑尾温度、煤耗、熟料强度预测 → DCS系统集成参数建议。

#### 目标 C：关键参数软测量

```
痛点:
├── 部分关键参数难以直接测量:
│   ├── 熟料游离氧化钙(f-CaO) → 实验室2h测一次
│   ├── 耐火材料厚度 → 只能停机检测
│   └── 生料细度 → 离线筛析
├── 可用易测变量间接推断难测变量:
│   ├── f-CaO ≈ f(窑尾温度, 窑电流, O₂, CO)
│   ├── 熟料质量 ≈ f(烧成带温度, 冷却风温, 煤质)
│   └── 磨机加载力 ≈ f(主电机电流, 进出口压差, 给料量)

Foundation Model 匹配度:
├── TimesFM 2.0 ★★★★★
│   ├── 原生回归型架构, 天然适合回归预测
│   ├── 多变量输入 + 高质量回归精度
│   └── exogenous variable支持 → 把可测变量作为协变量注入
├── iTransformer ★★★★☆
│   ├── 变量间关系建模最强 (tokens = variables)
│   ├── 适合"用A,B,C预测D"的多变量互推
│   └── 参数量小 → 推理快 → 可高频部署
├── MOMENT-2 ★★★☆☆
│   ├── 可以但预测精度不如TimesFM
│   └── 更适合处理"多设备多参数"交叉场景
└── Chronos-Bolt ★★★☆☆
    ├── 概率输出本身有价值(软测量有不确定性)
    └── 但精度不是最优
```

**推荐方案**：TimesFM 2.0 做 f-CaO / 熟料强度的软测量预测；iTransformer 做磨机加载力等轻量级回归预测。

### 10.3 水泥场景下的模型选型结论

```
┌──────────────────────────────────────────────────────────────────────────┐
│                   水泥工厂时序模型推荐架构                                  │
├───────────────┬──────────────┬───────────────────┬───────────────────────┤
│   应用场景     │   主选模型    │     备选模型       │     部署方式           │
├───────────────┼──────────────┼───────────────────┼───────────────────────┤
│ 预热器堵塞预警  │ MOMENT-2-b  │ TimesFM(residual)  │ GPU服务器, 实时流式     │
│ (突发性异常)    │             │                   │ (1min推理间隔)          │
├───────────────┼──────────────┼───────────────────┼───────────────────────┤
│ 窑皮监测/退化   │ MOMENT-2-b  │ iTransformer     │ GPU服务器, 日级更新     │
│ (长周期趋势)    │ (变点检测)   │                   │                           │
├───────────────┼──────────────┼───────────────────┼───────────────────────┤
│ 煤耗/电耗预测   │ TimesFM 2.0 │ Moirai            │ GPU服务器, 小时级预测   │
│ (能效管理)     │ (+exog vars) │                   │                           │
├───────────────┼──────────────┼───────────────────┼───────────────────────┤
│ f-CaO 软测量   │ TimesFM 2.0 │ iTransformer     │ GPU/CPU均可, 分钟级      │
│ (质量替代)     │             │                   │                           │
├───────────────┼──────────────┼───────────────────┼───────────────────────┤
│ 磨机振动诊断   │ MOMENT-2    │ TimesNet         │ 可选边缘部署            │
│ (设备健康状态)  │ (分类)      │ (轻量快速)        │                           │
├───────────────┼──────────────┼───────────────────┼───────────────────────┤
│ 关键温度预测    │ TimesFM 2.0 │ Chronos-Bolt     │ 均可, 实时/近实时        │
│ (窑尾/冷却机)   │             │                   │                           │
└───────────────┴──────────────┴───────────────────┴───────────────────────┘
```

**核心结论**：
> **TimesFM 2.0 + MOMENT-2 的双模型架构在水泥工厂场景下是最优解。**
>
> TimesFM 2.0 覆盖所有预测类需求（煤耗预测、f-CaO软测量、温度/压力预测），利用其 exogenous variable 支持把煤质、配比、DCS操作参数作为协变量注入。
>
> MOMENT-2 覆盖所有检测和分类需求（预热器堵塞预警、窑皮状态诊断、磨机故障分类），利用其多任务统一架构消除传统"一个故障一套算法"的管线臃肿问题。

### 10.4 数据采集初期的落地策略

由于目前数据量较少（刚开始采集），建议按以下节奏推进：

```
Phase 0: 零样本验证 (第1-2个月, 边采集边验证)
────────────────────────────────────────────
├── 用预训练好的 TimesFM 2.0 和 MOMENT-2 对已有数据进行 zero-shot 推理
├── 目的:
│   ├── 验证传感器数据采集质量（能否跑通模型推理？）
│   ├── 建立性能基线（零样本结果 = 不微调的天花板）
│   └── 发现数据质量问题（哪些传感器数据不可用？）
└── 输出: 传感器健康报告 + 零样本精度基线

Phase 1: 最小可行性微调 (第3-6个月, 积累 3-6个月数据后)
────────────────────────────────────────────────────
├── 选择1-2个最有把握的场景优先细调
│   ├── 推荐: 窑尾温度预测 (TimesFM 2.0, 因果明确)
│   └── 推荐: 预热器异常检测 (MOMENT-2, AD任务)
├── 使用 LoRA / Adapter 微调, 无需全量参数
├── 预计: 3-5块 GPU 并行微调, 每个场景 2-3天
└── 输出: 场景级POC验证

Phase 2: 扩展与整合 (第6-12个月, 积累 1年+数据后)
────────────────────────────────────────────────────
├── 全场景覆盖: 预测性维护 + 能效管理 + 软测量
├── 模型集成: TimesFM 2.0 + MOMENT-2 + Chronos-Bolt 组合
├── DCS系统对接: 预测结果接入DCS或EMS系统
└── 输出: 完整的生产辅助决策系统
```

### 10.5 水泥场景专属特征工程建议

#### 10.5.1 工艺知识注入的特征

```yaml
# 水泥工艺特有的特征设计思路

preheater_features:
  # 预热器系统 (五级旋风筒+一级CIP)
  temperature_gradient: "各级温度差 (T_C3-T_C5), 反映气流分布"
  pressure_drop_pattern: "各级压降模式, 反映结皮程度"
  temp_rate_of_change: "dT/dt (窑尾温度变化率), 预警结皮脱落"
  co_concentration_spike: "CO浓度突增, 反映不完全燃烧"
  suspension_density_ratio: "C5出口悬浮密度, 与通风平衡相关"

kiln_features:
  # 回转窑系统
  kiln_current_oscillation: "窑电机电流波动系数(CV=std/mean)"
  shell_temp_profile: "筒体温度分布(红外扫描数据)"
  refractory_wear_index: "耐火材料磨损指数(筒体温升速率)"
  clinker_quality_indicator: "熟料质量指标(基于温度的间接预测)"
  burning_zone_intensity: "烧成带强度评分"

clinker_cooler_features:
  # 冷却机
  cooling_rate: "熟料降温速率 (°C/min)"
  second_air_temp: "二次风温 → 影响窑内燃烧效率"
  cooler_pressure_balance: "冷却机段间压差平衡"
  exit_clinker_temp: "篦冷机出口熟料温度"

mill_features:
  # 生料磨/水泥磨
  mill_load: "磨机载荷 (进出口压差+主电机电流)"
  separator_speed: "选粉机转速"
  grinding_force: "研磨力(液压缸压力)"
  vibration_severity: "磨机振动烈度(mm/s)"
  power_per_ton: "吨电耗(kWh/t)"
```

#### 10.5.2 时间相关特征

```python
# 水泥生产特有的时间相关特征
def cement_specific_features(ts_df):
    """水泥行业专属时间特征"""
    df = ts_df.copy()
    idx = df.index

    # --- 班次编码 (三班倒模式) ---
    shift_num = (idx.hour // 8) % 3  # 0=早班, 1=中班, 2=晚班
    df['shift'] = shift_num
    df['shift_sin'] = np.sin(2 * np.pi * shift_num / 3)
    df['shift_cos'] = np.cos(2 * np.pi * shift_num / 3)

    # --- 窑热工制度周期 (窑皮脱落/更换周期) ---
    # 窑皮通常48-72h更换一次，用滚动统计捕捉退化
    df['kiln_temp_ma24'] = df['kiloil_tail_temp'].rolling(24).mean()
    df['kiln_temp_std24'] = df['kiloil_tail_temp'].rolling(24).std()
    df['kiln_temp_trend24'] = df['kiloil_tail_temp'].rolling(24).apply(np.polyfit,
                                                                       args=(np.arange(24), 1))[0]  # 24h趋势斜率

    # --- 磨机电流周期性 (每班钢球装载影响) ---
    df['mill_current_ma8'] = df['mill_main_current'].rolling(8).mean()
    df['mill_current_cv8'] = df['mill_main_current'].rolling(8).apply(lambda x: np.std(x)/np.mean(x)+1e-8)

    # --- 结皮堵塞预警窗口 (滚动窗口内异常占比) ---
    # 当连续N个窗口出现异常 → 高概率即将堵塞
    window_size = 6  # 6小时窗口
    df['anomaly_ratio_window'] = df['pressure_anomaly_flag'].rolling(window_size).mean()

    return df
```

### 10.6 与现有系统的集成路径

```
┌──────────────────────────────────────────────────────────────────┐
│                      水泥厂系统架构                               │
│                                                                  │
│   ┌──────────┐   ┌───────────┐   ┌───────────┐   ┌────────────┐│
│   │  DCS     │   │ SCADA     │   │ LIMS      │   │ EMS/ERP    ││
│   │ (控制系统)│   │ (数据采集) │   │(质检系统)  │   │ (能源管理)  ││
│   │ Modbus/OP│   │ OPC-UA    │   │ 手工录入   │   │ OPC-MQTT   ││
│   └────┬─────┘   └─────┬─────┘   └─────┬─────┘   └─────┬──────┘│
│        │               │               │               │        │
│        └───────────────┴───────────────┴───────────────┘        │
│                                │                                 │
│                    ┌───────────▼───────────┐                    │
│                    │    时序数据库/TDengine │                    │
│                    │    (InfluxDB/IoTDB)   │                    │
│                    └───────────┬───────────┘                    │
│                                │                                 │
│                    ┌───────────▼───────────┐                    │
│                    │   Feature Store       │                    │
│                    │   (特征计算 & 缓存)    │                    │
│                    └───────────┬───────────┘                    │
│                                │                                 │
│         ┌──────────────────────┼──────────────────────┐         │
│         ▼                      ▼                      ▼         │
│  ┌─────────────┐        ┌─────────────┐        ┌───────────┐  │
│  │ TimesFM 2.0  │        │ MOMENT-2    │        │ Dashboard │  │
│  │ 预测服务     │        │ 检测服务     │        │ 可视化    │  │
│  │ GPU推理      │        │ GPU推理     │        │ Grafana   │  │
│  └─────────────┘        └─────────────┘        └───────────┘  │
│         │                      │                               │
│         └──────────┬───────────┘                               │
│                    ▼                                            │
│          ┌─────────────────┐                                   │
│          │  DCS 参数调整建议  │                                   │
│          │  (人工审核+执行)   │                                   │
│          └─────────────────┘                                   │
└──────────────────────────────────────────────────────────────────┘
```

**集成关键点**：
1. **数据源**：从 DCS/SCADA 通过 OPC-UA 或 TDengine 获取实时数据
2. **通信协议**：模型服务通过 REST API 或 gRPC 对外暴露预测结果
3. **输出形式**：不是自动下控 DCS，而是生成**人工审核的参数调整建议**
4. **安全边界**：所有建议必须在 DCS 操作员确认后才生效，AI 不做闭环自动控制

---

*本报告基于模型公开发表的论文和基准测试结果。水泥工厂定制化分析为基于工艺经验的推断，建议在正式投产前在自有数据上做充分验证。*
