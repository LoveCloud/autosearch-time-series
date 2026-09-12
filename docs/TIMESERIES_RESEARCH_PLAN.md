# 水泥行业时序模型微调方案

## 一、时序预训练模型调研

### 1.1 模型对比
回转窑，NOx,过程

| 模型                         | 参数量       | 预训练数据       | 架构                  | 微调难度 | 推理速度 | 适用场景       |
| -------------------------- | --------- | ----------- | ------------------- | ---- | ---- | ---------- |
| **TimesFM** (Google)       | 200M      | 1000亿+时间点   | Transformer-Decoder | 低    | 快    | 零样本预测、长时序  |
| **MOMENT** (AutonLab)      | 40M-1B    | T5数据集       | Transformer-Encoder | 中    | 中    | 分类、预测、异常检测 |
| **Chronos** (Amazon)       | 20M-710M  | 多源时序数据      | Transformer-Decoder | 低    | 快    | 概率预测、分位数   |
| **Timer-XL** (THUDM)       | 100M-300M | 实时序列数据      | Transformer         | 中    | 中    | 长序列建模      |
| **Lag-Llama** (Salesforce) | 500M      | Lag-Dataset | LLaMA变体             | 高    | 慢    | 通用预测       |
| **TimeLLM**                | 7B        | 预训练LLM      | LLM+投影层             | 高    | 慢    | 多模态时序      |

### 1.2 模型选择建议

**主力模型（推荐优先级）：**

1. **MOMENT-1-large** - 最适合工业场景
   
   - 优势：专门针对时序数据设计，支持多变量输入
   - 适合：质量预测、异常检测

2. **TimesFM** - Google出品，性能稳定
   
   - 优势：零样本能力强，训练数据最多
   - 适合：快速验证、长时序预测

3. **Chronos-T5** - 概率预测能力强
   
   - 优势：提供预测区间，量化不确定性
   - 适合：RTO优化场景

4. **Timer-XL** - 长序列与多任务统一
   
   - 优势：长上下文建模、生成式统一架构，预测/插补/异常检测一体
   - 适合：超长时序、多任务统一场景

**对比方案（传统机器学习）：**

- Gradient Boosting (XGBoost/LightGBM)
- Random Forest
- LSTM/GRU (深度学习基线)

---

## 二、预测滞后问题分析

### 2.1 滞后产生的原因

```
工业时序预测的滞后问题根源：

1. **数据层面**
   - 传感器采样延迟（物理延迟）
   - 数据传输和处理延迟
   - 质量指标的实验室检测延迟（如水泥强度需要28天）

2. **模型层面**
   - 损失函数只优化MSE，导致模型倾向预测移动平均
   - 编码器提取的特征过于平滑
   - 缺少对变化趋势的显式建模

3. **特征层面**
   - 过度依赖历史值（lag features）
   - 缺少前向指标（leading indicators）
   - 未捕捉工艺机理关系
```

### 2.2 解决策略

| 策略     | 实施难度 | 预期效果 | 实施优先级  |
| ------ | ---- | ---- | ------ |
| 损失函数改进 | ★★☆  | ★★★★ | P0（最高） |
| 特征工程优化 | ★☆☆  | ★★★☆ | P0     |
| 模型架构改进 | ★★★  | ★★★★ | P1     |
| 数据增强   | ★★☆  | ★★★☆ | P1     |
| 集成学习   | ★☆☆  | ★★☆☆ | P2     |

---

## 三、完整微调架构设计

### 3.1 数据预处理流程

当前数据：`fcao.csv`，小时级，约 1211 条（2025-05-01 ~ 2025-08-20）。目标为 **游离氧化钙（f-CaO）**，另有 18 个工艺变量（喂料量、窑头/窑尾喂煤量、各级温度与压力、窑电流、窑转速、篦冷机参数等）。GBDT 基线已证明：lag1 重要性约 0.55，目标强自回归；预处理的首要目标是 **不破坏拐点、不引入未来信息、不把真实工况当脏数据删掉**。

#### 3.1.1 总体步骤（必须按序）

```
原始 CSV
  │
  ├─ Step 1  质量体检（schema / 时间轴 / 缺失 / 物理范围）
  ├─ Step 2  时间对齐与重采样（统一到整点小时）
  ├─ Step 3  缺失值处理（短缺口插值，长缺口打标）
  ├─ Step 4  异常值处理（物理硬约束 + 统计软约束，保留工况突变）
  ├─ Step 5  停机/无效样本识别（可选掩码，不直接删除时间轴）
  ├─ Step 6  按时间切分 train / val / test（禁止 shuffle）
  ├─ Step 7  仅在训练集上拟合 scaler / 分位数阈值
  └─ Step 8  特征工程（见 3.2，全部用 t 及以前的信息）
```

原则：

1. **先体检后清洗**：每一步留下样本数、缺失率、被修正点数，便于回滚。
2. **先切分后拟合**：均值、标准差、RobustScaler、异常阈值只在训练集计算，再 transform 到 val/test。
3. **真实扰动优先保留**：f-CaO 从 0.9% 跳到 2.5% 往往是欠烧，不是噪声；清洗过度会抹掉模型最该学习的拐点。
4. **树模型与神经网络分流**：GBDT 可不做标准化；MOMENT / TimesFM / Chronos 必须按通道标准化。

#### 3.1.2 Step 1：数据质量体检

| 检查项 | 方法 | 判定 / 动作 |
| --- | --- | --- |
| 时间列解析 | `pd.to_datetime`，按时间升序 | 解析失败行丢弃并记日志 |
| 重复时间戳 | `duplicated(time)` | 同秒多样本取中位数（抗尖刺） |
| 采样间隔 | `diff(time)` | 中位间隔应为 1h；出现 2h+ 记为缺口 |
| 缺列 / 类型 | 与约定 schema 比对 | 缺工艺列则该通道全 NaN，不静默填 0 |
| 缺失率 | 按列 `isna().mean()` | <5% 可插值；5–20% 插值 + 缺失指示；>20% 该列降级或剔除 |
| 物理范围 | 见下表硬边界 | 越界先标为可疑，再决定截断或置 NaN |
| 常数列 | `std ≈ 0` | 剔除，避免归一化除零 |
| 目标分布 | 直方图 + 分位数 | f-CaO 右偏、存在 >3% 尖峰，后续用 RobustScaler |

**水泥窑变量物理硬边界（超出则视为传感器故障，置 NaN 后走缺失流程）：**

| 变量 | 合理范围（经验） | 说明 |
| --- | --- | --- |
| 游离氧化钙 | 0.05 ~ 4.5 % | 当前数据 max=5.0，疑似截幅或化验异常 |
| 喂料量 | 100 ~ 250 t/h | 过低多为停窑或断料 |
| 窑头/窑尾喂煤量 | 2 ~ 15 t/h | 接近 0 视为停煤 |
| 分解炉出口温度 | 800 ~ 950 °C | 过低未分解，过高掉料风险 |
| 窑尾烟室温度 | 850 ~ 1150 °C | |
| 二次风温 | 900 ~ 1300 °C | 当前 max=1300，疑似传感器上限 |
| 三次风温 | 700 ~ 1100 °C | |
| C1 出口温度 | 280 ~ 420 °C | |
| C1 出口压力 A | -6000 ~ -3000 Pa | 负压系统 |
| 窑转速 | 2.5 ~ 5.0 r/min | |
| 窑电流 | 200 ~ 900 A | 过低可能空窑 |
| 篦冷机出熟料温度 | 40 ~ 250 °C | <40 多为停机冷却 |

体检输出：缺失热力图、缺口列表、越界计数、各列分位数表。后续清洗以这份报告为准，避免“看不见问题就填均值”。

#### 3.1.3 Step 2：时间对齐

小时级工业数据常见问题：整点偏移（`:03` 而非 `:00`）、丢点、化验滞后贴到错误小时。

**方法：**

1. 将时间戳规范到整点：`dt.floor('h')`（或按采集约定 `round`）。
2. 生成完整小时索引：`pd.date_range(start, end, freq='h')`，左连接原始表，缺口显式为 NaN。
3. 同一整点多条记录：工艺量取中位数；f-CaO 若为化验值，取该小时最后一次有效化验（更接近“当前质量”）。
4. **不对齐不同采样频率时禁止前向乱填**：若未来有 1 分钟级 DCS + 小时级化验，DCS 先 resample 到小时（mean），再与化验 merge，化验列允许稀疏。

当前 `fcao.csv` 中位间隔已是 1h，这一步主要补丢点、消重复。

#### 3.1.4 Step 3：缺失值处理

按 **缺口长度** 和 **变量角色** 分别处理，禁止全局 `fillna(0)` 或全表均值填充。

| 缺口长度 | 工艺变量 | 目标 f-CaO |
| --- | --- | --- |
| 1h | 线性插值或时间插值 | 线性插值 |
| 2–6h | 时间插值；同时写 `miss_flag` | 时间插值 + `target_miss_flag` |
| >6h | 不插值，保留 NaN；该窗口不进训练集，或用掩码告诉模型 | 同左；化验长缺失不可“编造质量” |
| 序列首尾 | `bfill` / `ffill` 各最多 2 步，超出则丢弃 | 同左 |

**步骤：**

1. 对每列计算连续 NaN 游程长度。
2. 短缺口：`interpolate(method='time')`。
3. 同步生成缺失指示特征 `isna().astype(int)`（至少对目标、喂煤、二次风温、窑电流）。缺失本身是工况信号（掉线、停检）。
4. 插值后再做一次物理范围检查，插值越界则回退为 NaN。
5. 特征工程产生的 rolling 窗口不足部分：用 `min_periods` 控制，宁可丢样本也不拿半窗口均值冒充稳态。

**不要用的方法：** KNN 填补跨时间近邻（易泄漏）、用未来值 `bfill` 填中间长缺口、用全局均值填 f-CaO。

#### 3.1.5 Step 4：异常值检测与处理

分两层，避免把“欠烧尖峰”当成离群点剪掉。

**层 A — 物理硬异常（传感器故障）**

- 越出 3.1.2 硬边界 → 置 NaN → 走缺失流程。
- 相邻小时变化超过工艺不可能速度，例如二次风温 1h 内变化 >150°C、喂料量变化 >40 t/h：标为尖刺。处理方法：用前后 1 点中位数替换（Hampel 一步），并写 `spike_flag`。

**层 B — 统计软异常（仅用于加权/标记，默认不改值）**

在 **训练集** 上估计，再应用到全量：

| 方法 | 用法 | 备注 |
| --- | --- | --- |
| IQR（1.5× 或 3×） | 标记右尾 f-CaO、篦冷机温度 | 比 3σ 更适合偏态 |
| 滚动 Hampel / MAD | 窗口 24h，阈值 3.5×MAD | 对局部尖刺比对全局 3σ 稳 |
| 3σ（可选） | 仅对近似正态的温度通道 | 不作为 f-CaO 的主规则 |

**处理策略（抗滞后关键）：**

- **默认保留** 统计离群点，只加 `outlier_flag`。f-CaO=3%+ 正是模型要跟上的工况。
- 确认是传感器故障（连续卡死在量程上限，如二次风温长时间=1300）→ 置 NaN。
- 训练时可用 **样本权重**：离群但真实的点权重 1.0～1.5（加强拐点学习），故障点权重 0。
- 禁止对目标做 Winsorize 后再评 R²——那会人为抬高拟合、压掉峰值、加重滞后观感。

#### 3.1.6 Step 5：停机 / 无效工况掩码

满足任一条件视为非正常生产，打 `running=0`：

- 喂料量低于历史 5% 分位且窑电流同时偏低
- 窑转速接近下限并持续 ≥2h
- 连续多通道同时越界

**用法：** 时间轴保留；训练可降权或剔除；评估分“全量”和“仅运行段”两套指标，避免停机段把 R² 刷高或刷低。不要把停机前后的过渡段删掉——过渡段是领先指标最有价值的区间。

#### 3.1.7 Step 6：时间切分（防泄漏）

工业时序禁止随机划分。

| 集合 | 比例 | 取法 |
| --- | --- | --- |
| train | 前 80% | 只在其上拟合 scaler、异常阈值、特征选择 |
| val | 随后 10% | 调参、早停（R² + 滞后指标） |
| test | 最后 10% | 只评一次 |

补充：

- 窗口模型（MOMENT 输入 512 步）：切分点按 **原始时间下标**，窗口不得跨过 test 起点去“借用”测试段目标。val/test 窗口可以回看切分点之前的输入（因果），但不能把切分点之后的 y 放进训练。
- 小样本可改为 **walk-forward**（与现有 3 折、按波动率加权的验证一致）：第 i 折只用该折起点之前的数据训练。
- 特征中的 `shift` / `rolling` 全部在 **全序列按时间计算之后再按行切分**，不要对 train/test 分别 rolling（边界会错），也不要在切分前用未来窗口。

#### 3.1.8 Step 7：归一化 工艺，差分（差能，负荷）数据解耦

| 模型 | 方法 | 拟合范围 | 原因 |
| --- | --- | --- | --- |
| GBDT / RF | 不缩放，或仅对线性辅助项缩放 | — | 树对单调变换不敏感 |
| MOMENT / Timer-XL | 按通道 StandardScaler 或 RobustScaler | 仅 train | 多通道量纲差 10³（压力 vs 煤量） |
| TimesFM / Chronos | 按序列实例归一化（rev-in / mean-std） | 当前窗口 | 与预训练习惯一致 |
| 线性 / MLP head | RobustScaler（中心=中位数，尺度=IQR） | 仅 train | f-CaO 右偏、尖峰多，比 z-score 稳 |

**步骤：**

1. 在 train 上 `fit`：对每个数值通道存 `center`, `scale`（`scale` 下限 1e-6）。
2. 二元特征（`trend_up`、`miss_flag`）不参与缩放。
3. 比值/机理特征在 **原始量纲上先算**，再对结果缩放，避免“先标准化再相除”破坏物理意义。
4. 预测结束后用目标通道的 `center/scale` 反变换，再算 R² / MSE（必须在原始 % 量纲上评估）。
5. scaler 与特征列名一起落盘，推理时校验列顺序。

#### 3.1.9 预处理验收清单

- [ ] 无未来时间戳进入训练样本的 X 或 y
- [ ] train/val/test 时间互不重叠（窗口输入回看除外）
- [ ] 缺失指示列已生成；长缺口未用均值“补全成假稳态”
- [ ] f-CaO 真实高峰未被 Winsorize
- [ ] 二次风温=1300 等截幅点已标记
- [ ] 神经网络输入各通道方差量级接近
- [ ] 记录清洗前后样本数：当前约 1211 → 丢点/rolling 预热后预计 1150+ 可用

---

### 3.2 抗滞后特征工程

#### 3.2.1 设计原则

滞后的特征根因是 **过度依赖目标自身的 lag**（当前 GBDT：lag1 重要性 0.55）。模型学会“把上一小时的 f-CaO 再抄一遍”，曲线看起来跟得上均值，拐点却晚 1～3 步。

因此特征要同时提供三类信息：

| 信息 | 回答的问题 | 典型特征 |
| --- | --- | --- |
| 水平 | 现在质量在哪 | lag、滚动均值 |
| 运动 | 正在往哪走、有多快 | 差分、变化率、方向、加速度 |
| 机制 | 工艺侧是否已经先动了 | 风温/煤量/窑电流的变化、煤料比、燃烧强度 |
| 工况 | 还能不能信历史规律 | 滚动标准差、极差、regime 编码 |

**硬约束（防泄漏）：**

- 预测 `y(t+h)` 时，所有特征只能用 `≤ t` 的观测。
- 对目标派生特征必须先 `shift(1)` 再 rolling：`y.shift(1).rolling(w).mean()`。当前 `train.py` 已这样做，后续特征保持同一写法。
- 工艺变量若在时刻 t 已采集完成，可用 `x(t)` 预测 `y(t+1)`（DCS 领先于化验）；**不可**用 `y(t)` 的未 shift 滚动窗口去预测 `y(t)` 本身。
- 交叉相关选领先阶数时，只在训练集上估计。

**推荐窗口（小时级）：** lag ∈ {1, 2, 3, 6, 12, 24}；rolling ∈ {6, 12, 24, 48}。对应 1h 响应、半班、一班、两天，与水泥窑热惯性匹配。

#### 3.2.2 特征清单与优先级

| 组别 | 特征 | 优先级 | 主要服务模型 | 抗滞后作用 |
| --- | --- | --- | --- | --- |
| A 水平 | `lag1/2/3/6/12/24` | P0 | 全部 | 基线自回归，不可少但权重应被其他组稀释 |
| A 水平 | `roll_mean/min/max` | P0 | GBDT / 融合 | 局部基线，避免把噪声当趋势 |
| B 运动 | `diff1`, `diff2` | P0 | 全部 | 瞬时变化量与加速度 |
| B 运动 | `rate_k`, `pct_change_k` | P0 | GBDT | 多尺度速度，可比、抗尺度 |
| B 运动 | `trend_up`, `trend_accel` | P0 | GBDT | 强方向信号，树模型极友好 |
| B 运动 | EWMA 及 EWMA 差 | P1 | 全部 | 平滑趋势，α=0.3 强调近期 |
| C 波动 | `vol_w`, `range_w`, `cv_w` | P0 | 全部 | 检测 regime change |
| C 波动 | `vol` 的差分、regime 编码 | P1 | GBDT | 告诉模型何时不该信长 lag |
| D 工艺 | 18 个原始 DCS | P0 | 全部 | 当前 GBDT 中二次风温、窑电流、喂煤已进 Top |
| D 工艺 | 煤料比、总煤、风温差/比、窑负荷 | P0 | 全部 | 机理压缩，比原始更接近因果 |
| E 领先 | 工艺变量的 `diff1` / `rate`（二次风温、窑电流、喂煤、窑速） | P0 | 全部 | **真正的领先信息** |
| E 领先 | 交叉相关选定的 `x(t-k)` | P1 | GBDT | 只保留验证有效的 k |
| F 交互 | 燃烧强度、物料通量等 | P1 | GBDT | 非线性组合，预训练模型可少做 |
| G 日历 | hour、班次、是否周末 | P2 | GBDT | 样本仅约 50 天，先弱用，防过拟合 |

实施顺序：先 A+D（复现 R²≈0.60）→ 加 B+C+E（主攻滞后）→ 再 F，用 val 上的方向准确率 / 峰值对齐决定去留。

#### 3.2.3 A. 水平特征：lag 与滚动统计

**步骤：**

1. 目标 lag：`lag_k = y.shift(k)`，k=1,2,3,6,12,24。
2. 滚动统计必须基于已发生的目标：

```text
base = y.shift(1)
roll_mean_w = base.rolling(w, min_periods=w).mean()
roll_std_w  = base.rolling(w, min_periods=w).std()
roll_min_w / roll_max_w 同理
```

3. 相对位置：`y_lag1 - roll_mean_24`（相对一班均值的偏离），帮助区分“高位振荡”和“低位抬升”。
4. EWMA：`ewm(alpha=0.3, adjust=False).mean()` 作用于 `y.shift(1)`；再构造 `lag1 - ewma`（短期相对平滑趋势的残差）。

lag 解决的是水平，**不解决拐点**。后续运动/领先特征的目的，就是把模型从“抄 lag1”推向“看变化和工艺”。

#### 3.2.4 B. 运动特征：差分、变化率、方向

三者互补，不要互相替代。

**（1）差分 = 绝对变化量（瞬时位移）**

```text
diff1(t) = y(t) - y(t-1)          单位：与 y 相同（百分点）
diff2(t) = diff1(t) - diff1(t-1)  加速度
```

- 作用：保留幅度；突变点（+0.5%）直接可见。
- 预测 t+1 时应用 `diff1.shift(0)` 仅当 y(t) 已观测；若任务是用 t-1 及以前预测 t，则全部再 shift(1)。
- 对工艺量同样做 `diff1`（见 3.2.6），往往比目标自身的 diff 更领先。

**（2）变化率 = 平均速度（多尺度、可比）**

```text
rate_k(t) = [y(t) - y(t-k)] / k
pct_k(t)  = [y(t) - y(t-k)] / (|y(t-k)| + ε)
```

| 维度 | 差分 | 变化率 |
| --- | --- | --- |
| 公式 | y(t)-y(t-1) | [y(t)-y(t-k)]/k |
| 窗口 | 固定 1 步 | 可变 1/2/3/6/12/24 |
| 含义 | 瞬时变化量 | 平均变化速度 |
| 尺度 | 受 y 量纲影响 | 不同 k 之间可比 |
| 噪声 | 较敏感 | 较长 k 更稳 |

推荐 k∈{1,2,3,6,12,24}。短 k 抓拐点，长 k 抓班次趋势。`rate_1` 与 `diff1` 数值相同，保留一个即可；**从 k=2 起变化率不可删**。

**（3）方向特征 = 离散化的运动符号**

```text
trend_up    = 1[diff1 > 0]     上升 / 非上升
trend_accel = 1[diff2 > 0]     加速 / 非加速
```

| trend_up | trend_accel | 状态 | 物理含义 |
| --- | --- | --- | --- |
| 1 | 1 | 上升加速 | 欠烧可能在恶化，预测应更激进 |
| 1 | 0 | 上升减速 | 拐点前兆，可能即将回落 |
| 0 | 1 | 下降减速 | 可能触底 |
| 0 | 0 | 下降加速 | 继续下行 |

连续特征给幅度，离散特征给树模型可切的规则。两者都保留。可选：连续上升步数 `run_length`（连续 `trend_up=1` 的小时数），用于识别持续恶化。

**（4）小例子（f-CaO %）**

| t | y | diff1 | diff2 | rate_3 | trend_up | trend_accel |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.0 | — | — | — | — | — |
| 2 | 2.2 | +0.2 | — | — | 1 | — |
| 3 | 2.5 | +0.3 | +0.1 | — | 1 | 1 |
| 4 | 2.7 | +0.2 | −0.1 | 0.23 | 1 | 0 |
| 5 | 2.6 | −0.1 | −0.3 | 0.13 | 0 | 0 |

t=4 已是“上升但减速”，t=5 转向。只靠 lag/均值的模型在 t=4 仍会往 2.8+ 抄，方向+加速度能提前一个点收手。

#### 3.2.5 C. 波动特征：捕捉工况切换（regime change）

```text
vol_w   = y.shift(1).rolling(w).std()
range_w = y.shift(1).rolling(w).max() - y.shift(1).rolling(w).min()
cv_w    = vol_w / (|roll_mean_w| + ε)
dvol_w  = vol_w.diff(1)
```

w∈{6,12,24}。`vol` 刻画整体离散；`range` 对单峰更敏感；`cv` 去掉水平尺度；`dvol` 刻画“波动是否正在起来”。

**为何能抗滞后：** 高波动时 lag 所代表的“未来像过去”假设失效，模型应加大工艺领先特征权重。多窗口组合可区分瞬时扰动 / 持续异常 / 正在恢复：

| vol_6 | vol_24 | 解读 |
| --- | --- | --- |
| 低 | 低 | 稳态，可信 lag |
| 高 | 低 | 突发扰动，信短窗口与 DCS |
| 高 | 高 | 持续异常 |
| 低 | 高 | 正在恢复 |

可选离散 `regime_state`（稳态 / 突发 / 持续异常 / 恢复 / 过渡），阈值在 **训练集** 上用 vol 分位数标定（例如 25%/75%），再应用到 val/test，禁止用全数据分位数。

#### 3.2.6 D. 工艺机理特征（在原始量纲上构造）

用现有 18 个 DCS 列做压缩，而不是再堆原始值的高阶多项式。

**物料与燃料**

| 特征 | 公式 | 机理 |
| --- | --- | --- |
| 总喂煤量 | 窑头喂煤量 + 窑尾喂煤量 | 总热输入 |
| 头尾煤比 | 窑头喂煤量 / (窑尾喂煤量 + ε) | 窑内 vs 分解炉热分配 |
| 煤料比 | 总喂煤量 / (喂料量 + ε) | 单位生料热耗，f-CaO 核心驱动 |
| 物料通量 | 窑转速 × 喂料量 | 停留时间代理：转速↑、料↑ → 煅烧时间↓ → f-CaO↑ |

**热工与风**

| 特征 | 公式 | 机理 |
| --- | --- | --- |
| 烧成带代理 | 二次风温 | GBDT 已第 2 重要；风温↑ 通常熟料煅烧更充分、f-CaO↓（滞后数小时） |
| 分解能力 | 分解炉出口温度、C5 下料管温度 | 入窑分解率 |
| 窑尾热状态 | 窑尾烟室温度、C1 出口温度/压力 | 系统通风与热工制度 |
| 风温差 | 二次风温 − 三次风温 | 篦冷机热回收是否异常 |
| 风温比 | 二次风温 / (三次风温 + ε) | 无量纲热回收 |
| 燃烧强度 | 二次风温 × 总喂煤量 | 热输入 × 热环境 |

**负荷与冷却**

| 特征 | 公式 | 机理 |
| --- | --- | --- |
| 窑负荷 | 窑电流 / (窑转速 + ε) | 电流↑ 常对应窑内填充/结圈/负荷↑ |
| 篦冷负荷 | (一段篦速 + 二段篦速) / 2 | 冷却速度影响二次风温，进而影响回窑热 |
| 篦下压差 | F1A − F1B，F1B − F2 | 料层厚度代理 |
| 出料温度 | 篦冷机出熟料温度 | 冷却端状态；过高常伴随二次风温异常 |

构造步骤：原始列 → 上述比值/乘积 → 再对各机理特征做 `diff1` 和 `rate_3`（变化往往比绝对值更领先）→ 最后才 scaler。

#### 3.2.7 E. 领先指标（抗滞后的主力）

目标 lag 再多也是滞后的。领先信息来自 **已变化、且物理上先于 f-CaO 的工艺量**。

**筛选步骤（只在 train 上做）：**

1. 对每个工艺变量 x 与目标 y，计算滞后互相关：k=0…12，`corr(x(t-k), y(t+1))`。
2. 记录使 |corr| 最大的 k* 和符号。
3. 保留满足：|corr| 高于该 x 在 k=0 的相关、且 k*≥0、在工艺上可解释。
4. 输出特征：`x(t)`、`x.diff1(t)`、`x.rate_3(t)`，必要时 `x.shift(k*)`。

**优先考察（与现有重要性一致）：**

| 领先变量 | 预期方向（需用数据确认） | 典型领先 |
| --- | --- | --- |
| 二次风温及其 diff | 风温升 → 后续 f-CaO 降 | 1–3h |
| 窑头/总喂煤及其 diff | 煤增且通风不足 → f-CaO 升 | 1–4h |
| 煤料比 diff | 热耗相对生料变化 | 1–3h |
| 窑电流 diff | 负荷/结圈变化 | 1–2h |
| 窑转速 diff | 停留时间变短 → f-CaO 升 | 1–2h |
| 分解炉出口温度 | 分解不足 → 入窑负担↑ | 2–5h |
| 喂料量 diff | 加料冲击 | 2–6h（热惯性更长） |

**使用规则：** 领先特征进模型时，同步保留其变化率，而不是只放绝对值。绝对值描述工作点，差分描述“操作员刚动了什么”——后者才打拐点。

#### 3.2.8 F. 交互与日历（P1/P2）

只保留可解释的少量交互，避免 18×18 爆炸（样本仅 ~1200）：

- `二次风温 × 总喂煤量`（已作燃烧强度）
- `煤料比 × 窑转速`（热耗 × 停留）
- `窑电流 × 喂料量`（负荷一致性：两者同向升更可信）

日历：`hour`（0–23，可 sin/cos 编码）、`shift_id`（0–7 / 8–16 / 16–24 三班）。样本跨度约 50 天，**先不加月份/星期**，否则 val 容易虚高。

#### 3.2.9 分模型怎么用这些特征

| 模型 | 输入方式 | 建议 |
| --- | --- | --- |
| GBDT | 宽表，一行一样本 | A–E 全上；F 小量；不做标准化；用重要性 + 方向准确率剪枝 |
| LSTM | 多通道窗口 | 原始 19 通道 + 机理 8 通道 + 目标 diff；窗口内标准化 |
| MOMENT | 多变量序列，patch | **不要**把 80 维手工特征都当通道。通道 = 19 原始 + 6～10 个机理/领先；lag/diff 可作为额外通道（3～6 条），或在 head 侧与 embedding 拼接 |
| TimesFM / Chronos | 主序列 + 协变量（若接口支持） | 目标序列为主；协变量优先二次风温、煤料比、窑电流、窑转速 |
| 融合 | embedding ∥ 手工向量 | 手工向量用 GBDT 的 Top 特征，避免与 encoder 重复堆 lag |

通道膨胀警告：MOMENT-small 在 ~1200 点上，通道从 19 增到 40+ 极易过拟合。手工特征优先进 **GBDT 和预测头**，而不是全部塞进预训练编码器。

#### 3.2.10 特征生成步骤（落地顺序）

```
1. 预处理完成的小时表 df（含 running / miss_flag / spike_flag）
2. 在原始量纲构造 D 组机理列
3. 对目标构造 A 组：shift → lag / rolling / ewma（全部基于 y.shift(1)）
4. 对目标构造 B 组：diff1/diff2、rate_k、pct_k、trend_up/accel
5. 对目标构造 C 组：vol/range/cv（基于 y.shift(1)）
6. 对二次风温、总煤、煤料比、窑电流、窑转速、喂料量、分解炉温度
   构造 E 组：diff1、rate_3（及 train 上选出的 shift(k*)）
7. 可选 F 组交互、G 组日历
8. dropna：丢掉 rolling 预热段（约 max_window 行）
9. 按 3.1.7 切分；仅 train 上：
      - 互相关筛选 E
      - 删除常数列、|corr|>0.98 的重复列（保留可解释的那一个）
      - GBDT 初步拟合，去掉重要性垫底且去掉后 val 方向准确率不降的列
10. 对神经网络通道 fit scaler（二元列跳过）
```

**剪枝经验阈值（小样本）：** 最终宽表特征数建议 GBDT ≤ 60；神经网络通道 ≤ 30。当前基线约 6 lag + 8 rolling + 18 工艺 ≈ 32 维、R²≈0.60；新增应以 **val 方向准确率、峰值对齐、lag 相关** 是否改善为准，而不是以训练 R² 为准。

#### 3.2.11 特征验收（与滞后指标挂钩）

新增一组特征只有同时满足才留下：

1. val R² 不下降超过 0.01（允许为换及时性付出很小精度）
2. `lag_correlation` 更接近 0，或峰值对齐误差下降
3. `direction_accuracy` 上升
4. 特征在训练集上的 SHAP / 重要性可解释，且不是“目标未来值”的变体

若只涨 R²、滞后指标变差：通常是又在加重 lag1/roll_mean，应回退。

### 3.3 损失函数设计（核心创新）

```python
class AntiLagLoss(nn.Module):
    """
    抗滞后损失函数

    思想：不仅要预测准确，还要预测及时
    """

    def __init__(self, 
                 mse_weight=1.0,      # MSE权重
                 trend_weight=2.0,    # 趋势一致性权重（高）
                 timing_weight=1.5,   # 时间对齐权重（中）
                 smooth_penalty=0.3): # 过度平滑惩罚（低）
        super().__init__()
        self.mse_weight = mse_weight
        self.trend_weight = trend_weight
        self.timing_weight = timing_weight
        self.smooth_penalty = smooth_penalty

    def forward(self, y_pred, y_true):
        """
        y_pred: (batch, horizon)
        y_true: (batch, horizon)
        """
        # 1. 标准MSE损失
        mse_loss = F.mse_loss(y_pred, y_true)

        # 2. 趋势一致性损失（核心）
        # 强制预测值的变化方向与真实值一致
        pred_diff = y_pred[:, 1:] - y_pred[:, :-1]
        true_diff = y_true[:, 1:] - y_true[:, :-1]

        # 方向一致性：同号为正，异号为负
        direction_consistency = torch.sign(pred_diff) * torch.sign(true_diff)
        trend_loss = torch.mean(F.relu(-direction_consistency))  # 惩罚方向不一致

        # 变化幅度损失
        magnitude_loss = F.mse_loss(pred_diff, true_diff)
        trend_total = trend_loss + 0.5 * magnitude_loss

        # 3. 时间对齐损失（DTW近似）
        # 惩罚预测曲线相对真实曲线的时间偏移
        timing_loss = self._dtw_loss(y_pred, y_true)

        # 4. 过度平滑惩罚
        # 惩罚预测曲线过于平坦
        pred_variance = torch.var(y_pred, dim=1).mean()
        true_variance = torch.var(y_true, dim=1).mean()
        smooth_penalty = F.relu(true_variance - pred_variance)  # 预测方差不应小于真实方差

        # 总损失
        total_loss = (
            self.mse_weight * mse_loss +
            self.trend_weight * trend_total +
            self.timing_weight * timing_loss +
            self.smooth_penalty * smooth_penalty
        )

        return total_loss, {
            'mse': mse_loss.item(),
            'trend': trend_total.item(),
            'timing': timing_loss.item(),
            'smooth': smooth_penalty.item()
        }

    def _dtw_loss(self, y_pred, y_true):
        """
        动态时间规整（DTW）损失的可微近似
        使用soft-DTW算法
        """
        # 简化版本：使用滑动窗口最小MSE
        horizon = y_pred.shape[1]
        shift_range = min(3, horizon // 4)  # 允许±3步的时间偏移

        min_loss = F.mse_loss(y_pred, y_true)
        for shift in range(1, shift_range + 1):
            # 向前偏移
            if shift < horizon:
                shifted_loss_fwd = F.mse_loss(
                    y_pred[:, :-shift], 
                    y_true[:, shift:]
                )
                min_loss = torch.min(min_loss, shifted_loss_fwd)

            # 向后偏移
            if shift < horizon:
                shifted_loss_bwd = F.mse_loss(
                    y_pred[:, shift:], 
                    y_true[:, :-shift]
                )
                min_loss = torch.min(min_loss, shifted_loss_bwd)

        # 返回时间对齐误差（原始MSE - 最小MSE）
        return F.mse_loss(y_pred, y_true) - min_loss.detach() + min_loss
```

### 3.4 模型微调策略

```python
class TimeSeriesFinetuner:
    """
    时序模型微调器
    支持：MOMENT, TimesFM, Chronos, Timer-XL
    """

    def __init__(self, 
                 model_name: str,
                 freeze_encoder: bool = True,
                 head_config: dict = None):
        """
        参数：
        - model_name: "MOMENT" | "TimesFM" | "Chronos" | "Timer-XL"
        - freeze_encoder: 是否冻结预训练编码器（推荐True）
        - head_config: 预测头配置
        """
        self.model_name = model_name
        self.freeze_encoder = freeze_encoder
        self.head_config = head_config or {
            'hidden_dims': [256, 128],
            'dropout': 0.2,
            'activation': 'gelu'
        }

    def build_model(self, input_len, horizon, n_channels):
        """
        构建微调模型：
        1. 加载预训练编码器
        2. 冻结编码器参数（可选）
        3. 添加任务相关的预测头
        """
        if self.model_name == "MOMENT":
            encoder = self._load_moment_encoder()
        elif self.model_name == "TimesFM":
            encoder = self._load_timesfm_encoder()
        elif self.model_name == "Chronos":
            encoder = self._load_chronos_encoder()
        elif self.model_name == "Timer-XL":
            encoder = self._load_timer_xl_encoder()

        # 冻结编码器
        if self.freeze_encoder:
            for param in encoder.parameters():
                param.requires_grad = False

        # 构建预测头
        head = self._build_prediction_head(
            encoder.hidden_dim, 
            horizon, 
            n_channels
        )

        return nn.Sequential(encoder, head)

    def _build_prediction_head(self, input_dim, horizon, n_channels):
        """
        设计原则：
        1. 多层MLP，逐步降维
        2. LayerNorm稳定训练
        3. Dropout防止过拟合
        4. 残差连接（如果维度匹配）
        """
        layers = []
        dims = [input_dim] + self.head_config['hidden_dims'] + [horizon * n_channels]

        for i in range(len(dims) - 1):
            layers.extend([
                nn.Linear(dims[i], dims[i+1]),
                nn.LayerNorm(dims[i+1]) if i < len(dims) - 2 else nn.Identity(),
                nn.GELU() if i < len(dims) - 2 else nn.Identity(),
                nn.Dropout(self.head_config['dropout']) if i < len(dims) - 2 else nn.Identity()
            ])

        return nn.Sequential(*layers)

    def train(self, 
              train_loader, 
              val_loader, 
              n_epochs=50,
              lr=5e-4,
              early_stop_patience=10):
        """
        训练策略：
        1. 分阶段训练
           - Stage 1: 只训练head（10 epochs）
           - Stage 2: 微调全模型（lr降低10x）

        2. 学习率调度
           - Warmup: 前10%步数线性增长
           - Cosine annealing: 后续余弦衰减

        3. 梯度裁剪：防止梯度爆炸

        4. 早停：基于验证集R²
        """
        pass
```

---

## 四、完整实验方案

### 4.1 实验矩阵

| 实验组               | 模型       | 特征工程              | 损失函数        | 预期R²     | 预期滞后改善   |
| ----------------- | -------- | ----------------- | ----------- | -------- | -------- |
| E1-Baseline       | GBDT     | Lag+Roll          | MSE         | 0.60     | 基线       |
| E2-LSTM           | LSTM     | Lag+Roll          | MSE         | 0.65     | +10%     |
| E3-MOMENT-vanilla | MOMENT   | Raw               | MSE         | 0.70     | +15%     |
| E4-MOMENT-ft      | MOMENT   | Lag+Trend+Process | MSE         | 0.75     | +20%     |
| E5-MOMENT-antilag | MOMENT   | Full              | AntiLagLoss | **0.80** | **+40%** |
| E6-TimesFM        | TimesFM  | Full              | AntiLagLoss | 0.78     | +35%     |
| E7-Chronos        | Chronos  | Full              | AntiLagLoss | 0.77     | +30%     |
| E8-Timer-XL       | Timer-XL | Full              | AntiLagLoss | 0.78     | +35%     |
| E9-Ensemble       | E5+E6+E7+E8 | -             | Weighted    | **0.83** | **+48%** |

### 4.2 评估指标

```python
class EvaluationMetrics:
    """
    综合评估指标
    """

    @staticmethod
    def compute_all(y_true, y_pred):
        """
        1. 准确性指标
           - R²: 拟合优度
           - MSE, RMSE, MAE: 误差大小
           - MAPE: 相对误差

        2. 滞后性指标（核心）
           - Lag Correlation: 最大互相关时的时间偏移
           - DTW Distance: 动态时间规整距离
           - Phase Shift: 傅里叶分析相位差
           - Peak Alignment: 峰值时间差

        3. 趋势指标
           - Direction Accuracy: 方向预测准确率
           - Trend R²: 差分序列的R²

        4. 鲁棒性指标
           - Error Variance: 误差的标准差
           - Max Error: 最大误差
        """
        metrics = {}

        # 准确性
        metrics['R2'] = r2_score(y_true, y_pred)
        metrics['MSE'] = mean_squared_error(y_true, y_pred)
        metrics['RMSE'] = np.sqrt(metrics['MSE'])
        metrics['MAE'] = mean_absolute_error(y_true, y_pred)

        # 滞后性（核心）
        metrics['lag_correlation'] = compute_lag_correlation(y_true, y_pred)
        metrics['dtw_distance'] = compute_dtw_distance(y_true, y_pred)
        metrics['peak_alignment_error'] = compute_peak_alignment(y_true, y_pred)
        metrics['phase_shift'] = compute_phase_shift(y_true, y_pred)

        # 趋势
        true_diff = np.diff(y_true)
        pred_diff = np.diff(y_pred)
        metrics['direction_accuracy'] = np.mean(
            (true_diff * pred_diff) > 0
        )
        metrics['trend_r2'] = r2_score(true_diff, pred_diff)

        return metrics


def compute_lag_correlation(y_true, y_pred, max_lag=10):
    """
    计算最大互相关时的滞后步数
    返回：滞后步数（负数表示预测提前，正数表示滞后）
    """
    correlations = []
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            corr = np.corrcoef(y_true[:lag], y_pred[-lag:])[0, 1]
        elif lag > 0:
            corr = np.corrcoef(y_true[lag:], y_pred[:-lag])[0, 1]
        else:
            corr = np.corrcoef(y_true, y_pred)[0, 1]
        correlations.append(corr)

    best_lag = np.argmax(correlations) - max_lag
    return best_lag, np.max(correlations)


def compute_peak_alignment(y_true, y_pred):
    """
    计算峰值的平均时间偏差
    """
    from scipy.signal import find_peaks

    true_peaks, _ = find_peaks(y_true, distance=5)
    pred_peaks, _ = find_peaks(y_pred, distance=5)

    if len(true_peaks) == 0 or len(pred_peaks) == 0:
        return float('inf')

    # 计算最近峰值的时间差
    diffs = []
    for tp in true_peaks:
        nearest_pred = pred_peaks[np.argmin(np.abs(pred_peaks - tp))]
        diffs.append(abs(nearest_pred - tp))

    return np.mean(diffs)


def compute_phase_shift(y_true, y_pred):
    """
    基于傅里叶变换的相位差分析
    返回：主频率成分的时间偏移（步数），正数=预测滞后
    """
    n = len(y_true)
    fft_true = np.fft.rfft(y_true)
    fft_pred = np.fft.rfft(y_pred)

    # 取幅值最大的频率成分（跳过直流分量 freq=0）
    k = np.argmax(np.abs(fft_true[1:])) + 1

    phase_true = np.angle(fft_true[k])
    phase_pred = np.angle(fft_pred[k])

    # 相位差 → 时间偏移（步数）
    phase_diff = phase_pred - phase_true
    lag_steps = phase_diff * n / (2 * np.pi * k)

    return lag_steps


# 滞后程度判定标准（综合多个指标）：
#   lag_correlation > 0  → 预测滞后（预测需向前平移才对得上）
#   lag_correlation < 0  → 预测提前
#   phase_shift > 0      → 滞后；步数绝对值越大 → 滞后越严重
#   DTW 距离相对 MSE 越大 → 形态错位越明显
#   peak_alignment_error 越大 → 拐点响应越慢
```

### 4.3 可视化方案

```python
def plot_prediction_analysis(y_true, y_pred, timestamps, save_path):
    """
    生成完整的预测分析报告
    """
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)

    # 1. 时间序列对比图
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(timestamps, y_true, label='真实值', linewidth=2, alpha=0.7)
    ax1.plot(timestamps, y_pred, label='预测值', linewidth=2, alpha=0.7)
    ax1.fill_between(timestamps, y_true, y_pred, alpha=0.3, color='gray', label='误差区域')
    ax1.set_title('预测值 vs 真实值', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. 残差图
    ax2 = fig.add_subplot(gs[1, 0])
    residuals = y_true - y_pred
    ax2.scatter(range(len(residuals)), residuals, alpha=0.5)
    ax2.axhline(y=0, color='r', linestyle='--')
    ax2.set_title('残差分布')
    ax2.set_xlabel('样本索引')
    ax2.set_ylabel('残差')

    # 3. 残差直方图
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    ax3.axvline(x=0, color='r', linestyle='--')
    ax3.set_title('残差直方图')
    ax3.set_xlabel('残差')
    ax3.set_ylabel('频数')

    # 4. QQ图（正态性检验）
    ax4 = fig.add_subplot(gs[1, 2])
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=ax4)
    ax4.set_title('QQ图（正态性检验）')

    # 5. 互相关图（滞后分析）
    ax5 = fig.add_subplot(gs[2, 0])
    lags = range(-20, 21)
    correlations = [np.corrcoef(
        y_true[max(0, -lag):min(len(y_true), len(y_true)-lag)],
        y_pred[max(0, lag):min(len(y_pred), len(y_pred)+lag)]
    )[0, 1] for lag in lags]
    ax5.bar(lags, correlations, alpha=0.7)
    ax5.axvline(x=0, color='r', linestyle='--', label='零滞后')
    ax5.set_title('互相关函数（滞后检测）')
    ax5.set_xlabel('滞后步数')
    ax5.set_ylabel('相关系数')
    ax5.legend()

    # 6. 方向准确率图
    ax6 = fig.add_subplot(gs[2, 1])
    true_diff = np.diff(y_true)
    pred_diff = np.diff(y_pred)
    direction_correct = (true_diff * pred_diff) > 0
    window_size = 50
    rolling_accuracy = np.convolve(
        direction_correct.astype(float), 
        np.ones(window_size)/window_size, 
        mode='valid'
    )
    ax6.plot(rolling_accuracy)
    ax6.axhline(y=0.5, color='r', linestyle='--', label='随机水平')
    ax6.set_title(f'方向预测准确率（滑动窗口={window_size}）')
    ax6.set_xlabel('样本索引')
    ax6.set_ylabel('准确率')
    ax6.legend()

    # 7. 峰值对齐图
    ax7 = fig.add_subplot(gs[2, 2])
    from scipy.signal import find_peaks
    true_peaks, _ = find_peaks(y_true, distance=10)
    pred_peaks, _ = find_peaks(y_pred, distance=10)
    ax7.plot(y_true, alpha=0.5, label='真实值')
    ax7.plot(y_pred, alpha=0.5, label='预测值')
    ax7.scatter(true_peaks, y_true[true_peaks], color='red', s=100, 
                marker='o', label='真实峰值', zorder=5)
    ax7.scatter(pred_peaks, y_pred[pred_peaks], color='blue', s=100, 
                marker='x', label='预测峰值', zorder=5)
    ax7.set_title('峰值对齐分析')
    ax7.legend()

    # 8. 误差随时间变化
    ax8 = fig.add_subplot(gs[3, :])
    abs_error = np.abs(residuals)
    ax8.plot(timestamps, abs_error, alpha=0.7)
    ax8.axhline(y=np.mean(abs_error), color='r', linestyle='--', 
                label=f'平均误差={np.mean(abs_error):.4f}')
    ax8.fill_between(timestamps, 0, abs_error, alpha=0.3)
    ax8.set_title('绝对误差随时间变化')
    ax8.set_xlabel('时间')
    ax8.set_ylabel('绝对误差')
    ax8.legend()
    ax8.grid(True, alpha=0.3)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
```

---

## 五、实施路线图

### Phase 1: 基础设施搭建（Week 1-2）

```
□ 环境配置
  ├─ 安装预训练模型库（momentfm, timesfm, chronos）
  ├─ 配置GPU环境（CUDA 11.8+）
  └─ 搭建实验管理框架（MLflow/Weights&Biases）

□ 数据准备
  ├─ 数据清洗和质量检查
  ├─ 特征工程pipeline实现
  └─ 数据集划分（train/val/test）

□ 评估框架
  ├─ 实现完整评估指标
  ├─ 可视化工具开发
  └─ 自动化报告生成
```

### Phase 2: 模型开发（Week 3-6）

```
□ 传统模型基线（Week 3）
  ├─ GBDT baseline
  ├─ LSTM baseline
  └─ 性能分析

□ 预训练模型微调（Week 4-5）
  ├─ MOMENT微调
  ├─ TimesFM微调
  ├─ Chronos微调
  └─ 超参数优化

□ 抗滞后优化（Week 6）
  ├─ 实现AntiLagLoss
  ├─ 特征工程优化
  └─ 集成学习
```

### Phase 3: 评估与部署（Week 7-8）

```
□ 模型评估
  ├─ 离线测试
  ├─ 在线模拟
  └─ A/B测试设计

□ 部署准备
  ├─ 模型压缩（量化/蒸馏）
  ├─ 推理优化（ONNX/TensorRT）
  └─ 监控告警
```

---

## 六、风险与应对

| 风险       | 概率  | 影响  | 应对措施        |
| -------- | --- | --- | ----------- |
| 数据量不足    | 高   | 高   | 数据增强、迁移学习   |
| 预训练模型不适配 | 中   | 中   | 多模型对比、自定义架构 |
| 计算资源不足   | 中   | 低   | 使用小模型、云端训练  |
| 滞后问题仍存在  | 低   | 高   | 集成学习、引入外部特征 |

---

## 七、预期成果

### 7.1 性能目标

- **R² ≥ 0.80** （当前0.60 → 目标0.80+）
- **滞后减少40%+** （基于互相关分析）
- **方向准确率 ≥ 75%** （趋势预测）

### 7.2 交付物

1. 完整训练代码库
2. 训练好的模型权重
3. 评估报告（含可视化）
4. 部署方案文档
5. 用户手册

---

## 八、参考文献

```
[1] MOMENT: A Family of Open Time-series Foundation Models (2024)
[2] TimesFM: A Decoder-Only Foundation Model for Time-Series Forecasting (2024)
[3] Chronos: Learning the Language of Time Series (2024)
[4] Timer-XL: Long-Context Transformers for Unified Time Series Forecasting (2024)
[5] Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting (2023)
```
