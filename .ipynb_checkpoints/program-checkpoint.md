# autoresearch — MOMENT 时序微调

让 LLM 自主进行时序预测研究：在 fcao.csv（水泥窑游离氧化钙及工艺变量，小时级）上微调 MOMENT 基础模型，预测未来 24 小时的游离氧化钙。

## Setup

开始新一轮实验时：

1. **约定 run tag**：按日期命名（如 `aug15`），分支 `autoresearch/<tag>` 不得已存在。
2. **创建分支**：`git checkout -b autoresearch/<tag>`。
3. **阅读在范围内的文件**：
   - `prepare.py` — 固定常量、数据准备、评估 harness。**只读，不得修改。**
   - `train.py` — 你唯一修改的文件：模型配置、优化器、超参数、训练循环。
   - `evaluate.py` — 固定的最终评估脚本（测试集指标 + 图表）。**不得修改。**
4. **初始化 results.tsv**：只有表头行；基线在首次运行后记录。
5. **确认后开始实验**。

## Experimentation

每次实验运行 `uv run train.py > run.log 2>&1`。训练时长固定为 **5 分钟**（`prepare.py` 中的 `TIME_BUDGET_SECONDS`，纯训练墙钟时间，不含启动/模型加载）。不同实验之间可直接对比。

**可以做的：**
- 修改 `train.py` — 模型规模（MOMENT small/base）、冻结策略、head 结构、优化器、学习率、batch size、embedding 缓存、训练循环等，一切皆有可能。

**不能做的：**
- 修改 `prepare.py` 或 `evaluate.py`。
- 安装新依赖（只用 `pyproject.toml` 中已有的）。
- 修改评估 harness。`prepare.py` 中的 `evaluate_split` / `regression_metrics` 是 ground truth。

**目标：val_r2 越高越好**。评估设计：**3 折 walk-forward 交叉验证 + 平静区制加权**——测试集前的全部窗口（约 554 个）按时间分成 3 折，每折用之前所有窗口训练、在后续 92 窗口块上验证；部署场景是平静工况，因此每折按验证块目标波动率反向加权（`prepare.py` 中 `fold_weights_by_volatility`，平静折权重高）。val_r2 = 加权平均 R²（原始量纲），val_mse/val_rmse 为折均值。测试集（最后 10%）只有 `evaluate.py` 能用。预算固定 5 分钟，唯一约束是代码不崩溃且能在预算内完成。

**选择自由度控制**：验证窗口有限，超参/结构选择自由度越低越好（全局超参优先于逐 horizon 选择）。

**硬件现实**：本机 MPS 比 CPU 慢（MOMENT-1-small: CPU ~6s/step, MPS ~9s/step；large 完全不可用，~170s/step）。默认在 CPU 上训练。MOMENT-1-base 约 21s/step(CPU)，可尝试但步数很少。冻结 encoder 时，可考虑缓存 encoder 输出避免重复前向。

**简洁性准则**：同等效果下越简单越好。提升 ~0 但能删代码？保留。提升 0.001 R² 但加 20 行 hack？不值。

**第一次运行**：先原样运行基线，不做任何修改。

## Output format

`train.py` 结束时打印：

```
---
val_r2:           0.921000
val_mse:          0.012300
val_rmse:         0.110900
training_seconds: 300.1
total_seconds:    330.5
num_steps:        48
model_name:       AutonLab/MOMENT-1-small
```

提取指标：`grep "^val_r2:\|^val_mse:\|^val_rmse:" run.log`

## Logging results

实验完成后记录到 `results.tsv`（Tab 分隔，不用逗号）。6 列：

```
commit	val_r2	val_mse	val_rmse	status	description
```

1. git commit 短 hash（7 位）
2-4. 验证集指标（crash 填 0.000000）
5. `keep` / `discard` / `crash`
6. 本次实验尝试内容的简短描述

**不要提交 results.tsv**（保持 untracked）。

## 最终评估

对当前最优 checkpoint 运行 `uv run evaluate.py`，它在**测试集**上计算 R² / MSE / RMSE 写入 `results/metrics.json`，并生成图表到 `results/`：

- `test_one_step_forecast.png` — 一步预测：真实值 vs 预测值折线图 + 误差曲线
- `sample_forecasts.png` — 3 个 24 小时预测窗口示例
- `true_vs_pred_scatter.png` — 真实值 vs 预测值散点图

## The experiment loop

LOOP FOREVER:

1. 查看 git 状态（当前分支/commit）
2. 用一个实验想法修改 `train.py`
3. `git commit`
4. 运行实验：`uv run train.py > run.log 2>&1`
5. 读取结果：`grep "^val_r2:\|^val_mse:\|^val_rmse:" run.log`
6. grep 为空 = 崩溃。`tail -n 50 run.log` 看堆栈，尝试修复；几次修不好就放弃记 crash
7. 记录到 results.tsv（不提交）
8. val_r2 提升 → 保留该 commit，分支前进
9. val_r2 持平或变差 → `git reset --hard` 回到起点

**Timeout**：每次实验 ~5-7 分钟（含启动）。超过 10 分钟就 kill，按失败处理。

**NEVER STOP**：实验循环开始后不要暂停问人类是否继续。没想法了就重读代码找新角度、组合之前的 near-miss、尝试更激进的改动。循环一直运行到人类手动打断。
