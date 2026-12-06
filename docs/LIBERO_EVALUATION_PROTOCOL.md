# LIBERO 评测协议

本文记录本项目 A（SFT）、B（Mixed-Data SFT）和 C（RECAP）策略的统一评测配置、指标及记录规范。实验汇总结果见根目录 [README](../README.md)。

## 评测对象

- **A：SFT**：以 π₀.₅ 基础权重为起点，仅用专家示范微调；不使用 Advantage 文本条件。
- **B：Mixed-Data SFT**：从 A 的 Checkpoint 初始化，使用 Expert + Rollout 混合数据，不使用 Advantage 文本条件。
- **C：RECAP**：从与 B 相同的 A Checkpoint 初始化，使用与 B 相同的混合数据，利用 `positive` / `negative` Advantage 文本条件训练；推理指定 `positive`。
- 评测前分别指定对应 Checkpoint，并加载与训练数据标识一致的动作/状态归一化统计。Checkpoint 路径与训练步数应由实际产物确定，不以固定命名代替验证。

## 统一评测设置

| 项目 | 约定 |
| --- | --- |
| Benchmark | LIBERO |
| 套件 | `libero_spatial` / `libero_object` / `libero_goal` / `libero_10` |
| 每套件任务数 | 10 |
| 每任务 Episode 数 | 50 |
| 初始随机种子 | 7（初始状态按固定规则对齐） |
| 对比方法 | A / B / C，B/C 同一初始化、混合数据与训练预算 |
| 动作执行 | Action Horizon 15 / Replan Steps 5 / Flow Sampling Steps 10 / Euler |
| 推理条件 | A/B 无 Advantage，C Positive；均不启用 CFG |
| 成功定义 | 环境给出的任务成功标志 |
| 比较原则 | 对齐任务 ID、初始状态/随机种子、动作执行设置及终止条件 |

每种策略按此协议评测：4 套件 × 10 任务 × 50 Episode = **2,000 Episode**；三种策略合计 **6,000 Episode**。以上为 [eval_config.yaml](../results/evaluation/eval_config.yaml) 对应的评测规模；实际有效 Episode 数、种子与初始状态以各次评测运行记录为准。

## 指标定义

- **任务成功率**：该任务成功 Episode 数 / 该任务有效 Episode 总数。
- **套件成功率**：在每任务 Episode 数相同的情况下，取 10 个任务成功率的算术平均；若每任务次数不同，同时公开加权方式及各任务样本量。
- **四套件宏平均**：四个套件成功率的算术平均。
- **提升值**：分别计算 B − A、C − B、C − A，单位为百分点（pp）。

## 实验记录规范

每次实际评测应保留：`model`、`suite`、`task_id`、`episode_id`、`seed`、`success`、`checkpoint`、`checkpoint_step`、`git_commit`、`libero_commit`、`action_horizon`、`replan_steps`、`max_steps`。具体字段来自当次运行参数与日志，不应依据汇总成功率推算。

## 训练曲线

仓库提供 `scripts/plot_training_curves.py`，可读取真实 CSV 日志生成以下图片：

- `sft_loss.png`：SFT 训练损失。
- `recap_loss.png`：RECAP 策略训练损失。
- `value_loss.png`：Value Model 训练损失与验证损失（仅绘制有记录的验证点）。

训练曲线根据输入的 CSV 日志绘制，不对缺失日志进行补值。
