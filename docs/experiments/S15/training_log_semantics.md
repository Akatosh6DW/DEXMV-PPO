# 训练日志不能直接当成成功率表

## 先分清两种文件

metrics.csv、robustness_metrics.csv和各检查点episodes.json来自单独的确定性评估。
其中success30是真实逐例成功比例，pad_hold_sec来自评估轨迹统计。
这些才是比较抓取表现的主入口。

ppo_metrics.jsonl记录随机探索训练期间的滚动日志。Brax的EpisodeWrapper将每个控制步的metrics累加，
EpisodeMetricsLogger再对最近完成回合取平均（默认最多100回合）。只有名称以_per_step结尾时才额外除以回合长度。
因此很多字段名看着像“秒”或“成功”，实际上已经被重复累加，不能直接照字面解释。

例如episode/best_hold_sec可能超过40秒，这不是手连续保持了上千秒，而是每步记录的累计最大保持时间又被加了一遍。
episode/success30也不是成功率：环境每步输出的成功标志被累加了，而且该遗留字段是宽松判据，不是严格指腹成功。
episode/pad_success30同样是逐步标志的累加均值，不能当作完成回合的成功比例。

## 61,440步的实际例子

F01的base_guided_s16011在step61440的训练日志记录：

| 字段 | 值 | 正确读法 |
| --- | --- | --- |
| episode/length | 500.97 | 滚动完成回合的平均控制步数 |
| episode/pad_pair | 12.88 | 每回合有效指腹配对步数的平均值 |
| episode/pad_nonpad | 417.19 | 每回合错误侧接触标志累计值的平均值 |
| episode/policy_dist_mean_std | .096999 | 训练动作分布的平均潜在标准差，不是弧度 |
| episode/sum_reward | 34.1373 | 每回合实际总奖励的滚动均值 |

同一滚动缓冲内，12.88/500.97约为2.57%，是按控制步加权的配对比例，不是回合成功率。
417.19/500.97约为83.28%，同理是错误侧接触标志的步比例。
这些滚动值高度重叠，不能把相邻日志行当独立样本做显著性检验。
该步的确定性正常评估则是严格4/8，但八例宽松保持都约37.05秒：
训练采样数据、严格指腹合格率、是否仍夹住物体，是三个不同问题。

## 哪些字段并不代表最终奖励成分

S05的step最终重新计算奖励，覆盖父类reward。F01基本形式为：

`r = dt * (15 * strict_stable - 50 * done + 2 * pad_potential + 5 * height_retention)`

训练包装在物体离开15cm工作空间且尚未终止时，再施加一次同尺度失败惩罚。
这里没有显式接触力惩罚；父类仍留下的acquisition_reward、component_pair等日志字段，
不能据名称就说它们以同样权重进入了最终奖励。是否进入奖励要追到最后返回的reward张量。
奖励没有直接鼓励大力，也不等于会自动避免大力；当前增力现象需用轨迹与后续独立消融分析。

## 对应代码

- scripts/orca_s05_env.py：最终严格奖励与指腹判据。
- scripts/run_s14_workspace.py：仅训练的工作空间失败终止。
- scripts/run_s09_transition_ppo.py：保留终止回合的日志信息。
- aero_rl环境中的brax/envs/wrappers/training.py：episode_metrics逐步累加。
- 同环境brax/training/logger.py：滚动完成回合均值，_per_step特殊处理。

本说明解释当前实现，没有改动这些冻结的训练代码。
