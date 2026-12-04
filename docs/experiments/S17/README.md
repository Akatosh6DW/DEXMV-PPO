# S17｜Orca 硬球与软球抓取

本文记录球径筛选、材料校准与短预算开发对照。F01 的完整训练、保留评测和回放已完成，见[正式结果](正式结果.md)与[冻结实验协议](正式协议.md)。软球 R01 修复及新初态评测见[开发日志](开发日志.md)。

## 视频与尺寸选择

实际示范来自 KIT Kinematic Grasping Dataset 的试验 #3334。公开预览是 180 × 144、25 FPS、5.72 秒。原始手套数据的下载页需要登录。实验用视频可见的四指抓法和阶段时间做引导，Orca 的 17 维关节轨迹通过指腹几何、关节限位和碰撞拟合求解。BC 的轨迹由该参考在仿真中变化相对初始位置并筛选成功回放得到。

- [数据集和原始说明](https://motion-database.humanoids.kit.edu/details/datasets/3534/)
- [四指抓球试验 #3334](https://motion-database.humanoids.kit.edu/details/motions/3334/?listpage=24)
- [人手示范用球 #1882，官方图标注直径 65 mm](https://motion-database.humanoids.kit.edu/details/objects/1882/)
- [实际预览和本地标注时间](../../../artifacts/orca_benchmark_suite/S17/source/)
- [数据来源、哈希、拟合与选中参数](../../../artifacts/orca_benchmark_suite/S17/inputs/source_and_selection.json)

Orca 的开发筛选覆盖直径 38、44、50、56、65 mm，合计 2160 次无扰动刚球回放。最终采用直径 50 mm、质量 35 g。该配置开放位姿的拇指与食指远端代理中心间距约 82.1 mm，抓住后能形成拇指、食指、中指和无名指的指腹接触。其正常和 1 N 复筛均通过 6/6，复筛接触力峰值约 1.96 N。

S17 球场景沿用 S07 刚圆柱和 S09/S10 方块的 Orca 右手，17 个关节、17 个执行器和 73 个手部几何定义逐项一致。小指的三个执行器和碰撞几何都保留。KIT 视频给出接近、合拢和抬升阶段，以及拇指、食指、中指和无名指的接触布局。用 Orca 的正运动学、关节限位和碰撞距离将布局拟合为 50 mm 球上的参考姿态。[模型比对](../../../artifacts/orca_benchmark_suite/S17/development/soft_repair/hand_model.json) · [同一回放的双视角小指标注](../../../artifacts/orca_benchmark_suite/S17/development/soft_repair/bc_push_heldout/orca_pinky_two_views.png)

## 任务与评分

| 条件 | 协议 |
| --- | --- |
| 起点 | 托台支撑球，Orca 从球上方以打开的手开始接近。手与球的初始横向偏差每轴均匀采样 ±2 mm。 |
| 动作 | 接近 0–2 s，合拢 2–3.7 s，托台在 4.15–4.55 s 撤下，位置器在 4.6–5.6 s 抬高手 50 mm。手指控制频率为 20 Hz。 |
| 外力 | 6.15–6.25 s 向球施加指定幅值、每回合独立均匀抽取方向的水平力。软球的总力按节点质量分配。 |
| 主指标 | 9.05 s 末尾连续至少 3 s，球心至少抬高 35 mm，拇指与至少一根非拇指的指腹均有有效承载。逐物理步检查托台接触、非指腹接触、最大压入深度 3 mm、单接触峰值力 30 N。软球还检查最大主应变 30% 和最小单元体积比。 |
| 全程指标 | 主指标通过，且整个回合的峰值力、压入深度和软球应变都满足相同阈值。可区分稳定抓持与接近阶段的挤压。 |
| 策略 | 纯 PPO、BC 后 PPO 输出完整关节目标；残差组在每帧参考上加每关节 ±0.08 rad 修正。抗扰阶段从各自基础训练末尾检查点续训，使用同一网络。 |

手的空间移动由公共位置器执行，策略输出 17 维手关节目标。评测使用仿真状态和触觉载荷。重力、物体接触和指定脉冲均在原生 MuJoCo 中求解。表中阈值是本实验的仿真评分口径。

## 硬球

基础训练与抗扰续训各 20,480 环境步，3 个训练种子。每个策略在相同的 24 个独立初始场景上测试。表中分子为每种方法的三个种子通过数之和。

| 方法 | 基础末尾，0 N | 基础末尾，3.75 N | 抗扰续训末尾，0 N | 抗扰续训末尾，3.75 N |
| --- | ---: | ---: | ---: | ---: |
| 固定参考 | 24/24 | 14/24 | — | — |
| 纯 PPO | 0/72 | 0/72 | 0/72 | 0/72 |
| BC → PPO | 58/72 | 32/72 | 48/72 | 48/72 |
| 参考 + 残差 PPO | 72/72 | 41/72 | 72/72 | 37/72 |

BC 的三个种子在监督训练结束时验证成功率均为 0，追加基础 PPO 后，两个种子在 5120 步、另一个在 15360 步首次达到 6/6。抗扰续训后的两组高分策略在接近时将球压向托台，峰值力最高约 144 N。加上全程质量门槛后，BC 抗扰续训 0/72，残差 37/72。残差的无扰动通过率从零修正参考起点已经饱和，强推续训练末尾平均少通过 4 次。

两级课程从较近、较小开度的起点训练 10,240 步，再切换完整任务训练 10,240 步。匹配对照保持完整任务并在同一步数重启优化器。三种子课程和对照在完整任务验证均为 0，课程的独立测试为 0/72。

- [固定参考无扰动硬球回放](../../../artifacts/orca_benchmark_suite/S17/rigid/reference_rigid.mp4)
- [硬球训练、模型、轨迹和逐回合结果](../../../artifacts/orca_benchmark_suite/S17/rigid/)

## 软球

硬球训练及独立测试结束后，替换为直径 50 mm、质量 35 g 的连续体弹性球。43 个节点构成 80 个共形四面体，使用 Saint Venant–Kirchhoff 弹性，杨氏模量 10 kPa、泊松比 0.3，弹性阻尼系数 0.00025。训练步长为 1 ms，逐物理步评分。球体由柔性单元承载，球心和主应变从仿真的节点位置求得。

### 直接沿用硬球参考

| 材料，同为 1 ms | 无侧推 | 0.8 N 侧推 | 0.8 N 侧推且全程满足质量门槛 |
| --- | ---: | ---: | ---: |
| 硬球 | 24/24 | 24/24 | 24/24 |
| 软球 | 21/24 | 11/24 | 10/24 |

硬球和软球使用相同的参考、初始起点、脉冲方向与质量。本体接触由刚性解析球面或柔性网格面计算。软球零侧推 3 次失败均发生在合拢或撤台阶段，局部四面体翻转，至少有一个单元失效。减半物理步长的小样本复跑在 0、0.5、1 N 各得到相同的通过个数，单回合的接触峰值和应变仍随步长变化。

### 预载校准

在新的 12 个测试起点上，保持球尺寸、材料和手的空间轨迹固定，仅比较合拢预载。下表用全程峰值力、压入和应变门槛计分。

| 相对预载 | 无侧推 | 0.8 N 侧推 | 无侧推时撤台后峰值应变中位数 |
| --- | ---: | ---: | ---: |
| 0.25 | 12/12 | 6/12 | 11.0% |
| 0.50 | 10/12 | 3/12 | 15.0% |
| 0.75 | 10/12 | 7/12 | 18.9% |

较小预载在这批样本获得较低的形变与更稳定的无扰抓持。较大预载时，0.8 N 条件多通过一个回合，撤台后峰值形变也上升。

- [读取同尺寸软球回放](../../../artifacts/orca_benchmark_suite/S17/soft/reference_soft.mp4)
- [软球材料、步长与脉冲开发结果](../../../artifacts/orca_benchmark_suite/S17/development/soft_dynamics_confirm/episodes.json)
- [新起点预载确认](../../../artifacts/orca_benchmark_suite/S17/development/soft_preload_confirmation/episodes.json)

### 三条训练路线

各路线先做 10,240 步基础 PPO，再做 10,240 步 0.8 N 抗扰续训。每个阶段 2 个训练种子，独立评测分别使用相同的 12 个初始场景。以下是两训练种子的通过数之和。

| 方法 | 基础末尾，0 N | 基础末尾，0.8 N | 抗扰续训末尾，0 N | 抗扰续训末尾，0.8 N |
| --- | ---: | ---: | ---: | ---: |
| 纯 PPO | 0/24 | 0/24 | 0/24 | 0/24 |
| BC → PPO | 0/24 | 0/24 | 0/24 | 0/24 |
| 参考 + 残差 PPO | 23/24 | 15/24 | 23/24 | 14/24 |

残差组的 0.8 N 全程质量通过数在续训前后均为 13/24。另做只在抬升后开放残差的开发变体，4 回合验证始终为 3/4。运行数据分别保留末尾通过、全程质量、单元翻转、峰值应变、触碰力和逐回合轨迹。

- [两种球的逐种子训练曲线](../../../artifacts/orca_benchmark_suite/S17/learning_curves.png)
- [逐次评测与 first、last、max、best_step](../../../artifacts/orca_benchmark_suite/S17/results.json)
- [软球训练、模型、轨迹和逐回合结果](../../../artifacts/orca_benchmark_suite/S17/soft/)
- [试验改动和失败样本](开发日志.md)

## 复现

使用项目的 `aero_rl` Python 环境。以下命令从仓库根目录运行。输出路径使用新目录。训练的 `--steps` 以环境控制步计数，`--seed` 控制该次训练，`--start` 和 `--count` 决定评测起点。

```bash
export JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python scripts/train_s17_ball.py --method reference --start 4300 --count 24 \
  --output artifacts/orca_benchmark_suite/S17/replay_rigid
python scripts/train_s17_ball.py --method reference --start 4300 --count 24 \
  --young 10000 --timestep .001 --damping .00025 --issue-push .8 \
  --output artifacts/orca_benchmark_suite/S17/replay_soft
python scripts/summarize_s17_ball.py
```

完整训练采用等预算和相互独立的示范、训练、验证、独立评测起点。硬球示范 24 条、软球示范 16 条，各自基于同一条已标注的视频。复现目录保留实验执行命令和开发筛选实现。仿真验证覆盖这一手型、阶段轨迹和所给扰动力分布。

- [原生球体模型和计分代码](../../../scripts/s17_ball.py)
- [PPO 训练与单独回放入口](../../../scripts/train_s17_ball.py)
- [球径筛选](../../../scripts/probe_s17_ball.py)
- [软材料与时间步筛选](../../../scripts/probe_s17_soft_ball.py)
- [运行命令及开发脚本](../../../artifacts/orca_benchmark_suite/S17/reproduction/)

## 与相关工作的关系

- DemoFunGrasp 已用示范编辑和强化学习做通用灵巧功能抓取，并报告接触位置和抓法多样性。S17 的问题聚焦于同等在线预算下，参考起点、后续 PPO 更新和课程训练分别贡献了多少成功率。 [CVPR 2026 原文](https://openaccess.thecvf.com/content/CVPR2026/papers/Mao_DemoFunGrasp_Universal_Dexterous_Functional_Grasping_via_Demonstration-Editing_Reinforcement_Learning_CVPR_2026_paper.pdf)
- Yang 等人的预印本已结合人手动捕、接触重定向和残差学习。S17 的证据需要来自与纯 PPO、BC 后 PPO 的配对曲线，以及冻结父策略前后的扰动恢复差异。 [arXiv 预印本 v2](https://arxiv.org/abs/2609.24093)
- PP-Tac 在真实灵巧手上用触觉检测滑移并调节接触力，任务是抓纸类物体。S17 在原生物理里直接记录球体弹性应变和接触代价，能区分稳住球和在接近阶段强行挤压两种结果。 [RSS 2025 论文](https://www.roboticsproceedings.org/rss21/p056.html)
