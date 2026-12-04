# Agent 入口

本仓库研究如何把人类视频示范转成灵巧手（Orca、Aero-Hand）的抓取参考，再用 PPO 学习。当前主线是 **S19**：用新方法 R1 按原协议复验全部历史实验，并比较收敛速度。

## 先读（按顺序）

1. [S19 交接：当前状态、剩余工作与下一步](docs/experiments/S19/交接_当前状态与下一步.md)：做到哪一步、下一步做什么、怎么续跑。
2. [S19 README](docs/experiments/S19/README.md)：各实验的覆盖范围与收敛比较。
3. [科研台账](docs/experiments/S19/科研台账.md)：第 12 节是用户要求，第 13 节是最新进展（新条目在上），第 14 节是下一步。文件很大，按节读。
4. [任务认领](docs/experiments/S19/任务认领.md)：开始跑任何实验前先登记。
5. [CONTRIBUTING](CONTRIBUTING.md)：协作与审查要求。

## 规则

- 已登记实验不改协议、不换后端（CPU/GPU）、不用正式留出初态调参。新实验先写协议再跑。
- 结论只用独立留出的正式面板；开发面板（常为 8 例）只作监控。负结果也要保留。
- 产物在 `artifacts/orca_benchmark_suite/`。Git 只含文档链接到的汇总文件；完整数据用 `scripts/restore_s19_snapshot.py` 从 GitHub Release 恢复。
- 不提交凭据、私人数据，也不提交 50 MB 以上的大文件；大文件走 Release 附件。
- `main` 受保护：开分支、提 PR，等代码所有者审查。
