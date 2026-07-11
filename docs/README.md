# Z1/Z2/XS IsaacLab AMP 训练迁移指南

这份指南只解释当前仓库里真正用于 IsaacLab 训练的 Z1/Z2/XS AMP 链路。当前可迁移目标不是整个 `AMP/` 工作区，而是一个干净骨架：`legged_lab` 里的 IsaacLab 环境、Z1/Z2/XS 资产、AMP 数据、训练/播放入口，以及本地改过的 `rsl_rl` AMP runner。

先读 [一次训练从命令到 checkpoint 的完整路径](walkthroughs/one-real-run.md)。它跟踪 `python legged_lab/scripts/train.py --task=walk_z1_transfer ...` 如何进入任务注册表、构造 `DreameEnv`、加载 AMP motion、启动 `AmpOnPolicyRunner`，最后写入 `logs/<experiment>/<run>/model_*.pt`。迁移时需要精确查文件，直接看 [迁移清单](references/migration-checklist.md) 和 [任务与产物对照](references/task-and-artifact-map.md)。

## 阅读路径

| 目标 | 读哪里 |
| --- | --- |
| 像 MJLab 架构图一样理解 IsaacLab 框架 | [IsaacLab 架构总览](architecture.md) |
| 理解训练主链路 | [一次训练 walkthrough](walkthroughs/one-real-run.md) |
| 知道新文件夹必须复制什么 | [迁移清单](references/migration-checklist.md) |
| 对齐 Z1/Z2/XS task、checkpoint、policy、视频 | [任务与产物对照](references/task-and-artifact-map.md) |
| 看训练好的策略怎么上真机（sim2real 部署参考） | [Z1 真机上机步骤](sim2real/z1-realrobot-deploy-steps.md) |
| 后续维护这份指南 | [文档变更记录](change-log.md) |

## 当前范围

已覆盖：`walk_z1_transfer`、`walk_z1_transfer_vx6`、`walk_z1_omni_run`、`z2_walk`、`xs_run` 的 IsaacLab 训练、播放、导出和最小源码闭包。

未覆盖：MuJoCo sim2sim 细节、历史 `run`/`walk_with_sensor`/`z1_12dof_walk` 任务、`AAAtmp` 临时实验、远端 A100 作业管理。它们可以作为参考材料保留在旧仓库，不建议作为干净迁移骨架的一部分。

参考材料（非仓库内代码）：`sim2real/` 下收录了真机部署（3588/Jetson NX 板上 `rbctrl` + `rl_ctrl_litehumanoid` + RKNN 模型）的操作步骤，仅作为本仓库训练产出（`exported/policy.onnx`）下游环节的参考，相关命令和路径都在真机端，不在本仓库。

证据状态：除特别标注外，本页基于当前源码和本地文件检查确认。
