# Z1 IsaacLab AMP 训练指南

当前 upstream scope 只保留 Z1：

- `walk_z1_omni_run`

Z1 实验 seed 仍放在 `legged_lab/envs/dreame/seeds/`，通过
`--extra_task_register=<seed>.register` 显式导入，不进入默认 registry。

## 阅读路径

| 目标 | 文档 |
| --- | --- |
| 理解整体框架 | [architecture.md](architecture.md) |
| 跟踪一次训练从命令到 checkpoint | [walkthroughs/one-real-run.md](walkthroughs/one-real-run.md) |
| 对齐 task、checkpoint、policy | [references/task-and-artifact-map.md](references/task-and-artifact-map.md) |
| Z1 sim2sim | [references/sim2sim.md](references/sim2sim.md) |
| Z1 sim2real 参考 | [sim2real/z1-realrobot-deploy-steps.md](sim2real/z1-realrobot-deploy-steps.md) |

## 当前范围

已覆盖：Z1 omni-run 的 IsaacLab 训练、播放、导出、MuJoCo sim2sim 和最小源码闭包。
未覆盖：非 Z1 机器人、外部 SDK、旧 `AMP/` 工作区日志、scratch 渲染和临时 checkpoint。
