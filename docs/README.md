# Z1/Z2/XS IsaacLab AMP 训练指南

当前 clean scope 只覆盖：

- `walk_z1_omni_run`
- `z2_walk`
- `xs_run`

## 阅读路径

| 目标 | 文档 |
| --- | --- |
| 理解整体框架 | [architecture.md](architecture.md) |
| 跟踪一次训练从命令到 checkpoint | [walkthroughs/one-real-run.md](walkthroughs/one-real-run.md) |
| 确认迁移/保留文件 | [references/migration-checklist.md](references/migration-checklist.md) |
| 对齐 task、checkpoint、policy | [references/task-and-artifact-map.md](references/task-and-artifact-map.md) |
| Z1 sim2real 参考 | [sim2real/z1-realrobot-deploy-steps.md](sim2real/z1-realrobot-deploy-steps.md) |

## 当前范围

已覆盖：Z1 omni-run、Z2 walk、XS run 的 IsaacLab 训练、播放、导出和最小源码闭包。

未覆盖：旧 `run` / `walk_with_sensor` / `z1_12dof_walk` 任务、旧 `AMP/` 工作区临时日志和 scratch 产物。
