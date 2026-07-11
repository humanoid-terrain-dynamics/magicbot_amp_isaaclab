# 术语表

| 术语 | 项目里的意思 | 延伸阅读 |
| --- | --- | --- |
| AMP | Adversarial Motion Prior。这里指 `rsl_rl` 用 expert motion 训练 discriminator，再把风格奖励混入 task reward 的训练方式。 | [AMP 训练闭包](modules/amp-training-closure.md) |
| task | CLI 里的 `--task` 名称，通过 `task_registry` 映射到 env cfg、agent cfg 和 `DreameEnv`。 | [任务与产物对照](references/task-and-artifact-map.md) |
| env cfg | IsaacLab 环境配置，决定机器人资产、场景、命令、reward、随机化和 sim 参数。 | [一次训练 walkthrough](walkthroughs/one-real-run.md) |
| agent cfg | RSL-RL runner 配置，决定 PPO/AMP 参数、日志目录、resume、保存间隔和 motion 文件。 | [迁移清单](references/migration-checklist.md) |
| checkpoint | `model_*.pt`，包含可继续训练的 actor/critic、optimizer、discriminator、AMP normalizer 和 iter。 | [任务与产物对照](references/task-and-artifact-map.md) |
| policy | `play.py` 从 checkpoint 导出的 TorchScript/ONNX 推理模型，只用于部署或播放。 | [任务与产物对照](references/task-and-artifact-map.md) |
| motion_amp_expert | 训练 discriminator 的 expert motion txt 数据目录。 | [迁移清单](references/migration-checklist.md) |
| motion_visualization | `DreameEnv.visualize_motion()` / AMP display 使用的 motion 数据。 | [迁移清单](references/migration-checklist.md) |
| Z1 transfer | 当前 Z1 23-DoF transfer 训练任务，task 名为 `walk_z1_transfer`。 | [任务与产物对照](references/task-and-artifact-map.md) |
| Z2 walk | 当前 Z2 31-DoF IsaacLab AMP 训练任务，task 名为 `z2_walk`。 | [任务与产物对照](references/task-and-artifact-map.md) |
| `Z2_URDF_JOINT_NAMES` | Z2 policy/AMP 使用的 31-DoF 关节顺序，必须和 asset、cfg、motion 数据一致。 | [AMP 训练闭包](modules/amp-training-closure.md) |
| `AmpOnPolicyRunner` | 本地 `rsl_rl` 的 AMP runner，负责加载 expert motion、训练 discriminator、保存 AMP checkpoint。 | [AMP 训练闭包](modules/amp-training-closure.md) |
| `runner_class_name = "AmpOnPolicyRunner"` | agent cfg 里选择 AMP runner 的开关；迁移时必须让它继续指向本地 AMP runner。 | [AMP 训练闭包](modules/amp-training-closure.md) |
| `policy.pt` | `play.py` 从 checkpoint 导出的 TorchScript 推理模型；它不是可继续训练的 checkpoint。 | [任务与产物对照](references/task-and-artifact-map.md) |

证据状态：除特别标注外，本页基于当前源码确认。
