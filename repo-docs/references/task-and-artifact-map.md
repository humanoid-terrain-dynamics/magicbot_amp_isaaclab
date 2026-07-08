# 任务与产物对照

这是查表材料。还没理解训练链路时，先读 [一次训练 walkthrough](../walkthroughs/one-real-run.md)。

## 当前关心的 task

| task | 机器人 | cfg | 训练目录 | AMP expert |
| --- | --- | --- | --- | --- |
| `walk_z1_transfer` | Z1 23-DoF | `walk_z1_transfer_cfg.py` + `walk_cfg.py` | `logs/walk_z1_transfer/<run>/` | `datasets/motion_amp_expert/z1_transfer/*.txt` |
| `walk_z1_transfer_vx6` | Z1 23-DoF | `walk_z1_transfer_vx6_cfg.py` + `walk_z1_transfer_cfg.py` | `logs/walk_z1_transfer_vx6/<run>/` | 继承 `z1_transfer` |
| `walk_z1_omni_run` | Z1 23-DoF | `walk_z1_omni_run_cfg.py` + `walk_z1_transfer_cfg.py` | `logs/walk_z1_omni_run/<run>/` | `datasets/motion_amp_expert/z1_omni_run_seed1/*.txt` |
| `z2_walk` | Z2 31-DoF | `z2_walk_cfg.py` | `logs/z2_walk/<run>/` | `datasets/motion_amp_expert/z2/*.txt` |

## 本地 Z1 产物含义

| 本地路径 | 含义 |
| --- | --- |
| `AAAtmp/Z1/checkpoints_from_a100/model_1300_best_so_far_20260708.pt` | Z1 `walk_z1_transfer` 第 1300 iter 完整 checkpoint |
| `AAAtmp/Z1/checkpoints_from_a100/model_1400_best_so_far_20260708.pt` | 第 1400 iter，曾作为 `walk_z1_transfer_vx6` bootstrap |
| `AAAtmp/Z1/checkpoints_from_a100/model_2000_latest_20260708.pt` | 第 2000 iter 完整 checkpoint |
| `AAAtmp/Z1/checkpoints_from_a100/model_2500_latest_20260708.pt` | 第 2500 iter 完整 checkpoint，本地有对应播放视频 |
| `AAAtmp/Z1/checkpoints_from_a100/model_8300_best_so_far_20260708_manual.pt` | 第 8300 iter 手动挑选 checkpoint |
| `AAAtmp/Z1/policies_from_a100/model_8300_policy.pt` | 从 `model_8300` 导出的 TorchScript policy，只用于推理/部署 |
| `AAAtmp/Z1/videos_from_a100/*.mp4` | 对应 checkpoint 的 `play.py --video` 输出 |

## checkpoint 与 policy 区别

| 类型 | 内容 | 用途 |
| --- | --- | --- |
| `model_*.pt` checkpoint | actor/critic、optimizer、discriminator、AMP normalizer、iter | 继续训练、resume、导出 policy |
| 运行时 `exported` 目录下的 `policy.pt` | TorchScript actor + normalizer | 推理部署、播放 |
| 运行时 `exported` 目录下的 `policy.onnx` | ONNX 版本 policy | 外部部署或检查 |

## 当前剩余 A100 训练状态快照

最近一次检查显示仍运行两个训练进程：`z2_walk` 和 `walk_z1_transfer`。这是运行状态，不是迁移闭包的一部分。

| 进程 | task | 观察 |
| --- | --- | --- |
| `1751091` | `z2_walk` | reward 约 82-86，`track_lin_vel_xy_exp` 约 1.65，未见明显崩溃 |
| `2938304` | `walk_z1_transfer` | reward 约 133-150，curriculum 到 3.5 m/s，但高速跟踪仍一般 |

证据状态：产物含义来自本地 checkpoint 元信息与文件命名检查；运行状态是 2026-07-08 的一次远端快照。
