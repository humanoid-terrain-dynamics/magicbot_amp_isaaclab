# 一次 Z1/Z2 IsaacLab 训练从命令到 checkpoint

这条路径解释一个真实训练怎样跑起来。Z1 transfer 和 Z2 的入口相同，差异主要在任务配置、机器人资产、专家动作数据和奖励参数。

## Step 1: 命令启动 IsaacLab App

训练从 `legged_lab/scripts/train.py` 开始。命令形态是：

```bash
python legged_lab/scripts/train.py --task=walk_z1_transfer --headless --logger=tensorboard --num_envs=4096 --device cuda:4
python legged_lab/scripts/train.py --task=z2_walk --headless --logger=tensorboard --num_envs=64
```

脚本先把 `--task`、`--num_envs`、RSL-RL 参数和 IsaacLab `AppLauncher` 参数合并，然后启动 Omniverse/IsaacLab app。`--device` 会同时写入 `env_cfg.device` 和 `agent_cfg.device`，这是非 `cuda:0` 训练和播放必须保留的修正点。源码定位：训练入口在 [train.py](../../legged_lab/scripts/train.py)，CLI 参数更新在 [cli_args.py](../../legged_lab/utils/cli_args.py)。

## Step 2: task 名称进入注册表

`train.py` 不直接知道 Z1/Z2。它调用 `task_registry.get_cfgs(args_cli.task)` 和 `get_task_class()`。注册发生在 [envs/__init__.py](../../legged_lab/envs/__init__.py)：当前干净骨架保留这四个 task：

| task | env class | env cfg | agent cfg |
| --- | --- | --- | --- |
| `walk_z1_transfer` | `DreameEnv` | `DreameZ1TransferWalkFlatEnvCfg` | `DreameZ1TransferWalkAgentCfg` |
| `walk_z1_transfer_vx6` | `DreameEnv` | `DreameZ1TransferVx6WalkFlatEnvCfg` | `DreameZ1TransferVx6WalkAgentCfg` |
| `walk_z1_omni_run` | `DreameEnv` | `DreameZ1OmniRunFlatEnvCfg` | `DreameZ1OmniRunAgentCfg` |
| `z2_walk` | `DreameEnv` | `DreameZ2WalkFlatEnvCfg` | `DreameZ2WalkAgentCfg` |

迁移时可以删除 `run`、`walk_with_sensor`、`run_with_sensor`、`z1_12dof_walk` 的注册和 import。`walk_z1_transfer_cfg.py` 仍继承 `walk_cfg.py`，所以短期最稳妥是保留 `walk_cfg.py` 作为 Z1 base cfg，但不注册 `walk` 任务。

## Step 3: cfg 绑定机器人、命令、reward 和 AMP 数据

Z1 transfer 的基础来自 [walk_cfg.py](../../legged_lab/envs/dreame/walk_cfg.py)，覆盖层在 [walk_z1_transfer_cfg.py](../../legged_lab/envs/dreame/walk_z1_transfer_cfg.py)，高速分支在 [walk_z1_transfer_vx6_cfg.py](../../legged_lab/envs/dreame/walk_z1_transfer_vx6_cfg.py)。它使用 Z1 23-DoF 资产 `DREAMELITE_CFG`，AMP expert 来自 `legged_lab/envs/dreame/datasets/motion_amp_expert/z1_transfer/`。`walk_z1_omni_run` 在 [walk_z1_omni_run_cfg.py](../../legged_lab/envs/dreame/walk_z1_omni_run_cfg.py) 中继承同一套 Z1 transfer 基础，但使用 `z1_omni_run_seed1` 的 11 条 MJLab omni-run seed1 expert/display txt，命令范围为 `lin_vel_x=(-1.0, 3.0)`, `lin_vel_y=(-0.5, 0.5)`, `ang_vel_z=(-1.5, 1.5)`。

Z2 是独立配置，[z2_walk_cfg.py](../../legged_lab/envs/dreame/z2_walk_cfg.py) 直接绑定 `Z2_CFG` 和 `Z2_URDF_JOINT_NAMES`，AMP expert 来自 `motion_amp_expert/z2/`。Z2 当前会用 `glob` 加载该目录下的 `*.txt`，所以 `.bak` 文件不参与训练，但不应把错误后缀改回 `.txt`。

## Step 4: `DreameEnv` 建仿真环境和 observation

`DreameEnv` 是 Z1/Z2 共享运行时。它创建 `InteractiveScene`、机器人 articulation、contact sensor、可选 height scanner、command generator、reward manager 和 AMP display loader。动作通过 `env.step(actions)` 映射到 `urdf_joint_ids`，observation 由 `compute_current_observations()` 和历史 buffer 拼接，AMP observation 由 `get_amp_obs_for_expert_trans()` 生成。

Z1/Z2 的关节顺序必须和 cfg 中的 `robot.urdf_joint_names` 一致。Z2 使用 [z2.py](../../legged_lab/assets/dreame_lite/z2.py) 的 `Z2_URDF_JOINT_NAMES`，Z1 默认使用 `DreameEnv.URDF_JOINT_NAMES` 和 [dreame.py](../../legged_lab/assets/dreame_lite/dreame.py) 的资产配置。奖励函数集中在 [rewards.py](../../legged_lab/mdp/rewards.py)。

## Step 5: AMP runner 加载 motion 并训练

agent cfg 的 `runner_class_name = "AmpOnPolicyRunner"`，所以 `train.py` 会从本地 `rsl_rl` 创建 AMP runner。这个本地库不是可随意替换的外部依赖；它包含 AMP loader、discriminator、normalizer、checkpoint 保存和 AMP reward curriculum。核心文件是 `rsl_rl/rsl_rl/runners/amp_on_policy_runner.py`、`rsl_rl/rsl_rl/utils/motion_loader.py`、`rsl_rl/rsl_rl/modules/discriminator.py`。

训练输出写入运行时目录模式 `logs/<experiment_name>/<timestamp>[_run_name]/`。其中 `params` 目录里的 `env.yaml` 和 `agent.yaml` 是复现实验的配置快照，`model_*.pt` 是可 resume 的完整 checkpoint。

## Step 6: 播放、导出和视频验证

`legged_lab/scripts/play.py` 读取同一 task cfg，关闭随机化和 curriculum，按 `--load_run`、`--checkpoint` 找 checkpoint，并在运行时 `exported` 目录下导出 `policy.pt` 与 `policy.onnx`。`--video` 会录制 viewport 视频到同目录下的 `videos` 子目录。播放命令示例：

```bash
python legged_lab/scripts/play.py --task=walk_z1_transfer --num_envs=1 --device cuda:4 --headless --video --duration_s 12 --cmd_vx 3.5 --load_run 2026-07-07_22-19-04 --checkpoint model_8300.pt
```

验证迁移是否成功，先跑小规模训练 smoke test，再用 `play.py` 固定速度播放。真正的成功信号是：能创建 env、加载 AMP motion、跑出 `model_*.pt`，并能从 checkpoint 导出 `policy.pt`。如果要判断哪些文件必须复制，继续查 [迁移清单](../references/migration-checklist.md)。

证据状态：除特别标注外，本页基于当前源码确认。
