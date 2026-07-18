# 从 checkpoints/ 直接恢复训练

本文记录 2026-07-19 的恢复训练 smoke test，以及当前 `train.py` 对本地/拉回 checkpoint artifact 的支持方式。

## 结论

`legged_lab/scripts/train.py` 现在支持两种恢复路径：

- 原有方式：从 `logs/<experiment>/<run>/model_*.pt` 通过 `--load_run` + `--checkpoint` 查找。
- artifact 方式：`--checkpoint` 直接传入一个已经存在的 `.pt` 文件路径，或 `--load_run` 传入一个已经存在的 checkpoint 目录。

这不是 seed003c 专用逻辑。路径解析发生在 `train.py` 的 runner 加载之前，只负责把 CLI 参数解析成一个真实 `.pt` 文件路径；真正能否恢复取决于当前注册 task 的 env/agent cfg 是否与 checkpoint 的网络形状、动作维度、观测维度、AMP discriminator 维度兼容。

## 验证过的命令

远端 A100 / IsaacLab 环境中，用 seed004c 的 4900 步 checkpoint 做 1 iteration smoke：

```bash
cd /data/pan-hh/magicbot_amp_isaaclab
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate /data/pan-hh/envs/isaaclab_232
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

/data/pan-hh/isaac/IsaacLab/isaaclab.sh -p legged_lab/scripts/train.py \
  --task=walk_z1_omni_run_seed004c_terrain_antishuffle_clearance \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed004c.register \
  --headless \
  --logger=tensorboard \
  --num_envs=8 \
  --device cuda:0 \
  --resume True \
  --checkpoint /data/pan-hh/magicbot_amp_isaaclab/logs/walk_z1_omni_run_seed004c_terrain_antishuffle_clearance/2026-07-18_16-21-41/model_4900.pt \
  --max_iterations=1 \
  --run_name codex_resume_smoke_4900_retry_20260719_035648
```

关键输出：

```text
[INFO]: Loading model checkpoint from: /data/pan-hh/magicbot_amp_isaaclab/logs/walk_z1_omni_run_seed004c_terrain_antishuffle_clearance/2026-07-18_16-21-41/model_4900.pt
Learning iteration 4900/4901
Computation: 26 steps/s (collection: 2.781s, learning 0.861s)
Total timesteps: 96
Iteration time: 3.64s
```

生成的 smoke run：

```text
logs/walk_z1_omni_run_seed004c_terrain_antishuffle_clearance/
  2026-07-19_03-57-07_codex_resume_smoke_4900_retry_20260719_035648/
```

## 本地 artifact 恢复命令

对拉回到 `checkpoints/` 的 seed004c checkpoint，可以直接这样恢复：

```bash
python legged_lab/scripts/train.py \
  --task=walk_z1_omni_run_seed004c_terrain_antishuffle_clearance \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed004c.register \
  --headless \
  --logger=tensorboard \
  --num_envs=4096 \
  --device cuda:0 \
  --resume True \
  --checkpoint checkpoints/walk_z1_omni_run_seed004c_terrain_antishuffle_clearance/best_so_far_model_4900.pt \
  --max_iterations=15000
```

也可以把 checkpoint 目录放进 `--load_run`，再用文件名或 glob：

```bash
python legged_lab/scripts/train.py \
  --task=walk_z1_omni_run_seed004c_terrain_antishuffle_clearance \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed004c.register \
  --headless \
  --logger=tensorboard \
  --num_envs=4096 \
  --device cuda:0 \
  --resume True \
  --load_run checkpoints/walk_z1_omni_run_seed004c_terrain_antishuffle_clearance \
  --checkpoint "best_so_far_model_4900.pt" \
  --max_iterations=15000
```

## 是否支持所有 seed

支持范围是“所有已注册且 cfg 兼容的 task/seed”，不是“所有历史 seed”。

- baseline task 默认已注册：`walk_z1_omni_run`、`z2_walk`、`xs_run`。
- seed task 必须显式传 `--extra_task_register=<seed>.register`，否则 task registry 中没有这个 task。
- 只要 checkpoint 是完整训练状态（`model_state_dict`、`optimizer_state_dict`、`discriminator_state_dict`、`amp_normalizer`、`iter`），并且当前 cfg 生成的 actor/critic/discriminator 形状与 checkpoint 一致，就可以恢复。
- 如果 seed 改了机器人 DoF、观测历史、height scan 尺寸、AMP obs 维度、policy hidden dims、discriminator hidden dims、动作维度等，checkpoint 会在 `runner.load()` 的 `load_state_dict` 阶段失败。这是正确行为，不应该强行当作 fresh run。
- seed004c 继承 seed003c 的奖励和 AMP prior 配置，所以它需要 seed003c cfg 文件存在；这是 Python cfg 继承关系，不是 resume-path 支持只适用于 seed003c。

