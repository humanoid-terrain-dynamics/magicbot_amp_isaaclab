# Seed004 Omni Gravel

This optional Z1 omni-run seed starts from the seed003 command and AMP-prior setup, but trains on IsaacLab terrain-generator gravel instead of the flat plane.

Task name:

```text
walk_z1_omni_run_seed004_omni_gravel
```

Key differences from seed003:

```python
scene.num_envs = 4096
scene.terrain_type = "generator"
scene.terrain_generator = GRAVEL_TERRAINS_CFG
scene.max_init_terrain_level = 0
height_scanner.size = (1.6, 1.0)
height_scanner.resolution = 0.1
amp_reward_coef_target = 0.8
```

The actor command space and seed003 idle-prior dataset are unchanged. The seed adds stronger zero-command velocity penalties so `0,0,0` command environments are discouraged from drifting.

Training command:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed004_omni_gravel.register \
  --task=walk_z1_omni_run_seed004_omni_gravel \
  --seed=4 \
  --headless --logger=tensorboard --num_envs=4096
```

The seed defaults to a fast-update PPO setup:

```text
num_steps_per_env = 16
num_learning_epochs = 3
num_mini_batches = 4
```

Playback on the task's training terrain:

```bash
python legged_lab/scripts/play.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed004_omni_gravel.register \
  --task=walk_z1_omni_run_seed004_omni_gravel \
  --terrain train \
  --cmd_vx 1.0 --cmd_vy 0.0 --cmd_wz 0.0
```

Logs are written under:

```text
logs/walk_z1_omni_run_seed004_omni_gravel/
```
