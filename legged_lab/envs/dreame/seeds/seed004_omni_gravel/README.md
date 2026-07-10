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

## Reward And Termination Delta From Seed003

Reference seed003 checkpoint config:

```text
checkpoints/walk_z1_omni_run_seed003_idle20_prior23_best_so_far_20260709_model16800/env.yaml
```

The command-tracking reward terms are intentionally unchanged from seed003:

| term | seed003 weight | seed004 weight | max_abs_error | note |
| --- | ---: | ---: | ---: | --- |
| `lin_vel_x_cmd_error_l2` | `-1.0` | `-1.0` | `3.0` | forward/backward velocity error |
| `lin_vel_y_cmd_error_l2` | `-2.0` | `-2.0` | `2.0` | lateral velocity error; strongest linear tracking weight |
| `ang_vel_z_cmd_error_l2` | `-1.5` | `-1.5` | `2.0` | yaw-rate tracking error |
| `track_lin_vel_xy_exp` | `4.0`, std `0.35` | `4.0`, std `0.35` | n/a | positive linear tracking reward |
| `track_ang_vel_z_exp` | `3.5`, std `0.30` | `3.5`, std `0.30` | n/a | positive yaw tracking reward |

Both seed003 and seed004 use the same reward-weight curriculum targets for those terms:

```text
lin_vel_x_cmd_error_l2 = -1.0
lin_vel_y_cmd_error_l2 = -2.0
ang_vel_z_cmd_error_l2 = -1.5
```

The main reward difference is that seed004 adds two zero-command drift penalties:

| term | seed003 | seed004 | applies when |
| --- | ---: | ---: | --- |
| `stand_still_lin_vel_l2` | absent | `-4.0` | `abs(cmd_vx) + abs(cmd_vy) + abs(cmd_wz) < 0.05` |
| `stand_still_ang_vel_l2` | absent | `-2.0` | `abs(cmd_vx) + abs(cmd_vy) + abs(cmd_wz) < 0.05` |

Those terms are only meant to suppress drifting in near-zero command environments. They do not replace the normal x/y/yaw command-tracking terms.

Seed004 also relaxes command-tracking termination because gravel terrain is harder than seed003's flat plane:

| setting | seed003 | seed004 |
| --- | ---: | ---: |
| `cmd_tracking_fail_time_s` | `3.0` | `4.0` |
| `cmd_tracking_lin_err_threshold` | `0.35` | `0.50` |
| `cmd_tracking_yaw_err_threshold` | `0.25` | `0.35` |

## A100 Training Snapshot

Current formal run:

```text
logs/walk_z1_omni_run_seed004_omni_gravel/2026-07-09_14-09-14_gravel_env4096_s16_e3_mb4
```

At about iteration `4591`, the reward-weight curriculum had reached its final command-tracking weights:

```text
Curriculum/reward_weight_progress: 1.0000
Curriculum/reward_weight/lin_vel_x_cmd_error_l2: -1.0000
Curriculum/reward_weight/lin_vel_y_cmd_error_l2: -2.0000
Curriculum/reward_weight/ang_vel_z_cmd_error_l2: -1.5000
```

Latest logged weighted episode contributions around that point:

| logged term | value |
| --- | ---: |
| `Episode_Reward/lin_vel_x_cmd_error_l2` | `-0.2543` |
| `Episode_Reward/lin_vel_y_cmd_error_l2` | `-0.1243` |
| `Episode_Reward/ang_vel_z_cmd_error_l2` | `-0.5922` |
| `Episode_Reward/stand_still_lin_vel_l2` | `-0.0975` |
| `Episode_Reward/stand_still_ang_vel_l2` | `-0.1413` |

Interpretation:

- The yaw-rate tracking term is currently the largest command-error penalty by contribution, even though its configured weight is not the largest.
- The lateral `vy` term has the strongest configured linear weight (`-2.0`), but its current weighted contribution is smaller than x and yaw in this snapshot.
- The added stand-still penalties are active but not dominating the reward; they are smaller than the yaw tracking penalty in this snapshot.
- Terrain curriculum is around level `5/9`, with mean episode length near `894`, so the run is learning on medium gravel difficulty rather than failing early.
