# Seed005 Omni Gravel Penalty On Velocity Error

This optional Z1 omni-run seed is a focused follow-up to `seed004_omni_gravel`.
It keeps the gravel terrain generator, seed003 idle AMP prior, zero-command drift penalties, and fast PPO settings from seed004, then increases the command velocity-error penalties.

Task name:

```text
walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err
```

## Why This Seed Exists

The seed004 A100 run was learning well on gravel, but the weighted yaw-rate error contribution was still larger than the linear command-error terms around iteration 4591:

| term | seed004 snapshot |
| --- | ---: |
| `Episode_Reward/lin_vel_x_cmd_error_l2` | `-0.2543` |
| `Episode_Reward/lin_vel_y_cmd_error_l2` | `-0.1243` |
| `Episode_Reward/ang_vel_z_cmd_error_l2` | `-0.5922` |

Seed005 tests whether stronger explicit velocity-error penalties improve command tracking on medium gravel without changing the terrain or AMP prior.

## Reward Delta

Initial command-error weights are kept at seed004 values so early learning starts from the same reward scale:

```text
lin_vel_x_cmd_error_l2 = -1.0
lin_vel_y_cmd_error_l2 = -2.0
ang_vel_z_cmd_error_l2 = -1.5
```

The reward-weight curriculum targets are stronger:

| term | seed004 target | seed005 target | intent |
| --- | ---: | ---: | --- |
| `lin_vel_x_cmd_error_l2` | `-1.0` | `-1.5` | reduce forward/backward speed error |
| `lin_vel_y_cmd_error_l2` | `-2.0` | `-3.0` | reduce lateral tracking error and drift |
| `ang_vel_z_cmd_error_l2` | `-1.5` | `-2.5` | reduce yaw-rate tracking error |

Other reward terms, including seed004's stand-still penalties, are unchanged:

```text
stand_still_lin_vel_l2 = -4.0
stand_still_ang_vel_l2 = -2.0
```

Command-tracking termination thresholds are also unchanged from seed004. This isolates the experiment to stronger reward pressure rather than earlier termination:

```text
cmd_tracking_fail_time_s = 4.0
cmd_tracking_lin_err_threshold = 0.50
cmd_tracking_yaw_err_threshold = 0.35
```

## Training Command

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed005_omni_gravel_penalty_on_vel_err.register \
  --task=walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err \
  --seed=5 \
  --headless --logger=tensorboard --num_envs=4096
```

Logs are written under:

```text
logs/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/
```
