# walk_z1_omni_run

`walk_z1_omni_run` is a Z1 23-DoF IsaacLab AMP task for flat-ground omni-run behavior: forward running, backward walking, left/right yaw turns, lateral commands, and idle standing.

## Task Entry

| Item | Value |
| --- | --- |
| Task name | `walk_z1_omni_run` |
| Env cfg | `DreameZ1OmniRunFlatEnvCfg` |
| Agent cfg | `DreameZ1OmniRunAgentCfg` |
| Base cfg | `DreameZ1TransferWalkFlatEnvCfg` |
| Experiment name | `walk_z1_omni_run` |

## Motion Prior

The AMP prior is copied from MJLab `output/amp_txt/omni_run_seed1`.

| Dataset | Local directory |
| --- | --- |
| AMP expert | `legged_lab/envs/dreame/datasets/motion_amp_expert/z1_omni_run_seed1/` |
| Display motion | `legged_lab/envs/dreame/datasets/motion_visualization/z1_omni_run_seed1/` |

Both directories contain the same 11 clip names. The expert txt files are 77-dimensional AMP frames; the display txt files are 58-dimensional visualization frames.

## Command Range

```python
lin_vel_x = (-1.0, 3.0)
lin_vel_y = (-0.5, 0.5)
ang_vel_z = (-1.5, 1.5)
```

`heading_command` is disabled. `lin_vel_x` curriculum is disabled because the task should train both negative and positive signed `vx` from the start.

## Strong Tracking Setup

The signed velocity and yaw requirements are enforced in two ways:

| Mechanism | Setting |
| --- | --- |
| Positive reward | `track_lin_vel_xy_exp`, weight `4.0`, std `0.35` |
| Positive reward | `track_ang_vel_z_exp`, weight `3.5`, std `0.30` |
| Signed `vx` penalty | `lin_vel_x_cmd_error_l2`, weight `-1.0` |
| Lateral drift / `vy` penalty | `lin_vel_y_cmd_error_l2`, weight `-2.0` |
| Yaw tracking penalty | `ang_vel_z_cmd_error_l2`, weight `-1.5` |
| Bad tracking termination | enabled after `3.0s` over threshold |

The `vx` and `vy` error terms compare command velocity against yaw-frame root velocity, so negative `vx` commands require actual backward velocity rather than just low forward speed. The yaw error term compares commanded yaw rate against world-frame root yaw rate.

## Drift Penalty

The explicit drift penalty is:

```python
lin_vel_y_cmd_error_l2 = -2.0 * (cmd_vy - actual_vy_yaw_frame) ** 2
```

This is high relative to the base Z1 task because omni-run should not solve forward/backward motion by sliding sideways. When `cmd_vy = 0`, it directly penalizes lateral drift; when `cmd_vy != 0`, it becomes strict lateral command tracking.

Additional anti-drift / stability penalties:

| Term | Weight | Purpose |
| --- | ---: | --- |
| `feet_slide` | `-0.5` | Penalize foot sliding in contact |
| `ang_vel_xy_l2` | `-0.6` | Penalize roll/pitch angular body motion |
| `body_orientation_l2` | `-2.5` | Keep torso upright |

## Reward Framework

| Group | Terms |
| --- | --- |
| Command tracking | `track_lin_vel_xy_exp`, `track_ang_vel_z_exp`, `lin_vel_x_cmd_error_l2`, `lin_vel_y_cmd_error_l2`, `ang_vel_z_cmd_error_l2` |
| Body stability | `lin_vel_z_l2`, `ang_vel_xy_l2`, `body_orientation_l2`, `undesired_contacts`, `termination_penalty` |
| Foot behavior | `feet_y_distance`, `feet_slide`, `feet_contact_yaw_twist`, `feet_force`, `gait_feet_contact_number` |
| Regularization | `dof_pos_limits`, `action_rate_l2`, `torque_limit_excess`, `joint_default_when_still` |
| AMP style | `amp_motion_files` from `z1_omni_run_seed1`, consumed by `AmpOnPolicyRunner` |

## Smoke Test

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=8
```

Fast reward-iteration run:

```bash
python legged_lab/scripts/train.py \
  --task=walk_z1_omni_run \
  --headless \
  --logger=tensorboard \
  --num_envs=1024 \
  --num-steps-per-env=16 \
  --num-learning-epochs=3 \
  --num-mini-batches=2
```

These rollout/update-size overrides are CLI-only and do not change the task cfg defaults.
