# Z1 OmniRun Iteration-Time Speedup Notes

Date: 2026-07-08

This note records the measured smoke-test timing for
`Z1-AMP-Flat-OmniRun-IsaacLab` after the strong tracking reward update, and the
recommended knobs for shortening each PPO/AMP iteration without losing the
benefits of the AMP prior.

## Smoke Test Baseline

Machine:

```text
AutoDL RTX 5090, ssh alias autodl
GPU: NVIDIA GeForce RTX 5090, 32 GB
Repo path: /root/autodl-tmp/users/phh/home/magicbot_amp_mjlab_smoke_run
Conda env: /root/autodl-tmp/users/phh/home/envs/conda/z1_amp_mjlab
```

Command:

```bash
cd /root/autodl-tmp/users/phh/home/magicbot_amp_mjlab_smoke_run/training
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl python scripts/train.py \
  --task Z1-AMP-Flat-OmniRun-IsaacLab \
  --motion-folder src/assets/motions/z1/curated/amp/omni_run/seed1 \
  --device cuda:0 \
  --num-envs 8 \
  --max-iterations 2 \
  --experiment-name smoke \
  --run-name omnirun_strongtrack_2iter
```

Motion library:

```text
training/src/assets/motions/z1/curated/amp/omni_run/seed1
11 clips, 2137 frames
```

Measured timing:

| Iteration | Collection | Learning | Iteration time | Steps/s |
|---:|---:|---:|---:|---:|
| 0 | 3.337 s | 0.571 s | 3.91 s | 49 |
| 1 | 2.880 s | 0.399 s | 3.28 s | 58 |

Average smoke-test iteration time: about `3.60 s/iter`.

This is a tiny `num_envs=8` smoke test, so it is dominated by fixed Python,
MuJoCo-Warp, dispatch, and environment overhead. It is useful for validating
configuration and reward wiring, not for judging full training throughput.

## Active Strong-Tracking Rewards

The smoke confirmed these OmniRun reward weights:

| Reward term | Weight |
|---|---:|
| `track_anchor_linear_velocity` | `4.0` |
| `track_anchor_angular_velocity` | `3.5` |
| `lin_vel_x_cmd_error_l2` | `-1.0` |
| `lin_vel_y_cmd_error_l2` | `-2.0` |
| `ang_vel_z_cmd_error_l2` | `-1.5` |
| `foot_slip` | `-0.5` |
| `body_ang_vel_xy_l2` | `-0.6` |
| `torso_orientation_l2` | `-2.5` |
| `lin_vel_z_l2` | `-0.3` |

`heading_command` is disabled for OmniRun so that the sampled `ang_vel_z`
command is not replaced by heading-controller yaw correction.

## Current PPO/AMP Cost Drivers

The registered Z1 IsaacLab-style runner currently uses:

```text
num_steps_per_env = 24
num_learning_epochs = 5
num_mini_batches = 4
learning_rate = 1.0e-3
schedule = adaptive
style_weight = 0.2
discriminator.hidden_dims = [1024, 512, 256]
```

Per iteration, the runner collects:

```text
num_envs * num_steps_per_env transitions
```

and then runs:

```text
num_learning_epochs * num_mini_batches = 5 * 4 = 20 optimizer passes
```

So the two main wall-clock levers are:

- rollout length: `num_steps_per_env`
- optimization count: `num_learning_epochs * num_mini_batches`

## Shorter Iteration Recipes

### Debug / wiring checks

Use this only to check that the task starts, rewards appear, and AMP samples are
valid:

```text
num_envs = 8 to 64
num_steps_per_env = 12
num_learning_epochs = 2
num_mini_batches = 2
```

This reduces each iter sharply, but it is not a training-quality setting.
Rollouts are short and gradients are noisy.

### Fast iteration training probe

Use this when you want faster feedback on reward changes:

```text
num_envs = 512 to 1024
num_steps_per_env = 16
num_learning_epochs = 3
num_mini_batches = 2 or 4
```

Compared with the current config, this cuts optimizer passes from `20` to
`6-12` and reduces rollout length from `24` to `16`.

Expected tradeoff:

- faster wall-clock per iter
- noisier advantage estimates
- less PPO/AMP reuse per collected sample
- may need more total iterations than the full config

### Balanced production default

For actual policy training, prefer throughput over tiny iteration time:

```text
num_envs = 2048 to 4096
num_steps_per_env = 24
num_learning_epochs = 3
num_mini_batches = 4
```

This keeps the rollout horizon stable but reduces optimizer passes from `20` to
`12`. It is the first production-speed setting to try because it preserves most
of the existing training behavior while trimming learning time.

### Aggressive production speed

Use only if the balanced setting is stable:

```text
num_envs = 2048 to 4096
num_steps_per_env = 16
num_learning_epochs = 3
num_mini_batches = 4
discriminator.hidden_dims = [512, 256]
```

This reduces both collection and AMP discriminator cost. The discriminator
change is the riskiest part because it weakens style-model capacity.

## Practical Recommendations

1. For smoke tests, keep `--num-envs 8` and `--max-iterations 2`, but use
   `num_steps_per_env=12`, `epochs=2`, `mini_batches=2` if you add a temporary
   debug runner config.
2. For reward iteration, run `512-1024` envs with `steps=16`,
   `epochs=3`, and `mini_batches=2 or 4`.
3. For real training, do not optimize for shortest iter time. Use
   `2048-4096` envs and track env-steps/sec plus policy quality.
4. First safe production change: `num_learning_epochs: 5 -> 3`.
5. Second change if stable: `num_steps_per_env: 24 -> 16`.
6. Only shrink the discriminator after reward and tracking metrics look stable.

## Why Shorter Iters Can Be Misleading

Small `num_envs` makes each iter look short, but wastes GPU throughput. Large
`num_envs` can make one iter longer while processing far more samples per
second. For comparing runs, record:

```text
env_steps_per_iter = num_envs * num_steps_per_env
throughput = env_steps_per_iter / iteration_time
```

Use env-steps and evaluation metrics as the main progress measure, not raw
iteration count.

