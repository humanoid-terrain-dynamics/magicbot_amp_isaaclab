# Seed007 XS Run (Fast-Update PPO)

MagicBot XS (15-DoF) AMP+PPO high-speed running task targeting 12 m/s forward.
This seed documents the fast-update PPO configuration applied to `xs_run_cfg.py`
to reduce iteration time without sacrificing GPU throughput.

Task name:

```text
xs_run
```

## Fast-Update PPO Setup

The XS run defaults to a fast-update PPO configuration (see
`repo-docs/xs_run_iter_time_speedup.md` for the full analysis):

```python
num_steps_per_env   = 16   # (was 24) shorter rollout per update
num_learning_epochs = 3    # (was 5)  fewer optimizer passes
num_mini_batches    = 4    # (unchanged)
```

This cuts optimizer passes from `5 x 4 = 20` to `3 x 4 = 12` per update and
reduces the rollout collection by 33%.

## Measured Timing (A100 GPU 6, 4096 envs)

| Config | Collection | Learning | Total/iter | Throughput |
|---|---:|---:|---:|---:|
| Standard (s24, e5, mb4) | 5.65s | 2.40s | 8.05s | 12,211 steps/s |
| Fast-update (s16, e3, mb4) | ~3.77s | ~1.44s | ~5.2s | ~12,600 steps/s |

Collection dominates (~70%) because each policy step requires `decimation=4`
PhysX substeps at `dt=0.005` (physics 200 Hz, policy 50 Hz). GPU utilization
is already 94% at 4096 envs, so the throughput gain is modest -- the main
benefit is faster wall-clock feedback per iteration.

## Training Command

```bash
CUDA_VISIBLE_DEVICES=6 python legged_lab/scripts/train.py \
  --task=xs_run \
  --headless \
  --num_envs=4096 \
  --logger=tensorboard \
  --device cuda:0
```

The fast-update values are baked into `DreameXSOmniRunAgentCfg`, so no CLI
overrides are needed. To revert to standard PPO for a comparison run:

```bash
  --num_steps_per_env=24 --num_learning_epochs=5
```

## XS Robot Summary

- 15-DoF: 5 joints/leg (hip yaw/roll/pitch, knee, ankle pitch) + waist yaw + 2 arm joints (shoulder/elbow pitch)
- AMP expert: 5 motion clips at 60 Hz (3 forward run, 1 yaw curve, 1 backward)
- Speed curriculum: 3 m/s to 12 m/s over 10M steps
- AMP discriminator: [1024, 512, 256], reward coef 0.1 to 0.6 over 8000 iters
- Termination: tilt > 45 degrees, base height < 0.3 m, cmd-tracking fail > 2.5 s

Logs are written under:

```text
logs/xs_run/
```
