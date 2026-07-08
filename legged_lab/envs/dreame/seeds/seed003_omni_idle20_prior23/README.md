# Seed003 Omni Idle20 Prior23

This optional Z1 omni-run seed is self-contained: it raises the zero-command standing ratio and uses a boosted idle AMP prior. It does not modify or auto-register the baseline `walk_z1_omni_run` task.

Task name:

```text
walk_z1_omni_run_seed003_idle20_prior23
```

Key differences:

```python
rel_standing_envs = 0.20
idle AMP prior entries = 3 / 13 ~= 23%
```

Why duplicate idle txt files instead of only making `idle_stand_090.txt` longer:

- `AMPLoader` first samples a trajectory using each txt file's `MotionWeight`.
- The current omni-run txt files all use `MotionWeight = 0.5`.
- With the baseline 11 files, idle is sampled as `1 / 11 ~= 9.1%`.
- Seed003 adds two idle copies, so idle is sampled as `3 / 13 ~= 23.1%`.

Dataset directories:

```text
legged_lab/envs/dreame/datasets/motion_amp_expert/z1_omni_run_seed3_idleboost/
legged_lab/envs/dreame/datasets/motion_visualization/z1_omni_run_seed3_idleboost/
```

Training command:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed003_omni_idle20_prior23.register \
  --task=walk_z1_omni_run_seed003_idle20_prior23 \
  --seed=3 \
  --headless --logger=tensorboard --num_envs=8
```

Fast update command:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed003_omni_idle20_prior23.register \
  --task=walk_z1_omni_run_seed003_idle20_prior23 \
  --seed=3 \
  --headless --logger=tensorboard --num_envs=1024 \
  --num-steps-per-env=16 \
  --num-learning-epochs=3 \
  --num-mini-batches=2
```

Logs are written under:

```text
logs/walk_z1_omni_run_seed003_idle20_prior23/
```
