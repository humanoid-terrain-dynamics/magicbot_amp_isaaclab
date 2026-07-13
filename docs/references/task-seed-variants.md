# Task and Seed Variant Matrix

This repo has two kinds of training tasks:

- **Baseline tasks**: registered by default in `legged_lab/envs/__init__.py`.
- **Seed variants**: experiment-specific task variants stored under `legged_lab/envs/dreame/seeds/`. They are not registered by default.

## Current Task List

| task name | category | default registered | source config | experiment/log dir | purpose |
| --- | --- | --- | --- | --- | --- |
| `walk_z1_transfer` | baseline | yes | `legged_lab/envs/dreame/walk_z1_transfer_cfg.py` | `logs/walk_z1_transfer/` | Z1 transfer walk/run task, forward curriculum target `vx_final=3.5`. |
| `walk_z1_transfer_vx6` | baseline | yes | `legged_lab/envs/dreame/walk_z1_transfer_vx6_cfg.py` | `logs/walk_z1_transfer_vx6/` | Z1 transfer high-speed variant, forward curriculum target `vx_final=6.0`. |
| `z2_walk` | baseline | yes | `legged_lab/envs/dreame/z2_walk_cfg.py` | `logs/z2_walk/` | Z2 31-DoF walk task. |
| `walk_z1_omni_run` | baseline | yes | `legged_lab/envs/dreame/walk_z1_omni_run_cfg.py` | `logs/walk_z1_omni_run/` | Z1 omni-run task with bidirectional `vx`, lateral `vy`, and yaw-rate commands. |
| `xs_run` | baseline | yes | `legged_lab/envs/dreame/xs_run_cfg.py` | `logs/xs_run/` | XS 15-DoF high-speed run task with non-contact terrain collisions filtered pre-sim. |
| `walk_z1_omni_run_seed003_idle20_prior23` | seed variant | no | `legged_lab/envs/dreame/seeds/seed003_omni_idle20_prior23/z1_omni_idle20_prior23_cfg.py` | `logs/walk_z1_omni_run_seed003_idle20_prior23/` | Z1 omni-run experiment with `rel_standing_envs=0.20` and duplicated idle txt entries so idle AMP prior is `3/13 ~= 23%`. |
| `walk_z1_omni_run_seed004_omni_gravel` | seed variant | no | `legged_lab/envs/dreame/seeds/seed004_omni_gravel/z1_omni_gravel_cfg.py` | `logs/walk_z1_omni_run_seed004_omni_gravel/` | Z1 omni-run terrain-generator seed that inherits seed003 idle prior, trains on `GRAVEL_TERRAINS_CFG`, defaults to 4096 envs and fast-update PPO settings, raises AMP reward weight, and adds zero-command drift penalties. |
| `walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err` | seed variant | no | `legged_lab/envs/dreame/seeds/seed005_omni_gravel_penalty_on_vel_err/z1_omni_gravel_penalty_on_vel_err_cfg.py` | `logs/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/` | Seed004 follow-up that keeps gravel/idle prior/PPO settings but ramps command-error curriculum targets to `x=-1.5`, `y=-3.0`, `yaw=-2.5`. |
| `walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior` | seed variant | no | `legged_lab/envs/dreame/seeds/seed008_z1_omni_gravel_lateral_prior/z1_omni_gravel_lateral_prior_cfg.py` | `logs/walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior/` | Seed005 follow-up that adds two LAFAN1-derived lateral prior clips, widens `lin_vel_y` to `(-0.8, 0.8)`, strengthens the y-error target to `-3.5`, and penalizes yaw drift during near-zero-yaw lateral commands. |
| `xs_run_seed012_stand20` | seed variant | no | `legged_lab/envs/dreame/seeds/seed012_xs_stand20/xs_stand20_cfg.py` | `logs/xs_run_seed012_stand20/` | XS standing-ratio ablation: base running recipe plus 20% standing envs, a weighted idle-standing AMP clip, `com_over_feet`, velocity curriculum capped at 8 m/s, and TienKung AMP/PPO blend. |
| `xs_run_seed013_stand10` | seed variant | no | `legged_lab/envs/dreame/seeds/seed013_xs_stand10/xs_stand10_cfg.py` | `logs/xs_run_seed013_stand10/` | XS standing-ratio ablation identical to seed012 except the standing env / AMP prior fraction is 10%. |

## Removed Seed Variants

`seed001_vel_tracking`, `seed002_omni_idle20`, `seed009_xs_stance_fix`, `seed010_xs_stand_bootstrap`, and `seed011_xs_balance` were removed from this working copy. The remaining seed003 config is self-contained and no longer imports seed002.

If those ablations are needed again, restore them from old notes/commits instead of re-registering them in the baseline task map.

## Seed003 Behavior

`walk_z1_omni_run_seed003_idle20_prior23` differs from baseline `walk_z1_omni_run` in two places:

| item | baseline `walk_z1_omni_run` | seed003 |
| --- | --- | --- |
| standing command ratio | baseline command config | `rel_standing_envs=0.20` |
| command range `vx` | `(-1.0, 3.0)` | same |
| command range `vy` | `(-0.5, 0.5)` | same |
| command range `wz` | `(-1.5, 1.5)` | same |
| AMP prior dataset | original omni-run txt set | `z1_omni_run_seed3_idleboost` |
| idle prior probability | `1/11 ~= 9.1%` | `3/13 ~= 23.1%` |
| registration | automatic baseline task | explicit via `--extra_task_register` |

## Seed004 Behavior

`walk_z1_omni_run_seed004_omni_gravel` keeps seed003's command distribution and idle-boosted AMP prior, then switches training from the flat plane to IsaacLab terrain generator gravel.

| item | seed003 | seed004 |
| --- | --- | --- |
| terrain | `plane` | `generator` with `GRAVEL_TERRAINS_CFG` |
| terrain curriculum | n/a | enabled by the terrain generator |
| initial terrain level | n/a | `max_init_terrain_level=0` |
| default env count | inherited baseline default | `4096` |
| height scanner | `0.2m x 0.2m`, critic-only | `1.6m x 1.0m`, critic-only |
| AMP reward target | `0.6` | `0.8` |
| PPO fast-update default | inherited agent default | `num_steps_per_env=16`, `num_learning_epochs=3`, `num_mini_batches=4` |
| extra reward | none | zero-command linear/yaw drift penalties |
| command-tracking reward weights | `x=-1.0`, `y=-2.0`, `yaw=-1.5` | unchanged |
| command-tracking termination | `fail_time=3.0s`, `lin_err=0.35`, `yaw_err=0.25` | relaxed to `fail_time=4.0s`, `lin_err=0.50`, `yaw_err=0.35` |

The detailed seed003-vs-seed004 reward/termination comparison and A100 training snapshot live in `legged_lab/envs/dreame/seeds/seed004_omni_gravel/README.md`.

## Seed005 Behavior

`walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err` isolates a stronger velocity-error penalty experiment on top of seed004. Terrain, command ranges, idle prior, stand-still drift penalties, AMP settings, PPO defaults, and command-tracking termination thresholds stay the same as seed004. Only the command-error reward curriculum targets change:

| term | seed004 target | seed005 target |
| --- | ---: | ---: |
| `lin_vel_x_cmd_error_l2` | `-1.0` | `-1.5` |
| `lin_vel_y_cmd_error_l2` | `-2.0` | `-3.0` |
| `ang_vel_z_cmd_error_l2` | `-1.5` | `-2.5` |

## Seed008 Behavior

`walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior` keeps seed005's gravel terrain, fast PPO defaults, stronger x/y/yaw command-error curriculum, and seed003 idle boost, then adds a small lateral-prior dataset:

| source BVH | frame window | retargeted txt |
| --- | ---: | --- |
| `walk2_subject1.bvh` | `[5805, 5865)` | `walk2_subject1_5805_5865_lateral.txt` |
| `obstacles2_subject2.bvh` | `[5625, 5685)` | `obstacles2_subject2_5625_5685_lateral.txt` |

The generated prior directory is `z1_omni_run_seed8_lateral`, with 15 expert/display clips total: seed003's 13 clips plus the two lateral clips. Both generated expert clips are 77-dimensional and both display clips are 58-dimensional.

Seed008 also changes command/reward shaping for lateral following:

| item | seed005 | seed008 |
| --- | ---: | ---: |
| `commands.ranges.lin_vel_y` | `(-0.5, 0.5)` | `(-0.8, 0.8)` |
| `lin_vel_y_cmd_error_l2` target | `-3.0` | `-3.5` |
| `lateral_zero_yaw_rate_l2` | absent | `-1.5` when `abs(cmd_vy)>0.25` and `abs(cmd_wz)<0.15` |

Retargeted candidate NPZ files for visual inspection are staged under `outputs/lafan1_lateral_seed008/amp/` and can be played with `legged_lab/scripts/z1/vis_npz_dataset_labeled.py`.

## Seed012/013 Behavior

`xs_run_seed012_stand20` and `xs_run_seed013_stand10` replace the failed stand-first XS route. They inherit the base `xs_run` running task instead of seed010/011, keep the moving-command curriculum, and add only a small standing branch for balance robustness.

| item | base `xs_run` | seed012 | seed013 |
| --- | --- | --- | --- |
| standing command ratio | `0.05` | `0.20` | `0.10` |
| AMP prior | 5 `xs_run` clips | 5 run clips + weighted idle stand | 5 run clips + weighted idle stand |
| idle AMP sampling fraction | none | `0.20` via `MotionWeight=0.625` | `0.10` via `MotionWeight=0.278` |
| forward velocity curriculum cap | `12.0` | `8.0` | `8.0` |
| added reward | none | `com_over_feet=+1.0` | `com_over_feet=+1.0` |
| AMP/PPO blend | `amp_task_reward_lerp=0.5`, AMP coef curriculum `0.1->0.6` | `amp_task_reward_lerp=0.7`, fixed `amp_reward_coef=0.3` | same as seed012 |

Seed012 and seed013 are a clean standing-ratio ablation: their reward, PPO timing, AMP blend, speed cap, and clip set are identical except for the 20% vs 10% standing fraction.

Seed012:

```bash
export XS_SKIP_TERRAIN_FILTER=1
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed012_xs_stand20.register \
  --task=xs_run_seed012_stand20 \
  --seed=12 \
  --headless --logger=tensorboard --num_envs=4096 --device cuda:0 \
  --num-steps-per-env=16 --num-learning-epochs=3 --num-mini-batches=4
```

Seed013:

```bash
export XS_SKIP_TERRAIN_FILTER=1
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed013_xs_stand10.register \
  --task=xs_run_seed013_stand10 \
  --seed=13 \
  --headless --logger=tensorboard --num_envs=4096 --device cuda:1 \
  --num-steps-per-env=16 --num-learning-epochs=3 --num-mini-batches=4
```

## Run Commands

Baseline:

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --seed=1 --headless --logger=tensorboard --num_envs=8
```

Seed003:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed003_omni_idle20_prior23.register \
  --task=walk_z1_omni_run_seed003_idle20_prior23 \
  --seed=3 \
  --headless --logger=tensorboard --num_envs=8
```

Fast update Seed003:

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

Seed004 gravel terrain:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed004_omni_gravel.register \
  --task=walk_z1_omni_run_seed004_omni_gravel \
  --seed=4 \
  --headless --logger=tensorboard --num_envs=4096
```

Seed005 stronger velocity-error penalties:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed005_omni_gravel_penalty_on_vel_err.register \
  --task=walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err \
  --seed=5 \
  --headless --logger=tensorboard --num_envs=4096
```

Seed008 lateral prior:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed008_z1_omni_gravel_lateral_prior.register \
  --task=walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior \
  --seed=8 \
  --headless --logger=tensorboard --num_envs=4096
```

Seed012 XS standing-ratio 0.2:

```bash
export XS_SKIP_TERRAIN_FILTER=1
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed012_xs_stand20.register \
  --task=xs_run_seed012_stand20 \
  --seed=12 \
  --headless --logger=tensorboard --num_envs=4096 --device cuda:0 \
  --num-steps-per-env=16 --num-learning-epochs=3 --num-mini-batches=4
```

Seed013 XS standing-ratio 0.1:

```bash
export XS_SKIP_TERRAIN_FILTER=1
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed013_xs_stand10.register \
  --task=xs_run_seed013_stand10 \
  --seed=13 \
  --headless --logger=tensorboard --num_envs=4096 --device cuda:1 \
  --num-steps-per-env=16 --num-learning-epochs=3 --num-mini-batches=4
```

## Naming Rule

Use this pattern for future variants:

```text
<base_task>_seedNNN_<short_change_name>
```

Examples:

| future task | suggested folder |
| --- | --- |
| `walk_z1_omni_run_seed004_widecmd` | `legged_lab/envs/dreame/seeds/seed004_omni_widecmd/` |
| `walk_z1_omni_run_seed005_idle30_prior30` | `legged_lab/envs/dreame/seeds/seed005_omni_idle30_prior30/` |

Keep baseline task configs unchanged. Put experiment reward terms, command ranges, and registration files inside the corresponding seed folder.
