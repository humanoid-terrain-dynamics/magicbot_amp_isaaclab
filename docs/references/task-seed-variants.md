# Task and Seed Variant Matrix

当前 upstream working copy 只保留 Z1 默认任务和 Z1 opt-in seeds。

## Baseline Task

| task name | default registered | source config | purpose |
| --- | --- | --- | --- |
| `walk_z1_omni_run` | yes | `legged_lab/envs/dreame/walk_z1_omni_run_cfg.py` | Z1 omni-run baseline |

## Active Z1 Seeds

| task name | source config | checkpoint folder | purpose |
| --- | --- | --- | --- |
| `walk_z1_omni_run_seed003_idle20_prior23` | `legged_lab/envs/dreame/seeds/seed003_omni_idle20_prior23/z1_omni_idle20_prior23_cfg.py` | `checkpoints/walk_z1_omni_run_seed003_idle20_prior23/` | `rel_standing_envs=0.20` plus idle-boost AMP prior |
| `walk_z1_omni_run_seed003c_antishuffle_clearance` | `legged_lab/envs/dreame/seeds/seed003c/z1_omni_antishuffle_clearance_cfg.py` | `checkpoints/walk_z1_omni_run_seed003c_antishuffle_clearance/` | flat continuation with anti-shuffle gait-contact and swing-clearance rewards |
| `walk_z1_omni_run_seed004c_terrain_antishuffle_clearance` | `legged_lab/envs/dreame/seeds/seed004c/z1_omni_terrain_antishuffle_clearance_cfg.py` | `checkpoints/walk_z1_omni_run_seed004c_terrain_antishuffle_clearance/` | gravel-terrain continuation of seed003c |
| `walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking` | `legged_lab/envs/dreame/seeds/seed004d_inherit_c_with_terrain_better_vx_tracking/z1_omni_terrain_inherit_c_better_vx_tracking_cfg.py` | `checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/` | current Z1 gravel sim2sim base model |
| `walk_z1_omni_run_seed015_wide_y_highturn_stance_mb3` | `legged_lab/envs/dreame/seeds/seed015_omni_wide_y_highturn_stance_mb3/z1_omni_wide_y_highturn_stance_mb3_cfg.py` | `checkpoints/walk_z1_omni_run_seed015_wide_y_highturn_stance_mb3/` | wide lateral command, high-turn priors, stance reward additions |

All retained seeds are opt-in only. Use `--extra_task_register=<module>.register`; do not add them to
`legged_lab/envs/__init__.py`.

## Run Commands

Seed004d:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed004d_inherit_c_with_terrain_better_vx_tracking.register \
  --task=walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking \
  --headless --logger=tensorboard --num_envs=4096 --device cuda:0
```
