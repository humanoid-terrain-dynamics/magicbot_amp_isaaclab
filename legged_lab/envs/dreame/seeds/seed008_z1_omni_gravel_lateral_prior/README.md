# Seed008 Z1 Omni Gravel Lateral Prior

Optional Z1 omni-run seed for gravel training with two LAFAN1-derived lateral clips added to the seed003 idle-boosted prior set.

Task name:

```text
walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior
```

Training command:

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed008_z1_omni_gravel_lateral_prior.register \
  --task=walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior \
  --seed=8 \
  --headless --logger=tensorboard --num_envs=4096
```

Delta from seed005:

- AMP/display prior switches to `z1_omni_run_seed8_lateral`: seed003's 13 clips plus `walk2_subject1_5805_5865_lateral` and `obstacles2_subject2_5625_5685_lateral`.
- `lin_vel_y` command range widens from `(-0.5, 0.5)` to `(-0.8, 0.8)`.
- `lin_vel_y_cmd_error_l2` curriculum target strengthens from `-3.0` to `-3.5`.
- Adds `lateral_zero_yaw_rate_l2=-1.5`, active only when `abs(cmd_vy)>0.25` and `abs(cmd_wz)<0.15`, to discourage yaw drift during sideways commands.

Generated candidate NPZ clips for visual review live under `outputs/lafan1_lateral_seed008/amp/`.

Playback for visual review:

```bash
python legged_lab/scripts/z1/vis_npz_dataset_labeled.py \
  --npz_folder outputs/lafan1_lateral_seed008/amp \
  --loop_each
```
