# Z1 Sim2Sim

Entry point:

```bash
python legged_lab/scripts/z1/sim2sim.py --policy checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt --command 1.0 0 0
```

Defaults:

- Robot/task family: `walk_z1_omni_run` and opt-in Z1 omni seeds
- Recommended base checkpoint: `checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt`
- MuJoCo XML: `legged_lab/assets/dreame_lite/dreame_z1/mjcf/MagicBotZ1_23dof_20260325.xml`

## Gait Alignment Gate

**No defaults — both `--gait-cycle` and `--gait-air-ratio` are required on every run.** The
phase-ratio observation the policy was trained on is driven by both, and there is no trustworthy
default (base Z1 trains at `1.0 s / 0.5 air`, while every seed007 long-stride policy trains at
`0.7 s / 0.6 air`). If either flag is missing, the sim refuses to start (exit code 2):

```bash
python legged_lab/scripts/z1/sim2sim.py ^
  --policy checkpoints/seed007_h/model_7200.pt ^
  --gait-cycle 0.7 --gait-air-ratio 0.6 ^
  --command 1.0 0.0 0.0
```

The training gaits in this repo are:

| Policy family | `gait_cycle` | `gait_air_ratio` |
|---|---|---|
| Z1 default `walk_z1_omni_run` | 1.0 s | 0.5 |
| seed007 long-stride (`seed007_a`…`seed007_h`) | 0.7 s | 0.6 |

`--gait-cycle-adaptive` only changes the phase clock; `--gait-air-ratio` is still required. The
same gate applies to `sim2sim_comparison.py`.

## Terrain And Heading Checks

Flat MuJoCo smoke:

```bash
python legged_lab/scripts/z1/sim2sim.py --policy checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt --smoke 200 --headless
```

Seed004d is the current base model for Z1 gravel sim2sim. It was selected from the A100
`2026-07-19_03-52-39_real_4096_overwrite_seed004d_20260719_035157` run and won 5/6 local
blind random-velocity gravel + push trials against seed003c.

Balance check without reset: start with a walking command, then switch the command to `0 0 0` after the selected
sim time. This does not reset pose, velocity, action history, or gait phase.

```bash
python legged_lab/scripts/z1/sim2sim.py ^
  --policy checkpoints/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/best_so_far_model_46600.pt ^
  --command 2.0 0.0 0.0 ^
  --zero-command-after 4.0
```

Gravel sim2sim uses exported IsaacLab gravel heightfield assets and spawns the robot at the selected terrain
level origin:

```bash
python legged_lab/scripts/z1/sim2sim.py ^
  --policy checkpoints/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/best_so_far_model_36100.pt ^
  --command 2.0 0.0 0.0 ^
  --terrain gravel --terrain-level 5 ^
  --terrain-assets checkpoints/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/terrain
```

If exported IsaacLab terrain assets are not available locally, generate MJLab-style omni-run gravel assets on demand:

```bash
python legged_lab/scripts/z1/sim2sim.py ^
  --policy checkpoints/walk_z1_omni_run_seed003_idle20_prior23/best_so_far_model_35700.pt ^
  --command 2.0 0.0 0.0 ^
  --terrain gravel --terrain-level 5 ^
  --generate-terrain
```

`--generate-terrain` writes `checkpoints/sim2sim_terrain/mjlab_gravel/gravel.hfd` and
`checkpoints/sim2sim_terrain/mjlab_gravel/gravel_origins.json`. The preset mirrors the MJLab
`OMNIRUN_GRAVEL_TERRAINS_CFG`: 10 difficulty rows, 8 m x 8 m cells, and column allocation by
`random_rough=0.2`, `pyramid_slope_up=0.3`, `pyramid_slope_down=0.3`, `boxes=0.2`.

For visualization-only straight-line checks on rough gravel, add a passive world-yaw anchor:

```bash
python legged_lab/scripts/z1/sim2sim.py ^
  --policy checkpoints/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/best_so_far_model_36100.pt ^
  --command 2.0 0.0 0.0 ^
  --terrain gravel --terrain-level 5 --lock-heading
```

`--lock-heading` applies a sim-only yaw spring/damper to the floating-base yaw DOF. It does not change the
policy command or add an IMU heading controller. Use `--heading-k` and `--heading-d` to override the default
`50.0` / `6.0` values.

## LAFAN1 Retarget And Review

Local Z1 retarget helper:

```bash
set PYTHONPATH=D:\Desktop_Files\humanoid-terrain-dynamics\magicbot_amp_mjlab\src
python legged_lab/scripts/z1/bvh_to_amp_npz.py ^
  --bvh_file D:\Users\20174\Downloads\lafan1\walk2_subject1.bvh ^
  --start_frame 5805 --end_frame 5865 ^
  --output_amp checkpoints\walk_z1_omni_run_seed015_wide_y_highturn_stance_mb3\motion_prior_candidates\lafan1_lateral\amp\walk2_subject1_5805_5865_lateral.npz ^
  --output_pkl checkpoints\walk_z1_omni_run_seed015_wide_y_highturn_stance_mb3\motion_prior_candidates\lafan1_lateral\pkl\walk2_subject1_5805_5865_lateral.pkl ^
  --output_qpos checkpoints\walk_z1_omni_run_seed015_wide_y_highturn_stance_mb3\motion_prior_candidates\lafan1_lateral\qpos\walk2_subject1_5805_5865_lateral_qpos.npz ^
  --root_origin_offset --height_adjust
```

Review generated NPZ clips:

```bash
python legged_lab/scripts/z1/vis_npz_dataset_labeled.py --npz_folder checkpoints/walk_z1_omni_run_seed015_wide_y_highturn_stance_mb3/motion_prior_candidates/lafan1_lateral/amp --loop_each
```

The NPZ viewer accepts both GMR Z1 24-DoF clips and this repo's Z1 23-DoF clips. For 24-DoF input it drops the extra GMR joint before applying frames to `MagicBotZ1_23dof_20260325.xml`.

Review IsaacLab AMP visualization TXT clips:

```bash
python legged_lab/scripts/z1/vis_txt_dataset_labeled.py
python legged_lab/scripts/z1/vis_txt_dataset_labeled.py --clip idle
python legged_lab/scripts/z1/vis_txt_dataset_labeled.py --clip 3 --no-loop
```

The TXT viewer uses the task's `amp_motion_files_display` list and calls `DreameEnv.visualize_motion()`. For seed003
this points at `legged_lab/envs/dreame/datasets/motion_visualization/z1_omni_run_seed3_idleboost/*.txt`, not the
`motion_amp_expert` discriminator-observation files.
