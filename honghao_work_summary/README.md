# Seed004g Training -> Sim2Sim Bundle

This directory is the reduced artifact set for the only retained training seed:

`seed004g_direct_upstream_feet_force_feet_xy_distance`

The bundle keeps the trained checkpoint, the exact AMP motion-prior clips used by
the seed, the seed registration/configuration, the upstream Legged Lab/AMP source
closure, the vendored `rsl_rl`, and the Z1 MuJoCo model/meshes required for sim2sim.

## Layout

- `checkpoints/seed004g_model_11400.pt`: trained seed004g checkpoint.
- `legged_lab/envs/dreame/seeds/seed004g_direct_upstream_feet_force_feet_xy_distance/`: seed config, registration, and package init.
- `legged_lab/envs/dreame/datasets/motion_amp_expert/z1_omni_run_seed3_idleboost/`: 77-dim discriminator clips.
- `legged_lab/envs/dreame/datasets/motion_visualization/z1_omni_run_seed3_idleboost/`: 58-dim visualization clips.
- `legged_lab/`: relevant upstream environment, reward, terrain, asset, utility, training, and sim2sim code.
- `rsl_rl/`: vendored AMP-enabled RSL-RL implementation; do not replace with upstream RSL-RL.
- `sim2sim/robot/`: standalone copy of the Z1 MuJoCo XML and referenced meshes.
- `MANIFEST.txt`: artifact inventory with byte sizes and SHA-256 hashes.

## Runtime

The training path requires Isaac Sim 4.5.0 and Isaac Lab 2.1.0. Local static checks
can use `python -m compileall -q legged_lab rsl_rl`; environment
instantiation and training must run in the Isaac Lab runtime on the GPU server.

Run from this directory (the repository root):

```powershell
python legged_lab/scripts/train.py `
  --task=walk_z1_omni_run_seed004g_direct_upstream_feet_force_feet_xy_distance `
  --extra_task_register=legged_lab.envs.dreame.seeds.seed004g_direct_upstream_feet_force_feet_xy_distance.register `
  --headless --num_envs=8 --max_iterations=1 --device=cuda:0
```

For MuJoCo sim2sim, pass the checkpoint explicitly and keep the training gait
alignment flags. Seed004g uses `gait_cycle=0.8` and `gait_air_ratio=0.5`:

```powershell
python legged_lab/scripts/z1/sim2sim.py `
  --policy ..\checkpoints\seed004g_model_11400.pt `
  --gait-cycle 0.8 --gait-air-ratio 0.5 `
  --command 1.0 0.0 0.0 --smoke 200 --headless
```

The external MuJoCo/Isaac Lab installations remain prerequisites; they are not
duplicated in this artifact bundle.
