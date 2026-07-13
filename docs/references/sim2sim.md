# MuJoCo Sim2Sim Layout

The clean IsaacLab skeleton keeps sim2sim entries separated by robot:

| robot | entry | default checkpoint dir | default MJCF |
| --- | --- | --- | --- |
| Z1 23-DoF | `legged_lab/scripts/z1/sim2sim.py` | `checkpoints/walk_z1_transfer_vx6/` | `legged_lab/assets/dreame_lite/dreame_z1/mjcf/MagicBotZ1_23dof_20260325.xml` |
| Z2 31-DoF | `legged_lab/scripts/z2/sim2sim.py` | `checkpoints/z2_walk/` | `legged_lab/assets/dreame_lite/z2/mjcf/MagicBotZ2_hosted.xml` |

Examples:

```bash
python legged_lab/scripts/z1/sim2sim.py --policy checkpoints/walk_z1_transfer_vx6/model_3200.pt --headless --smoke 200 --command 1.0 0 0
python legged_lab/scripts/z2/sim2sim.py --policy checkpoints/z2_walk/model_8100_best_reward_20260707.pt --headless --smoke 100 --command 1.0 0 0
```

The runner accepts either exported JIT policy files or raw `rsl_rl` checkpoints. It infers actor dimensions from the checkpoint and maps policy joints to MuJoCo joints by name.

## Terrain (`--terrain`)

The Z1 sim2sim selects its ground via `--terrain {plane,gravel}` (default `plane`):

- `plane` — the robot MJCF's flat floor (no extra assets needed).
- `gravel` — swaps the floor for the exported IsaacLab gravel **heightfield** and spawns the robot
  at the chosen difficulty row via `--terrain-level L` (0 = easiest/near-flat … 9 = hardest).
  Requires `gravel.hfd` + `gravel_origins.json` under `--terrain-assets <dir>` (default:
  `checkpoints/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/terrain/`).

The gravel assets are produced by `legged_lab/scripts/export_terrain.py` (run on the A100
`isaaclab_232` env — it needs the IsaacSim AppLauncher because `isaaclab.terrains` imports USD/`pxr`):

```bash
python legged_lab/scripts/export_terrain.py --headless --device cuda:4 \
  --out-dir /data/pan-hh/gravel_terrain --cfg gravel --num-cols 4 --border-width 1.0 --resolution 0.1
```

It builds the same `GRAVEL_TERRAINS_CFG` `TerrainGenerator` the env uses, rasterizes the merged
trimesh into a MuJoCo heightfield (`.hfd` = `int32 nrow + int32 ncol + nrow*ncol float32`,
normalized to [0,1] and scaled by `size[2]=hmax`), and writes per-row spawn origins to JSON.
At runtime, Z1 sim2sim samples the actual `.hfd` surface at the selected level origin and sets
`pelvis_z = sampled_hfield_z + robot.base_z`; it does not trust the IsaacLab origin `z` directly.
Each gravel launch also prints a foot-box clearance check against the same heightfield. A healthy
launch prints `terrain clearance OK`; `SINKING` means at least one foot collision box starts below
the sampled MuJoCo surface and the terrain/export path should be checked before evaluating behavior.
For debugging only, `--terrain-level` values above the exported range `0..9` are treated as synthetic:
the spawn/view is aligned to the known-good level 5 location, while the vertical hfield scale is
multiplied by `requested_level / 9`. This is only for stress-testing height; it is not an IsaacLab
curriculum row.

> **Why a heightfield, not a mesh?** MuJoCo's box-vs-mesh contact yields single-point contacts
> that the policy cannot balance on (the robot falls even on a flat mesh). A heightfield gives a
> stable contact patch (like a plane). This is why the exporter rasterizes rather than shipping the trimesh STL.

Current local smoke results:

| robot | checkpoint | command | result |
| --- | --- | --- | --- |
| Z1 | `checkpoints/walk_z1_transfer_vx6/model_3200.pt` | `vx=1.0, vy=0.0, wz=0.0` | 6.0 s rollout, no fall, avg base velocity `[0.7279, -0.0732, -0.0031]` m/s |
| Z2 | `checkpoints/z2_walk/model_8100_best_reward_20260707.pt` | `vx=1.0, vy=0.0, wz=0.0` | 2.0 s smoke, no fall, avg base velocity `[0.7353, 0.0027, 0.0086]` m/s |
| Z1 | `checkpoints/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/best_so_far_model_36100.pt` | `--terrain plane vx=2.0` | walks ~1.7 m/s, no fall |
| Z1 | same | `--terrain gravel --terrain-level 0 vx=2.0` | walks 1.71 m/s, no fall (heightfield) |
| Z1 | same | `--terrain gravel --terrain-level {2,5} vx=2.0` | falls — harder sub-terrain at the spawn; PhysX→MuJoCo contact gap (see seed005 README) |
