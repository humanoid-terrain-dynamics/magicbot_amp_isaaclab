# CLAUDE.md

This file provides Claude-specific guidance for this repository. `AGENTS.md` is the binding guide.

## Scope

`magicbot_amp_isaaclab` is now the Z1-only IsaacLab + LeggedLab AMP training package.

The default task registry must contain only:

- `walk_z1_omni_run`

Z1 reward and command experiments live under `legged_lab/envs/dreame/seeds/` and are opt-in via
`--extra_task_register=<seed>.register`. Do not add seed tasks to the baseline registry.

## Install

Use an existing IsaacLab / IsaacSim Python environment, then install both editable packages:

```bash
pip install -e .
cd rsl_rl && pip install -e .
```

Do not replace the vendored `rsl_rl/`. This copy carries the AMP runner, AMPPPO algorithm,
motion loader, discriminator, and normalizer used by the Z1 checkpoints.

## Common Commands

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=4096 --device cuda:0
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=8 --max_iterations=1 --device cuda:0
python -m compileall -q legged_lab rsl_rl
```

Play/export from an IsaacLab checkpoint:

```bash
python legged_lab/scripts/play.py --task=walk_z1_omni_run --num_envs=1 --headless --video --duration_s 12 --cmd_vx 2.0 --cmd_vy 0.0 --cmd_wz 0.0 --device cuda:0 --load_run <run> --checkpoint <model.pt>
```

Run the recommended Z1 sim2sim base model:

```bash
python legged_lab/scripts/z1/sim2sim.py \
  --policy checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt \
  --command 2.0 0.0 0.0 \
  --terrain gravel --terrain-level 5
```

## Architecture Notes

- Z1 assets live under `legged_lab/assets/dreame_lite/dreame_z1/`.
- Z1 task configs live under `legged_lab/envs/dreame/`.
- AMP motion clips live under `legged_lab/envs/dreame/datasets/motion_amp_expert/z1_omni_run_seed*/`.
- `DreameEnv` is the shared IsaacLab runtime used by the Z1 task and opt-in Z1 seeds.
- `rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` runs AMPPPO with the AMP discriminator.
- `legged_lab/scripts/z1/sim2sim.py` is the supported CPU MuJoCo sim2sim entry point.

## Local-Only Material

External SDKs and archived non-Z1 robot workspaces are ignored and should not be wired into training:

- `AAAtmp/`
- `deploy/`
- `biped_lcm_types/`
- `magicbot-XS/`
- archived Z2/XS assets, configs, datasets, scripts, and checkpoints

Keep generated videos, GIFs, frame grabs, and evaluation JSON under the owning checkpoint folder.
