# MagicBot AMP IsaacLab

This is the clean Z1/Z2 IsaacLab AMP training package extracted from the larger `AMP/` workspace. It keeps only the pieces needed to train and play the current IsaacLab tasks:

- `walk_z1_transfer`
- `walk_z1_transfer_vx6`
- `walk_z1_omni_run`
- `z2_walk`

The detailed migration guide lives in `repo-docs/`. For a framework diagram of the IsaacLab training loop (data → env → runner → play/export), see [`repo-docs/architecture.md`](repo-docs/architecture.md). Start with `repo-docs/README.md`, then read `repo-docs/walkthroughs/one-real-run.md` for the full training path.

## Install

Use an IsaacLab / IsaacSim Python environment, then install both editable packages:

```bash
pip install -e .
cd rsl_rl && pip install -e .
```

Do not replace the vendored `rsl_rl/` with upstream `rsl_rl`; this copy contains the AMP runner, motion loader, discriminator, and normalizer used by the checkpoints.

## Train

```bash
python legged_lab/scripts/train.py --task=walk_z1_transfer --headless --logger=tensorboard --num_envs=4096 --device cuda:0
python legged_lab/scripts/train.py --task=z2_walk --headless --logger=tensorboard --num_envs=64 --device cuda:0
```

For a quick import/runtime smoke test, lower `--num_envs` to `8`.

## Play And Export

```bash
python legged_lab/scripts/play.py --task=walk_z1_transfer --num_envs=1 --headless --video --duration_s 12 --cmd_vx 3.5 --load_run <run> --checkpoint <model.pt>
```

`play.py` loads a checkpoint from `logs/<experiment>/<run>/`, disables training randomization, exports `policy.pt` and `policy.onnx`, and can record a video under the run's `exported/` directory.

## Kept Scope

This repo keeps Z1/Z2 IsaacLab assets, AMP motion data, shared environment code, reward/terrain/sensor utilities, and the vendored AMP `rsl_rl`. It intentionally excludes the old `AAAtmp/`, broad historical tasks, generated logs, exported ad hoc policies, and MuJoCo scratch outputs from the source workspace.

Experimental seed variants live under `legged_lab/envs/dreame/seeds/` and are **not** registered by default (opt-in via `--extra_task_register`). Only `seed003_omni_idle20_prior23` is kept; `seed001_vel_tracking` and `seed002_omni_idle20` have been removed. See [`repo-docs/references/task-seed-variants.md`](repo-docs/references/task-seed-variants.md).
