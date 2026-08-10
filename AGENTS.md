# Repository Guidelines

> This is the binding guide for agents working in this repo. It defines the hard scope,
> process rules, artifact placement, command forms, and doc-sync expectations. For detailed
> architecture and onboarding context, use `docs/` and inspect the current source behind
> the answer. When guidance conflicts, this file controls scope and process.

## Scope

This repository is the clean Z1 IsaacLab AMP training package. Keep exactly this task
registered in `legged_lab/envs/__init__.py`:

- `walk_z1_omni_run`

Experiment-specific reward/command variants go under `legged_lab/envs/dreame/seeds/` and
are opt-in via `--extra_task_register=<seed>.register`, not in the baseline registry. Do
not reintroduce removed or unrelated historical Z1 forward-curriculum tasks, old sensor
tasks (`run`, `walk_with_sensor`, `run_with_sensor`, `z1_12dof_walk`), local logs, scratch
renders, or ad hoc checkpoints from the old `AMP/` workspace. The gitignored
sim2real/deploy directories (`AAAtmp/`, `deploy/`, `biped_lcm_types/`,
`humanoid_lcm_latest/`, `humanoid_x11/`, `lite_humanoid_controller/`,
`magicbot-z1_sdk/`) are external SDKs / board tooling, not training code.

## Project Structure

`legged_lab/` contains the IsaacLab task code: task configs in `legged_lab/envs/dreame/`,
shared env/config base in `legged_lab/envs/base/`, Z1 assets in
`legged_lab/assets/dreame_lite/dreame_z1/`, AMP motion data in
`legged_lab/envs/dreame/datasets/`, seed variants in `legged_lab/envs/dreame/seeds/`, and
runtime + motion-prep + sim2sim scripts in `legged_lab/scripts/`. The vendored AMP RL
dependency is `rsl_rl/` (package path `rsl_rl/rsl_rl/`).

## Artifact Placement

Keep pulled checkpoints and their local evaluation artifacts together under
`checkpoints/<task-or-seed>/`. Videos, frame grabs, sim2sim/IsaacLab reports, reward plots,
and motion-prior candidate scratch data should be placed in a named subdirectory of the
owning checkpoint folder instead of a top-level scratch artifact directory.

## Runtime Baseline

The verified training runtime is **Isaac Sim 4.5.0** (`4.5.0-rc.36+release.19112.f59b3005`)
with **Isaac Lab 2.1.0**. This is the only supported runtime for current Z1 training,
including seed005d. Do not change training code to support Isaac Sim 5.1.0.0 or a different
Isaac Lab release unless that migration is explicitly requested and isolated from the 4.5/2.1
path. See `AAAtmp/IsaacSim_5_adaptive/README.md` for deferred 5.1 compatibility notes.

On a shared GPU host, inspect GPU availability and pin physical devices with
`CUDA_VISIBLE_DEVICES`. After pinning, use the process-local index for `--device`; for example,
`CUDA_VISIBLE_DEVICES=3 ... --device cuda:0` selects physical GPU 3.

## Commands

Use an existing IsaacLab / IsaacSim Python environment, then install both editable packages:

```bash
pip install -e .
cd rsl_rl && pip install -e .
```

Train with the script entry points under `legged_lab/scripts/`:

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=4096 --device cuda:0
```

Use a small smoke run or static compile check before broader changes:

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=8 --max_iterations=1 --device cuda:0
python -m compileall -q legged_lab rsl_rl
```

Play/export/record from a checkpoint:

```bash
python legged_lab/scripts/play.py --task=walk_z1_omni_run --num_envs=1 --headless --video --duration_s 12 --cmd_vx 2.0 --cmd_vy 0.0 --cmd_wz 0.0 --device cuda:0 --load_run <run> --checkpoint <model.pt>
```

Opt in to seed variants with `--extra_task_register`:

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run_seed003_idle20_prior23 --extra_task_register=legged_lab.envs.dreame.seeds.seed003_omni_idle20_prior23.register --headless --num_envs=4096 --device cuda:0
```

`--device` is written to both env and agent cfg. `--resume` is a `type=bool` flag
(`--resume True`), not store_true.

## Coding Style

Python, 4-space indentation, 120-character lines. `snake_case` for files, functions, task
names, and datasets; `PascalCase` for cfg/env classes. Register only the supported task in
`legged_lab/envs/__init__.py` (see Scope).

## Repo Docs

The living migration and architecture guide is in **`docs/`** (renamed from `repo-docs/`;
treat `docs/` as current). Start with `docs/README.md`; use
`docs/walkthroughs/one-real-run.md` as the main behavior trace and `docs/architecture.md`
for the framework diagram. The docs are in Simplified Chinese; match that when editing them.

Before answering architecture, onboarding, migration, or "how does this work" questions,
read the relevant `docs/` pages and inspect the current source behind the answer. If the
guide is missing, stale, or wrong, update the smallest owning page in the same turn before
answering.
