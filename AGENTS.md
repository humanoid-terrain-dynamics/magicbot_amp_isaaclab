# Repository Guidelines

## Scope

This repository is the clean Z1/Z2 IsaacLab AMP training package. Keep it focused on `walk_z1_transfer`, `walk_z1_transfer_vx6`, `walk_z1_omni_run`, and `z2_walk`. Do not reintroduce unrelated historical tasks, local logs, scratch renders, or ad hoc checkpoints from the old `AMP/` workspace.

## Project Structure

`legged_lab/` contains IsaacLab task code. Task configs live in `legged_lab/envs/dreame/`, shared environment/config code in `legged_lab/envs/base/`, assets in `legged_lab/assets/dreame_lite/`, motion data in `legged_lab/envs/dreame/datasets/`, and runtime scripts in `legged_lab/scripts/`. The vendored AMP RL dependency is `rsl_rl/`.

## Commands

Install with:

```bash
pip install -e .
cd rsl_rl && pip install -e .
```

Smoke train with:

```bash
python legged_lab/scripts/train.py --task=walk_z1_transfer --headless --logger=tensorboard --num_envs=8
python legged_lab/scripts/train.py --task=z2_walk --headless --logger=tensorboard --num_envs=8
```

Play/export with `python legged_lab/scripts/play.py --task=<task> --num_envs=1 --headless --video --load_run <run> --checkpoint <model.pt>`.

## Coding Style

Use Python with 4-space indentation and 120-character lines. Use `snake_case` for files, functions, task names, and datasets; use `PascalCase` for cfg/env classes. Register only supported tasks in `legged_lab/envs/__init__.py`.

## Repo Docs

The living migration and architecture guide is in `repo-docs/`. Start with `repo-docs/README.md`; use `repo-docs/walkthroughs/one-real-run.md` as the main behavior trace.

Before answering architecture, onboarding, migration, or "how does this work" questions, read the relevant guide pages and inspect the current source behind the answer. If the guide is missing, stale, or wrong, update the smallest owning page in the same turn before answering.

When code, config, data, scripts, tests, or behavior change, run an Understanding Sync check before finishing. Patch only guide pages that would otherwise mislead the next reader. Record meaningful guide updates in `repo-docs/change-log.md` with verification and `Synced through <sha>` when git is available.
