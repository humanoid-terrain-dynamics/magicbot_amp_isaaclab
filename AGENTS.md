# Repository Guidelines

> **Read [`CLAUDE.md`](CLAUDE.md) first.** It is the authoritative guide for working in
> this repo: install, the full CLI surface, the four-layer architecture, the AMP `.txt`
> motion format, robots/checkpoints/sim2real, and the conventions & gotchas. This file
> only states the hard scope and process rules that override default behavior; it does
> not duplicate CLAUDE.md. When the two disagree, CLAUDE.md is the more detailed source
> and this file is the binding contract on scope.

## Scope

This repository is the clean Z1/Z2/XS IsaacLab AMP training package. Keep exactly these
tasks registered in `legged_lab/envs/__init__.py`:

- `walk_z1_transfer`
- `walk_z1_transfer_vx6`
- `walk_z1_omni_run`
- `z2_walk`
- `xs_run`

Experiment-specific reward/command variants go under `legged_lab/envs/dreame/seeds/` and
are opt-in via `--extra_task_register=<seed>.register` — **not** in the baseline registry.
Do not reintroduce unrelated historical tasks (`run`, `walk_with_sensor`, `run_with_sensor`,
`z1_12dof_walk`), local logs, scratch renders, or ad hoc checkpoints from the old `AMP/`
workspace. The gitignored sim2real/deploy directories (`AAAtmp/`, `deploy/`,
`biped_lcm_types/`, `humanoid_lcm_latest/`, `humanoid_x11/`, `lite_humanoid_controller/`,
`magicbot-z1_sdk/`) are external SDKs / board tooling, not training code — do not wire them
into the training path.

## Project Structure

`legged_lab/` contains the IsaacLab task code: task configs in `legged_lab/envs/dreame/`,
shared env/config base in `legged_lab/envs/base/`, assets in `legged_lab/assets/dreame_lite/`
(`dreame_z1/`, `z2/`, `xs/`), AMP motion data in `legged_lab/envs/dreame/datasets/`, seed
variants in `legged_lab/envs/dreame/seeds/`, and runtime + motion-prep + sim2sim scripts in
`legged_lab/scripts/`. The vendored AMP RL dependency is `rsl_rl/` (package path
`rsl_rl/rsl_rl/`). The `magicbot-XS/` sibling holds the XS robot description + PKL viewer.

## Commands

Install, train, play, smoke, and compile-check commands are in
[CLAUDE.md · Common commands](CLAUDE.md#common-commands). Use those exact forms; note in
particular that `--device` is written to both env and agent cfg, and `--resume` is a
`type=bool` flag (`--resume True`), not store_true.

## Coding Style

Python, 4-space indentation, 120-character lines. `snake_case` for files, functions, task
names, and datasets; `PascalCase` for cfg/env classes. Register only the supported tasks in
`legged_lab/envs/__init__.py` (see Scope).

## Repo Docs

The living migration and architecture guide is in **`docs/`** (renamed from `repo-docs/`;
treat `docs/` as current). Start with `docs/README.md`; use
`docs/walkthroughs/one-real-run.md` as the main behavior trace and `docs/architecture.md`
for the framework diagram. The docs are in 简体中文 — match that when editing them.

Before answering architecture, onboarding, migration, or "how does this work" questions,
read the relevant `docs/` pages and inspect the current source behind the answer. If the
guide is missing, stale, or wrong, update the smallest owning page in the same turn before
answering.

When code, config, data, scripts, tests, or behavior change, run an Understanding Sync
check before finishing. Patch only guide pages that would otherwise mislead the next
reader. Record meaningful guide updates in `docs/change-log.md` with verification and
`Synced through <sha>` when git is available.
