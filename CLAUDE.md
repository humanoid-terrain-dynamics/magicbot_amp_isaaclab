# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`magicbot_amp_isaaclab` is the **clean IsaacLab AMP training package for Magicbot Z1 (23-DoF) and Z2 (31-DoF)** walking/running. It was extracted from a larger, messier `AMP/` workspace and deliberately keeps only four tasks:

- `walk_z1_transfer` — Z1 23-DoF, AMP + PPO, with a `lin_vel_x` command curriculum up to ~3.5 m/s.
- `walk_z1_transfer_vx6` — Z1 high-speed command variant (inherits the Z1 transfer cfg).
- `walk_z1_omni_run` — Z1 23-DoF omni-run (bidirectional `vx`, lateral `vy`, yaw-rate commands; inherits the Z1 transfer cfg, no forward curriculum).
- `z2_walk` — Z2 31-DoF, standalone config (no inheritance from the Z1 walk cfg).

This is a **sibling, not a fork, of the `AMP_mjlab/` and `Z1_AMP_MJLAB/` projects** one level up. Those are **mjlab**-based; this one is **IsaacLab + LeggedLab** (`legged_lab/` package, `LeggedLab` 0.1.0). Do not conflate the stacks — they share neither env framework nor RL runner nor motion format.

**Read `AGENTS.md` and `repo-docs/README.md` first** — the repo-docs tree is the authoritative architecture/migration/onboarding guide (written in 简体中文) and `AGENTS.md` sets hard scope + doc-sync rules. This file complements them; it does not replace them.

## Install

Use an existing **IsaacLab / IsaacSim** Python env (one that already boots Omniverse). Then install both editable packages, in order:

```bash
pip install -e .                  # installs the LeggedLab package (legged_lab/)
cd rsl_rl && pip install -e .     # vendored AMP rsl_rl
```

**Do not replace the vendored `rsl_rl/` with upstream `rsl_rl`.** This copy carries the AMP runner (`AmpOnPolicyRunner`), `AMPPPO` algorithm, motion loader, discriminator, and empirical normalizer that the checkpoints depend on. `setup.py` lists `IsaacLab`, `pynput`, `pygame`, `mujoco==3.3.2`, `mujoco-python-viewer`, `matplotlib` as runtime deps.

The local Windows box is for **editing + compile checks only**. Actual training runs happen on the remote A100 (env `isaaclab_232`); see the parent `humanoid-terrain-dynamics/CLAUDE.md` for GPU-server rules. There is **no `logs/` and no checkpoints in this repo** — they live on the server and are pulled back into the old `AAAtmp/` workspace, not here.

## Common commands

All entry points live in `legged_lab/scripts/`. `train.py` / `play.py` use **plain argparse** (task name is a positional/`--task` string), **not** mjlab's tyro/dotted-path CLI and **not** `isaaclab_tasks`' `--task`.

```bash
# Train (headless, tensorboard). Drop --num_envs to 8 for an import/runtime smoke test.
python legged_lab/scripts/train.py --task=walk_z1_transfer --headless --logger=tensorboard --num_envs=4096 --device cuda:0
python legged_lab/scripts/train.py --task=z2_walk          --headless --logger=tensorboard --num_envs=64   --device cuda:0

# Minimal smoke (one learning iteration): add  --max_iterations=1 --num_envs=8
# Static compile check (no GPU/app needed):
python -m compileall -q legged_lab rsl_rl

# Play / export / record. Disables training randomization + curriculum,
# exports policy.pt + policy.onnx into the run's exported/ dir, optionally records video.
python legged_lab/scripts/play.py --task=walk_z1_transfer --num_envs=1 --headless --video \
    --duration_s 12 --cmd_vx 3.5 --device cuda:0 \
    --load_run 2026-07-07_22-19-04 --checkpoint model_8300.pt
```

CLI surface (defined in `legged_lab/utils/cli_args.py`, plus AppLauncher args): `--task`, `--num_envs`, `--seed`, `--max_iterations`, `--experiment_name`, `--run_name`, `--resume`, `--load_run`, `--checkpoint`, `--logger {wandb,tensorboard,neptune}`, `--distributed`, and AppLauncher's `--device`/`--headless`. `play.py` adds fixed-command args `--cmd_vx/vy/wz`, `--duration_s`, `--video`, and diagnostics `--log_joint_tn` / `--log-pelvis-rp` / `--print-foot-force` (which write CSVs the `plot_*_from_csv.py` scripts consume).

A successful training smoke prints `Learning iteration 0/1` with `Total timesteps: ...` and AMP/PPO metrics — that confirms AppLauncher boot, task registration, asset + motion loading, and runner init.

## Architecture

The pipeline is four layers; `repo-docs/architecture.md` has the full Mermaid version and `repo-docs/walkthroughs/one-real-run.md` traces one command end-to-end.

```
assets/dreame_lite/{dreame_z1, z2}/  ──►  envs/dreame/*_cfg.py  ──►  DreameEnv  ──►  AmpOnPolicyRunner  ──►  logs/<exp>/<run>/model_*.pt
datasets/motion_amp_expert/{z1_transfer,z2}/*.txt ──────────────────────────────────►  (AMP expert transitions)
                                                                                       play.py ──► exported/{policy.pt,policy.onnx} + videos/
```

### Task registration is import-driven and uses a *custom* registry
`legged_lab/envs/__init__.py` calls `task_registry.register(name, DreameEnv, env_cfg, agent_cfg)` for exactly the four tasks. The `task_registry` is **`legged_lab/utils/task_registry.py`'s own `TaskRegistry`**, *not* IsaacLab's `isaaclab_tasks` registry. Scripts trigger registration by `from legged_lab.envs import *` (see `train.py`/`play.py`). **All four tasks map to the same env class `DreameEnv`** — Z1 vs Z2 is purely a cfg swap.

### Config layering
- **Z1**: `walk_cfg.py` is the **base** (`DreameWalkFlatEnvCfg` / `DreameWalkAgentCfg`); `walk_z1_transfer_cfg.py` overlays the curated `z1_transfer` AMP clip list + a `lin_vel_x` curriculum (final max 3.5 m/s); `walk_z1_transfer_vx6_cfg.py` is the high-speed variant; `walk_z1_omni_run_cfg.py` is the omni-run variant (bidirectional `vx`, lateral `vy`, yaw-rate commands, no forward curriculum). `walk_cfg.py` is kept as the Z1 base **but the `walk` task itself is intentionally not registered** — do not re-register it.
- **Z2**: `z2_walk_cfg.py` is a **standalone copy** (no inheritance) binding `Z2_CFG` + `Z2_URDF_JOINT_NAMES`, its own reward/gait/domain-rand, and `algorithm.class_name="AMPPPO"` with symmetry data-augmentation + mirror loss.

Each `*AgentCfg` sets `runner_class_name="AmpOnPolicyRunner"`; `train.py` resolves it with `eval(agent_cfg.runner_class_name)` against names imported from `rsl_rl.runners` — so the string must stay importable in the script namespace.

### `DreameEnv` — the shared runtime (`envs/dreame/dreame_env.py`)
Builds an IsaacLab `InteractiveScene` (robot articulation + contact sensor + optional height scanner), a command generator, a reward manager, and the AMP display loader. On `step(actions)` it maps policy output to `urdf_joint_ids`; observations come from `compute_current_observations()` plus a history buffer; AMP observations come from `get_amp_obs_for_expert_trans()`. **Joint order in cfg `robot.urdf_joint_names` must match the asset's URDF joint order** — Z1 uses `DreameEnv.URDF_JOINT_NAMES`, Z2 uses `Z2_URDF_JOINT_NAMES`. Reward functions live in `legged_lab/mdp/rewards.py`.

### Vendored AMP RL stack (`rsl_rl/`)
`AmpOnPolicyRunner` (`rsl_rl/runners/amp_on_policy_runner.py`) reads `amp_motion_files` from the agent cfg, preloads expert transitions (`amp_num_preload_transitions`), and runs `AMPPPO` (`rsl_rl/algorithms/amp_ppo.py`) with a motion-style **discriminator** (`rsl_rl/modules/discriminator.py`). Reward = task reward blended with AMP style reward via `amp_task_reward_lerp` (and an optional `amp_reward_coef` curriculum). `rsl_rl/modules/normalizer.py` is the empirical running normalizer. AMP expert samples come from the curated `.txt` clips; policy samples come from rollouts.

### AMP motion data is `.txt` = JSON (Unity/AMP motion format)
`datasets/motion_amp_expert/{z1_transfer,z2}/*.txt` are **JSON objects** with keys like `LoopMode`, `FrameDuration`, `EnableCycleOffsetPosition/Rotation`, `MotionWeight`, `AmpJointPosSize`, `AmpEndEffectorPosSize`, followed by per-frame arrays. `rsl_rl/utils/motion_loader.py` (`AMPLoader`) parses them with `json`. **This is the key difference from the mjlab siblings, which use `.npz`.** `datasets/motion_visualization/` holds separate reference clips for the `amp_motion_files_display` visualization, distinct from the training expert clips. Motion-prep scripts (`prepare_z1_transfer_amp_from_pkl.py`, `pkl_to_npz_z2.py`, `gmr_data_conversion.py`, `expand_amp_expert_add_head.py`, `trim_pkl_motion.py`) convert raw `.pkl` capture into these AMP `.txt`.

## Conventions and gotchas

- **Scope discipline (from `AGENTS.md`).** Keep only `walk_z1_transfer`, `walk_z1_transfer_vx6`, `walk_z1_omni_run`, `z2_walk` registered in `legged_lab/envs/__init__.py`. Do **not** reintroduce the old `run`, `walk_with_sensor`, `run_with_sensor`, `z1_12dof_walk` tasks, the `AAAtmp/` scratch tree, ad-hoc checkpoints, MuJoCo sim2sim outputs, or local logs.
- **`--device` must be written to both env and agent cfg.** `train.py`/`play.py` copy AppLauncher's `--device` (e.g. `cuda:4`) into *both* `env_cfg.device` and `agent_cfg.device`. This is a deliberate fix — non-`cuda:0` training/play breaks if env and policy tensors land on different devices. Keep that code path when refactoring.
- **Z2 loads AMP motion via `glob`** (`sorted(glob.glob(".../motion_amp_expert/z2/*.txt"))`); Z1 uses **explicit file lists**. Consequence: in the Z2 dir, stray `*.txt` files get trained on (the `.pre_redump.bak` files are *not* picked up because they're `.bak` — never rename a bad clip back to `.txt`). Adding/removing a Z1 clip requires editing the explicit list in `walk_z1_transfer_cfg.py`.
- **Per-robot AMP obs sizes are hand-set.** `rsl_rl/utils/motion_loader.py` hardcodes `JOINT_POS_SIZE`/`JOINT_VEL_SIZE`/`END_EFFECTOR_POS_SIZE` (currently 23 / 23 / 12). These must agree with the motion file's `AmpJointPosSize`/`AmpEndEffectorPosSize` and the robot's DoF. (Note: the shipped Z1 `.txt` declares `AmpJointPosSize: 25` while the loader uses 23 — verify the exact slicing before changing robots, DoF count, or motion sets, since a mismatch silently corrupts the discriminator input.)
- **Checkpoints vs policies.** `model_*.pt` = full training state (actor + critic + optimizer + discriminator + AMP normalizer + iter) — used for `--resume` and policy export. `play.py` writes `exported/policy.pt` (TorchScript actor + normalizer, deploy/inference) and `exported/policy.onnx` (external deploy). When pulling artifacts back, pick best-by-reward, not numerically-latest; the old `AAAtmp/Z1/checkpoints_from_a100/` filenames (`_best_so_far_`, `_latest_`, `_manual`) record the selection rationale.
- **Dynamics / checkpoint-transfer sensitivity.** As in the mjlab siblings, do not change actuator/PD gains, action scales, contact behavior, or reward definitions mid training-run-series — checkpoints stop transferring.
- **Doc-sync contract (from `AGENTS.md`).** When code, cfg, data, scripts, or behavior change, run an "Understanding Sync" check and patch the smallest owning `repo-docs/` page that would otherwise mislead the next reader; record meaningful guide updates in `repo-docs/change-log.md` with verification. `repo-docs/walkthroughs/one-real-run.md` is the canonical behavior trace. The docs are in 简体中文 — match that when editing them.
- **Coding style.** Python, 4-space indent, 120-char lines. `snake_case` for files/functions/task names/datasets; `PascalCase` for cfg/env classes.
