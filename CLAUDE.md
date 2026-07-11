# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`magicbot_amp_isaaclab` is the **IsaacLab + LeggedLab AMP training package for Magicbot humanoids** — Z1 (23-DoF), Z2 (31-DoF), and XS (15-DoF). It was extracted from a larger, messier `AMP/` workspace. Five tasks are registered in `legged_lab/envs/__init__.py`:

- `walk_z1_transfer` — Z1 23-DoF, AMP + PPO, `lin_vel_x` command curriculum up to ~3.5 m/s.
- `walk_z1_transfer_vx6` — Z1 high-speed command variant (inherits the Z1 transfer cfg).
- `walk_z1_omni_run` — Z1 omni-run (bidirectional `vx`, lateral `vy`, yaw-rate; inherits the Z1 transfer cfg, no forward curriculum).
- `z2_walk` — Z2 31-DoF, standalone config (no inheritance from the Z1 walk cfg).
- `xs_run` — XS 15-DoF high-speed run, standalone config targeting 12 m/s (modeled after `z2_walk_cfg.py` + `walk_z1_omni_run_cfg.py`).

This is a **sibling, not a fork, of the `AMP_mjlab/` and `Z1_AMP_MJLAB/` projects** one level up. Those are **mjlab**-based; this one is **IsaacLab + LeggedLab** (`legged_lab/` package, `LeggedLab` 0.1.0). Do not conflate the stacks — they share neither env framework nor RL runner nor motion format (this repo uses AMP `.txt` = JSON; the mjlab siblings use `.npz`).

**Read `AGENTS.md` and `docs/README.md` first** — `docs/` (the renamed `repo-docs/`) is the authoritative architecture/migration/onboarding guide in 简体中文, and `AGENTS.md` sets hard scope + doc-sync rules and points back here. This file complements them; it does not replace them.

## Install

Use an existing **IsaacLab / IsaacSim** Python env (one that already boots Omniverse). Then install both editable packages, in order:

```bash
pip install -e .
cd rsl_rl && pip install -e .
```

**Do not replace the vendored `rsl_rl/` with upstream `rsl_rl`.** This copy carries the AMP runner (`AmpOnPolicyRunner`), `AMPPPO` algorithm, motion loader, discriminator, and empirical normalizer that the checkpoints depend on. `setup.py` lists `IsaacLab`, `pynput`, `pygame`, `mujoco==3.3.2`, `mujoco-python-viewer`, `matplotlib` as runtime deps.

The local Windows box is for **editing + compile checks only**. Actual training runs happen on the remote A100 (env `isaaclab_232`); see the parent `humanoid-terrain-dynamics/CLAUDE.md` for GPU-server rules. `logs/`, `exported/`, `videos/` are gitignored — they live on the server.

## Common commands

All entry points live in `legged_lab/scripts/`. `train.py` / `play.py` use **plain argparse** (task name is `--task`), **not** mjlab's tyro/dotted-path CLI and **not** `isaaclab_tasks`' `--task`.

```bash
# Train (headless, tensorboard). Drop --num_envs to 8 for an import/runtime smoke test.
python legged_lab/scripts/train.py --task=walk_z1_transfer --headless --logger=tensorboard --num_envs=4096 --device cuda:0
python legged_lab/scripts/train.py --task=xs_run           --headless --logger=tensorboard --num_envs=4096 --device cuda:0
python legged_lab/scripts/train.py --task=z2_walk          --headless --logger=tensorboard --num_envs=64   --device cuda:0

# Minimal smoke (one learning iteration): add  --max_iterations=1 --num_envs=8
# Static compile check (no GPU/app needed):
python -m compileall -q legged_lab rsl_rl

# Play / export / record. Disables training randomization + curriculum,
# exports policy.pt + policy.onnx into the run's exported/ dir, optionally records video.
python legged_lab/scripts/play.py --task=walk_z1_transfer --num_envs=1 --headless --video --duration_s 12 --cmd_vx 3.5 --device cuda:0 --load_run 2026-07-07_22-19-04 --checkpoint model_8300.pt

# Opt-in seed task (not auto-registered): pass the seed's register module path.
python legged_lab/scripts/train.py --task=walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior --extra_task_register=legged_lab.envs.dreame.seeds.seed008_z1_omni_gravel_lateral_prior.register --headless --num_envs=4096 --device cuda:0
```

**CLI surface** — `train.py` adds `--task`, `--num_envs`, `--seed`, `--extra_task_register` (module path that registers experiment-specific tasks, e.g. a seed's `register` submodule). `legged_lab/utils/cli_args.py` adds `--max_iterations`, `--num_steps_per_env`, `--num_learning_epochs`, `--num_mini_batches`, `--experiment_name`, `--run_name`, `--resume`, `--load_run`, `--checkpoint`, `--logger {wandb,tensorboard,neptune}`, `--log_project_name`, `--distributed`. AppLauncher adds `--device` / `--headless` (and more). `play.py` adds fixed-command args `--cmd_vx/vy/wz`, `--duration_s`, `--video`, and diagnostics `--log_joint_tn` / `--log-pelvis-rp` / `--print-foot-force` (which write CSVs the `plot_*_from_csv.py` scripts consume). Note: `--resume` is `type=bool` — pass `--resume True`, it is not a store_true flag.

A successful training smoke prints `Learning iteration 0/1` with `Total timesteps: ...` and AMP/PPO metrics — that confirms AppLauncher boot, task registration, asset + motion loading, and runner init.

## Architecture

The pipeline is four layers; `docs/architecture.md` has the full Mermaid version and `docs/walkthroughs/one-real-run.md` traces one command end-to-end.

```
assets/dreame_lite/{dreame_z1, z2, xs}/  ──►  envs/dreame/*_cfg.py  ──►  DreameEnv  ──►  AmpOnPolicyRunner  ──►  logs/<exp>/<run>/model_*.pt
datasets/motion_amp_expert/{z1_transfer,z1_omni_run_seed*,z2,xs_run}/*.txt ─►  (AMP expert transitions)
                                                                              play.py ──► exported/{policy.pt,policy.onnx} + videos/
```

### Task registration is import-driven and uses a *custom* registry
`legged_lab/envs/__init__.py` calls `task_registry.register(name, DreameEnv, env_cfg, agent_cfg)` for the five tasks above. The `task_registry` is **`legged_lab/utils/task_registry.py`'s own `TaskRegistry`**, *not* IsaacLab's `isaaclab_tasks` registry. Scripts trigger registration by `from legged_lab.envs import *` (see `train.py`/`play.py`); `--extra_task_register` then `importlib.import_module`s the seed module to add opt-in variants. **All tasks map to the same env class `DreameEnv`** — Z1 vs Z2 vs XS is purely a cfg swap.

### Config layering
- **Z1**: `walk_cfg.py` is the **base** (`DreameWalkFlatEnvCfg` / `DreameWalkAgentCfg`, plus `GaitCfg` / `LiteRewardCfg`); `walk_z1_transfer_cfg.py` overlays the curated `z1_transfer` AMP clip list + a `lin_vel_x` curriculum (final max 3.5 m/s); `walk_z1_transfer_vx6_cfg.py` is the high-speed variant; `walk_z1_omni_run_cfg.py` is the omni-run variant. `walk_cfg.py` is kept as the Z1 base **but the `walk` task itself is intentionally not registered** — do not re-register it.
- **Z2**: `z2_walk_cfg.py` is a **standalone copy** (no inheritance) binding `Z2_CFG` + `Z2_URDF_JOINT_NAMES`, its own reward/gait/domain-rand, and `algorithm.class_name="AMPPPO"` with symmetry data-augmentation + mirror loss.
- **XS**: `xs_run_cfg.py` is a **standalone copy** binding `XS_CFG` + `XS_URDF_JOINT_NAMES` (from `legged_lab/assets/dreame_lite/xs.py`), its own `XSRewardCfg` / `XSGaitCfg`, `lin_vel_x` curriculum to 12 m/s, AMPPPO + symmetry, `amp_reward_coef` curriculum 0.1→0.6. XS has no head link and uses `ankle_pitch_link` as the foot.

Each `*AgentCfg` sets `runner_class_name="AmpOnPolicyRunner"`; `train.py` resolves it with `eval(agent_cfg.runner_class_name)` against names imported from `rsl_rl.runners` — so the string must stay importable in the script namespace.

### `DreameEnv` — the shared runtime (`envs/dreame/dreame_env.py`)
Builds an IsaacLab `InteractiveScene` (robot articulation + contact sensor + optional height scanner), a command generator, a reward manager, and the AMP display loader. On `step(actions)` it maps policy output to `urdf_joint_ids`; observations come from `compute_current_observations()` plus a history buffer; AMP observations come from `get_amp_obs_for_expert_trans()`. **Joint order in cfg `robot.urdf_joint_names` must match the asset's URDF joint order** — Z1 uses `DreameEnv.URDF_JOINT_NAMES`, Z2 uses `Z2_URDF_JOINT_NAMES`, XS uses `XS_URDF_JOINT_NAMES`. Reward functions live in `legged_lab/mdp/rewards.py` (referenced as `legged_lab.mdp`).

### Vendored AMP RL stack (`rsl_rl/rsl_rl/`)
`AmpOnPolicyRunner` (`rsl_rl/rsl_rl/runners/amp_on_policy_runner.py`) reads `amp_motion_files` from the agent cfg, preloads expert transitions (`amp_num_preload_transitions`), and runs `AMPPPO` (`rsl_rl/rsl_rl/algorithms/amp_ppo.py`) with a motion-style **discriminator** (`rsl_rl/rsl_rl/modules/discriminator.py`). Reward = task reward blended with AMP style reward via `amp_task_reward_lerp` (and an `amp_reward_coef` curriculum). `rsl_rl/rsl_rl/modules/normalizer.py` is the empirical running normalizer. AMP expert samples come from the curated `.txt` clips; policy samples come from rollouts.

### AMP motion data is `.txt` = JSON (Unity/AMP motion format)
`datasets/motion_amp_expert/{z1_transfer,z1_omni_run_seed*,z2,xs_run}/*.txt` are **JSON objects** with keys like `LoopMode`, `FrameDuration`, `EnableCycleOffsetPosition/Rotation`, `MotionWeight`, `AmpJointPosSize`, `AmpEndEffectorPosSize`, followed by per-frame arrays. `rsl_rl/rsl_rl/utils/motion_loader.py` (`AMPLoader`) parses them with `json`. **This is the key difference from the mjlab siblings, which use `.npz`.** `datasets/motion_visualization/` mirrors the layout with separate reference clips for the `amp_motion_files_display` visualization, parsed by `motion_loader_for_display.py`.

### Motion-prep & retarget tooling (`legged_lab/scripts/`)
Raw capture is `.pkl`; these convert it into the AMP `.txt` clips above:
- `prepare_z1_transfer_amp_from_pkl.py`, `prepare_z2_amp_from_pkl.py`, `prepare_xs_amp_from_pkl.py` — per-robot PKL→AMP-`.txt`.
- `gmr_data_conversion.py`, `expand_amp_expert_add_head.py`, `trim_pkl_motion.py`, `pkl_to_npz_z2.py` — misc motion conversion.
- `z1/` — Z1 sim2sim + retarget: `sim2sim.py` (+ heavy `_sim2sim_core.py`) for MuJoCo playback of a trained policy; `bvh_to_amp_npz.py` for LAFAN1 BVH→AMP npz retarget (uses `legged_lab/scripts/configs/bvh_lafan1_to_z1_24dof.json`); `vis_npz_dataset_labeled.py` (+ `_npz_viewer_core.py`) to review NPZ clips. See `z1/README.md`.
- `z2/` — `retarget_lafan1_to_z2.py`, plus the shared `prepare_z2_amp_from_pkl.py`.
- `play_pkl_mujoco.py`, `play_video_recorder.py` — PKL playback / video recording helpers.

## Robots, checkpoints, and the sim2real stack

- **Assets** live in `legged_lab/assets/dreame_lite/`: `dreame_z1/` (Z1), `z2/` (Z2), `xs/` (XS), with Python cfg modules `dreame.py` / `z2.py` / `xs.py` binding each robot's `*_CFG` + `*_URDF_JOINT_NAMES`.
- **`magicbot-XS/`** is a sibling workspace holding the XS robot description (URDF + STL meshes + generated floating-base MJCF `mjcf/MagicBot_XS_floating.xml` via `build_floating_mjcf.py`) and a Tkinter/MuJoCo PKL clip browser (`vis_pkl_dataset_xs.py`). See `magicbot-XS/README.md`.
- **Checkpoints are gitignored by default**; `.gitignore` whitelists only three "ideal" best-by-reward policies (each with a `README.md` + `source_manifest.txt` recording the selection rationale): `checkpoints/walk_z1_omni_run_seed003_idle20_prior23/best_so_far_model_35700.pt`, `checkpoints/walk_z1_transfer/best_so_far_model_19100.pt`, `checkpoints/z2_walk/best_so_far_model_33400.pt`. When pulling artifacts back, pick best-by-reward, not numerically-latest.
- **Sim2real deploy stack is gitignored** (`AAAtmp/`, `deploy/`, `biped_lcm_types/`, `humanoid_lcm_latest/`, `humanoid_x11/`, `lite_humanoid_controller/`, `magicbot-z1_sdk/`) — these are local working copies of external SDKs / board tooling (RK3588/Jetson NX, `rbctrl` + `rl_ctrl_litehumanoid` + RKNN model), **not part of the training code**. `deploy/seed003_16800_policy87/` holds ONNX→RKNN conversion (`convert_onnx_to_rknn.py`) and board prep. Reference steps in `docs/sim2real/z1-realrobot-deploy-steps.md`.

## Seeds — opt-in experiment variants

Experimental reward/command variants per robot live under `legged_lab/envs/dreame/seeds/seedXXX_*/`. Each seed folder holds a `*_cfg.py` and a `register.py` that calls `task_registry.register(TASK_NAME, DreameEnv, ...)`; seeds are **not** auto-registered (the package `__init__.py` is just a docstring) — opt in via `--extra_task_register=legged_lab.envs.dreame.seeds.<seed>.register`. `seed001`/`seed002` were removed; current seeds span Z1 (003–005, 008), Z2 (006), XS (007). Per-body reward-weight comparisons live in `seeds/REWARD_COMPARE_{Z1,Z2,XS}.md`; see also `docs/references/task-seed-variants.md`.

## Conventions and gotchas

- **Scope discipline (from `AGENTS.md`).** Keep only `walk_z1_transfer`, `walk_z1_transfer_vx6`, `walk_z1_omni_run`, `z2_walk`, `xs_run` registered in `legged_lab/envs/__init__.py`; experiment variants go in `seeds/` via `--extra_task_register`, not the baseline registry. Do **not** reintroduce the old `run`, `walk_with_sensor`, `run_with_sensor`, `z1_12dof_walk` tasks, the `AAAtmp/` scratch tree, ad-hoc checkpoints, or local logs.
- **`--device` must be written to both env and agent cfg.** `train.py`/`play.py` copy AppLauncher's `--device` (e.g. `cuda:4`) into *both* `env_cfg.device` and `agent_cfg.device`. This is a deliberate fix — non-`cuda:0` training/play breaks if env and policy tensors land on different devices. Keep that code path when refactoring.
- **Z2 loads AMP motion via `glob`** (`sorted(glob.glob(".../motion_amp_expert/z2/*.txt"))`); Z1 and XS use **explicit file lists**. Consequence: in the Z2 dir, stray `*.txt` files get trained on (the `.pre_redump.bak` / `*.bak` files are *not* picked up because they're `.bak` — never rename a bad clip back to `.txt`). Adding/removing a Z1 or XS clip requires editing the explicit list in its `*_cfg.py`.
- **Per-robot AMP obs sizes are read from each motion file.** `rsl_rl/rsl_rl/utils/motion_loader.py` defaults `JOINT_POS_SIZE`/`JOINT_VEL_SIZE`/`END_EFFECTOR_POS_SIZE` to 23/23/12, but a classmethod overrides them from each motion JSON's `AmpJointPosSize`/`AmpEndEffectorPosSize` keys. So each robot's `.txt` clips must declare sizes matching their DoF (Z1=23, Z2=31, XS=15) — a mismatch silently corrupts the discriminator input. Verify the declared sizes before changing robots, DoF count, or motion sets. (The display loader `motion_loader_for_display.py` keeps a legacy `29` for `feed_forward_generator` slicing — do not confuse the two.)
- **Checkpoints vs policies.** `model_*.pt` = full training state (actor + critic + optimizer + discriminator + AMP normalizer + iter) — used for `--resume` and policy export. `play.py` writes `exported/policy.pt` (TorchScript actor + normalizer, deploy/inference) and `exported/policy.onnx` (external deploy).
- **Dynamics / checkpoint-transfer sensitivity.** Do not change actuator/PD gains, action scales, contact behavior, or reward definitions mid training-run-series — checkpoints stop transferring.
- **Doc-sync contract (from `AGENTS.md`).** When code, cfg, data, scripts, or behavior change, run an "Understanding Sync" check and patch the smallest owning `docs/` page that would otherwise mislead the next reader; record meaningful guide updates in `docs/change-log.md` with verification. `docs/walkthroughs/one-real-run.md` is the canonical behavior trace. The docs are in 简体中文 — match that when editing them. (Note: the guide was renamed `repo-docs/` → `docs/`; if you see stale `repo-docs/` references in older docs or `.gitignore`, treat `docs/` as current.)
- **Coding style.** Python, 4-space indent, 120-char lines. `snake_case` for files/functions/task names/datasets; `PascalCase` for cfg/env classes.
