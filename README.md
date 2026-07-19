# MagicBot AMP IsaacLab

This is the clean Z1/Z2/XS IsaacLab AMP training package extracted from the larger `AMP/` workspace. It keeps only the pieces needed to train and play the current IsaacLab tasks:

- `walk_z1_omni_run`
- `z2_walk`
- `xs_run`

The detailed migration guide lives in `docs/`. For a framework diagram of the IsaacLab training loop (data -> env -> runner -> play/export), see [`docs/architecture.md`](docs/architecture.md). Start with [`docs/README.md`](docs/README.md), then read [`docs/walkthroughs/one-real-run.md`](docs/walkthroughs/one-real-run.md) for the full training path.

## Install

Use an IsaacLab / IsaacSim Python environment, then install both editable packages:

```bash
pip install -e .
cd rsl_rl && pip install -e .
```

Do not replace the vendored `rsl_rl/` with upstream `rsl_rl`; this copy contains the AMP runner, motion loader, discriminator, and normalizer used by the checkpoints.

## Train

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=4096 --device cuda:0
python legged_lab/scripts/train.py --task=z2_walk --headless --logger=tensorboard --num_envs=64 --device cuda:0
python legged_lab/scripts/train.py --task=xs_run --headless --logger=tensorboard --num_envs=4096 --device cuda:0
```

For a quick import/runtime smoke test, lower `--num_envs` to `8` and add `--max_iterations=1`.

## Play And Export

```bash
python legged_lab/scripts/play.py --task=walk_z1_omni_run --num_envs=1 --headless --video --duration_s 12 --cmd_vx 2.0 --cmd_vy 0.0 --cmd_wz 0.0 --load_run <run> --checkpoint <model.pt>
```

`play.py` loads a checkpoint from `logs/<experiment>/<run>/`, disables training randomization, exports `policy.pt` and `policy.onnx`, and can record a video under the run's `exported/` directory.

## Z1 Sim2Sim Base

Use seed004d as the current Z1 gravel sim2sim base model:

```bash
python legged_lab/scripts/z1/sim2sim.py \
  --policy checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt \
  --command 2.0 0.0 0.0 \
  --terrain gravel --terrain-level 5
```

This checkpoint was selected from the A100 `seed004d` run and won 5/6 local blind random-velocity gravel + push trials against seed003c.

## Kept Scope

This repo keeps Z1/Z2/XS IsaacLab assets, AMP motion data, shared environment code, reward/terrain/sensor utilities, sim2sim helpers, and the vendored AMP `rsl_rl`. It intentionally excludes the old `AAAtmp/`, broad historical tasks, generated logs, exported ad hoc policies, and MuJoCo scratch artifacts from the source workspace.

## Seeds

Experimental reward/command variants per robot body live under `legged_lab/envs/dreame/seeds/` and are **not** registered by default (opt-in via `--extra_task_register`). Each `seedXXX_*` is one training experiment; `seed001`/`seed002` were removed.

| Seed | Body | Summary |
|---|---|---|
| `seed003_omni_idle20_prior23` | Z1 (23-DoF) | omni-run + ~20% idle reset (adds a stand-still branch) + AMP prior 2.3. **Best Z1 so far** — zero-command stands still, vx/wz track well; only gap is vy. Best ckpt `model_35700`. |
| `seed004_omni_gravel` | Z1 | omni-run on gravel, **no idle** — weaker than seed003 (poor vy, zero-command jitter). |
| `seed005_omni_gravel_penalty_on_vel_err` | Z1 | gravel + velocity-error penalty variant. |
| `seed006_z2_highspeed_yawidle` | Z2 (31-DoF) | high-speed (vx up to 3.5) + idle20; adds cmd-error-l2 terms to fix base `z2_walk` arc-walk / lateral drift at vx≥2.0. |
| `seed008_z1_omni_gravel_lateral_prior` | Z1 | gravel omni-run with additional lateral-prior AMP clips; opt-in ablation for `vy` behavior. |
| `seed012_xs_stand20` | XS (15-DoF) | standing-ratio ablation: 20% standing envs + weighted idle-standing AMP prior, run curriculum capped at 8 m/s, TienKung AMP/PPO blend. |
| `seed013_xs_stand10` | XS (15-DoF) | standing-ratio ablation: same recipe as seed012 with 10% standing envs / AMP prior. |

Per-body reward-weight comparisons (full tables + deltas vs baseline) live next to the seeds:

- [`REWARD_COMPARE_Z1.md`](legged_lab/envs/dreame/seeds/REWARD_COMPARE_Z1.md) — seed003/004/005 vs `DreameZ1OmniRunRewardCfg`
- [`REWARD_COMPARE_Z2.md`](legged_lab/envs/dreame/seeds/REWARD_COMPARE_Z2.md) — seed006 vs base `z2_walk`
- [`REWARD_COMPARE_XS.md`](legged_lab/envs/dreame/seeds/REWARD_COMPARE_XS.md) — seed012/013 / base `XSRewardCfg`

See also [`docs/references/task-seed-variants.md`](docs/references/task-seed-variants.md).
