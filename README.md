# MagicBot AMP IsaacLab

This is the clean Z1 IsaacLab AMP training package extracted from the larger `AMP/` workspace. It keeps only the pieces needed to train, play, and evaluate the current Z1 task:

- `walk_z1_omni_run`

The detailed migration guide lives in `docs/`. For a framework diagram of the IsaacLab training loop (data -> env -> runner -> play/export), see [`docs/architecture.md`](docs/architecture.md). Start with [`docs/README.md`](docs/README.md), then read [`docs/walkthroughs/one-real-run.md`](docs/walkthroughs/one-real-run.md) for the full training path.

## Install

Use an IsaacLab / IsaacSim Python environment, then install both editable packages:

```bash
pip install -e .
cd rsl_rl && pip install -e .
```

Do not replace the vendored `rsl_rl/` with upstream `rsl_rl`; this copy contains the AMP runner, motion loader, discriminator, and normalizer used by the checkpoints.

## Newton Setup In China

This repo is the Z1 training package, not the upstream IsaacLab `develop` tree that carries the new Newton backend. Keep this repo unchanged for the baseline task, and create a separate Newton-only IsaacLab workspace next to it.

Validated path on A100 on **July 20, 2026**:

```bash
cd /data/pan-hh/isaac
git clone --branch develop --depth 1 https://github.com/isaac-sim/IsaacLab.git IsaacLab-newton-only
source /opt/miniconda3/etc/profile.d/conda.sh
conda create -y -p /data/pan-hh/isaac/IsaacLab-newton-only/env_newton python=3.12
conda activate /data/pan-hh/isaac/IsaacLab-newton-only/env_newton
cd /data/pan-hh/isaac/IsaacLab-newton-only
export PATH=/home/pan-hh/.local/bin:/usr/local/bin:/usr/bin:/bin:/opt/miniconda3/bin
export UV_LINK_MODE=copy
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export UV_HTTP_TIMEOUT=120
export UV_HTTP_RETRIES=8
./isaaclab.sh -i "newton,rl[rsl-rl]"
```

Notes:

- No HTTP proxy was required on the validated A100 setup; the practical speedup came from using the Tsinghua PyPI mirror through `UV_DEFAULT_INDEX`.
- Keep IsaacLab's own NVIDIA / PyTorch indexes from `pyproject.toml`; do not replace them with a single mirror URL.
- If the environment is named `env_newton` instead of `env_isaaclab`, you **must** `conda activate` it before calling `./isaaclab.sh`. Otherwise the wrapper falls back to `python3`.

Minimal Newton smoke after install:

```bash
cd /data/pan-hh/isaac/IsaacLab-newton-only
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate /data/pan-hh/isaac/IsaacLab-newton-only/env_newton
export CUDA_VISIBLE_DEVICES=3
./isaaclab.sh train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 16 --max_iterations 10 physics=newton_mjwarp
```

This smoke was validated successfully on **July 20, 2026** and produced real IsaacLab Newton training iterations plus `model_0.pt` / `model_9.pt` in:

```bash
/data/pan-hh/isaac/IsaacLab-newton-only/logs/rsl_rl/cartpole_direct/
```

Use this Newton-only workspace as the branch for the future trampoline port. Do not mix it into the current baseline Z1 training tree.

## Train

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=4096 --device cuda:0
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

Seed004d sim2sim performance GIFs:

| Command | Demo |
| --- | --- |
| `vx=2.5` | ![seed004d vx 2.5](checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/demo_gifs/seed004d_vx2p5.gif) |
| `vy=-0.4` | ![seed004d vy -0.4](checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/demo_gifs/seed004d_vyneg0p4.gif) |
| `wz=1.0` | ![seed004d wz 1.0](checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/demo_gifs/seed004d_wz1p0.gif) |
| `vx=2.0, wz=-1.5` | ![seed004d vx 2.0 wz -1.5](checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/demo_gifs/seed004d_vx2p0_wzneg1p5.gif) |

## Kept Scope

This repo keeps Z1 IsaacLab assets, AMP motion data, shared environment code, reward/terrain utilities, Z1 sim2sim helpers, and the vendored AMP `rsl_rl`. It intentionally excludes non-Z1 robot packages, external SDKs, generated logs, exported ad hoc policies, and MuJoCo scratch artifacts from the source workspace.

## Seeds

Experimental Z1 reward/command variants live under `legged_lab/envs/dreame/seeds/` and are **not** registered by default (opt-in via `--extra_task_register`). Each `seedXXX_*` is one training experiment; `seed001`/`seed002` were removed.

| Seed | Body | Summary |
|---|---|---|
| `seed003_omni_idle20_prior23` | Z1 (23-DoF) | omni-run + ~20% idle reset (adds a stand-still branch) + AMP prior 2.3. **Best Z1 so far** — zero-command stands still, vx/wz track well; only gap is vy. Best ckpt `model_35700`. |
| `seed003c` | Z1 (23-DoF) | flat continuation with anti-shuffle gait-contact and swing-clearance rewards. |
| `seed004c` | Z1 (23-DoF) | gravel-terrain continuation of seed003c. |
| `seed004d` | Z1 (23-DoF) | current sim2sim base model: gravel + better vx/vy tracking; best ckpt `model_11300`. |
| `seed015_omni_wide_y_highturn_stance_mb3` | Z1 (23-DoF) | wide lateral command and high-turn stance experiment. |

### Seed inheritance

![Z1 seed inheritance](docs/references/z1_seed_inheritance.svg)

`seed004d` subclasses `Seed003` directly — its `inherit_c` name is conceptual, not a Python parent. `seed004g` = `seed004e` ∪ `seed004f`.

Z1 reward-weight comparisons live next to the seeds:

- [`REWARD_COMPARE_Z1.md`](legged_lab/envs/dreame/seeds/REWARD_COMPARE_Z1.md) — retained Z1 seeds vs `DreameZ1OmniRunRewardCfg`

See also [`docs/references/task-seed-variants.md`](docs/references/task-seed-variants.md).
