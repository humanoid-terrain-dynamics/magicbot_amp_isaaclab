# 迁移清单

当前 clean scope 只保留 Z1 omni baseline 和 Z1 opt-in seeds。

## 必需源码

| area | files |
| --- | --- |
| registry | `legged_lab/envs/__init__.py` |
| Z1 base + omni | `legged_lab/envs/dreame/walk_cfg.py`, `walk_z1_omni_run_cfg.py` |
| Z1 seeds | `legged_lab/envs/dreame/seeds/seed003_*`, `seed004c`, `seed004d_*`, `seed015_*` |
| runtime | `legged_lab/scripts/train.py`, `play.py`, `legged_lab/envs/dreame/dreame_env.py` |
| sim2sim | `legged_lab/scripts/z1/sim2sim.py`, `legged_lab/scripts/z1/_sim2sim_core.py` |
| RL | vendored `rsl_rl/` |

## 必需数据

| data | path |
| --- | --- |
| Z1 omni expert/display | `datasets/motion_amp_expert/z1_omni_run_seed*`, `datasets/motion_visualization/z1_omni_run_seed*` |

## Smoke

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=8 --max_iterations=1
python -m compileall -q legged_lab rsl_rl
```
