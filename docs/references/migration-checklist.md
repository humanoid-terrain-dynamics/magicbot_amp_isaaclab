# 迁移清单

当前 clean scope 只保留 Z1 omni、Z2、XS 三条 baseline。

## 必需源码

| area | files |
| --- | --- |
| registry | `legged_lab/envs/__init__.py` |
| Z1 base + omni | `legged_lab/envs/dreame/walk_cfg.py`, `walk_z1_omni_run_cfg.py` |
| Z1 seeds | `legged_lab/envs/dreame/seeds/seed003_*`, `seed004_*`, `seed005_*`, `seed008_*` |
| Z2 | `legged_lab/envs/dreame/z2_walk_cfg.py`, `assets/dreame_lite/z2.py` |
| XS | `legged_lab/envs/dreame/xs_run_cfg.py`, `assets/dreame_lite/xs.py` |
| runtime | `legged_lab/scripts/train.py`, `play.py`, `legged_lab/envs/dreame/dreame_env.py` |
| RL | vendored `rsl_rl/` |

## 必需数据

| data | path |
| --- | --- |
| Z1 omni expert/display | `datasets/motion_amp_expert/z1_omni_run_seed*`, `datasets/motion_visualization/z1_omni_run_seed*` |
| Z2 expert/display | `datasets/motion_amp_expert/z2`, `datasets/motion_visualization/walk_z2.txt`, `run_z2.txt` |
| XS expert/display | `datasets/motion_amp_expert/xs_run`, `datasets/motion_visualization/xs_run` |

## smoke

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=8 --max_iterations=1
python legged_lab/scripts/train.py --task=z2_walk --headless --logger=tensorboard --num_envs=8 --max_iterations=1
python legged_lab/scripts/train.py --task=xs_run --headless --logger=tensorboard --num_envs=8 --max_iterations=1
```
