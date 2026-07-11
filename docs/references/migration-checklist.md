# Z1/Z2/XS IsaacLab 迁移清单

这是查表材料。还没理解训练链路时，先读 [一次训练 walkthrough](../walkthroughs/one-real-run.md)。

## 必须保留

| 类别 | 路径 |
| --- | --- |
| Python 包入口 | `setup.py`, `legged_lab/__init__.py` |
| 训练/播放入口 | `legged_lab/scripts/train.py`, `legged_lab/scripts/play.py`, `legged_lab/scripts/play_video_recorder.py` |
| 任务注册 | `legged_lab/envs/__init__.py`, `legged_lab/utils/task_registry.py`, `legged_lab/utils/cli_args.py` |
| 共享环境 | `legged_lab/envs/dreame/dreame_env.py`, `legged_lab/envs/base/base_config.py`, `legged_lab/envs/base/base_env_config.py`, `legged_lab/envs/base/base_env.py` |
| Z1 cfg | `legged_lab/envs/dreame/walk_cfg.py`, `walk_z1_transfer_cfg.py`, `walk_z1_transfer_vx6_cfg.py`, `walk_z1_omni_run_cfg.py` |
| Z2 cfg | `legged_lab/envs/dreame/z2_walk_cfg.py` |
| XS cfg | `legged_lab/envs/dreame/xs_run_cfg.py` |
| reward/event | `legged_lab/mdp/__init__.py`, `rewards.py`, `events_extra.py` |
| terrain/ray caster | `legged_lab/terrains/` |
| collision filters | `legged_lab/utils/z1_collision_filters.py`, `legged_lab/utils/z2_collision_filters.py` |
| scene helper | `legged_lab/utils/env_utils/scene.py` |
| Z1 asset | `legged_lab/assets/__init__.py`, `legged_lab/assets/dreame_lite/__init__.py`, `dreame.py`, `dreame_z1/` |
| Z2 asset | `legged_lab/assets/dreame_lite/z2.py`, `z2/` |
| XS asset | `legged_lab/assets/dreame_lite/xs.py`, `xs/`；非接触地形碰撞由 `legged_lab/utils/xs_collision_filters.py` 过滤 |
| AMP motion | `legged_lab/envs/dreame/datasets/motion_amp_expert/z1_transfer/`, `motion_amp_expert/z1_omni_run_seed1/`, `motion_amp_expert/z2/`, `motion_amp_expert/xs_run/` |
| display motion | `legged_lab/envs/dreame/datasets/motion_visualization/z1_transfer/`, `motion_visualization/z1_omni_run_seed1/`, root 下 `walk_z2.txt`, `run_z2.txt`, `motion_visualization/xs_run/` |
| 本地 RL 库 | 整个 `rsl_rl/`，尤其 `AmpOnPolicyRunner`, `AMPLoader`, `AMPLoaderDisplay`, `Discriminator`, `Normalizer` |

## 建议保留但可后置

| 类别 | 路径 | 用途 |
| --- | --- | --- |
| 诊断图 | `legged_lab/scripts/plot_joint_tn_from_csv.py`, `plot_pelvis_rp_from_csv.py` | `play.py --log_joint_tn` / `--log-pelvis-rp` |
| Z2 motion 转换 | `gmr_data_conversion.py`, `pkl_to_npz_z2.py`, `expand_amp_expert_add_head.py` | 重新生成 Z2 AMP 数据时用 |
| Z1 transfer 数据准备 | `prepare_z1_transfer_amp_from_pkl.py` | 从 pkl 重新生成 `z1_transfer` txt |
| MuJoCo 播放 | `sim2sim.py`, `sim2sim_z2.py`, `_sim2sim_core.py`, `host_z2_mujoco.py` | 只在需要 sim2sim 验证时带走 |

## 可以从干净骨架删除

| 路径/内容 | 原因 |
| --- | --- |
| `AAAtmp/` | 本地实验、checkpoint、视频和迁移笔记，不是训练源码闭包 |
| `Exported_policy/` | 旧导出策略，可按需另存，不是训练必需 |
| `_tmp_*`, `tmp_magicbotz2_export.xml`, `MUJOCO_LOG.TXT` | 临时渲染/导出产物 |
| `legged_lab/envs/dreame/run_cfg.py`, `run_with_sensor_cfg.py`, `walk_with_sensor_cfg.py` | 当前目标不训练这些任务 |
| `legged_lab/envs/dreame/z1_12dof_walk_cfg.py` 和 `datasets/*/z1_12dof/` | 只有保留 12-DoF Z1 分支时才需要 |
| `legged_lab/assets/dreame_lite/dreame_z1_icepeak/` | 当前 `walk_z1_transfer` 不直接使用 |
| `docs/` | 项目媒体，不影响 IsaacLab 训练 |

## 迁移后必须改的地方

1. 精简 `legged_lab/envs/__init__.py`，只 import/register `walk_z1_transfer`、`walk_z1_transfer_vx6`、`walk_z1_omni_run`、`z2_walk`、`xs_run`。
2. 保持 `legged_lab/assets/__init__.py` 的 `ISAAC_ASSET_DIR` 指向新 repo 的 `legged_lab/assets`。
3. 确认 `motion_amp_expert/z1_transfer/*.txt`、`motion_amp_expert/z1_omni_run_seed1/*.txt`、`motion_amp_expert/z2/*.txt` 和 `motion_amp_expert/xs_run/*.txt` 仍能被 cfg 找到。
4. 安装顺序保持：

```bash
pip install -e .
cd rsl_rl && pip install -e .
```

5. 先跑最小 smoke test：

```bash
python legged_lab/scripts/train.py --task=walk_z1_transfer --headless --logger=tensorboard --num_envs=8
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=8
python legged_lab/scripts/train.py --task=z2_walk --headless --logger=tensorboard --num_envs=8
python legged_lab/scripts/train.py --task=xs_run --headless --logger=tensorboard --num_envs=8
```

`walk_z1_omni_run` supports CLI-only update-size overrides for faster reward iteration:

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=1024 --num-steps-per-env=16 --num-learning-epochs=3 --num-mini-batches=2
```

证据状态：除特别标注外，本页基于当前源码和文件列表确认。
