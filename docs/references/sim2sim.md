# Sim2Sim

当前 Z1 sim2sim 默认面向 Z1 omni / seed checkpoint。

| robot | entry | default checkpoint dir | XML |
| --- | --- | --- | --- |
| Z1 23-DoF | `legged_lab/scripts/z1/sim2sim.py` | `checkpoints/walk_z1_omni_run_seed003_idle20_prior23/` | `assets/dreame_lite/dreame_z1/mjcf/MagicBotZ1_23dof_20260325.xml` |
| Z2 31-DoF | `legged_lab/scripts/z2/sim2sim.py` | `checkpoints/z2_walk/` | Z2 MJCF |

## Z1 smoke

```bash
python legged_lab/scripts/z1/sim2sim.py \
  --policy checkpoints/walk_z1_omni_run_seed003_idle20_prior23/best_so_far_model_35700.pt \
  --headless --smoke 200 --command 1.0 0 0
```

## 零命令站稳检查

```bash
python legged_lab/scripts/z1/sim2sim.py \
  --policy checkpoints/walk_z1_omni_run_seed003_idle20_prior23/best_so_far_model_35700.pt \
  --command 2.0 0.0 0.0 \
  --zero-command-after 4.0
```

`--zero-command-after` 到达指定仿真时间后只把 command 改为 `0 0 0`，不 reset pose、velocity、action history 或 gait phase。

## Gravel

```bash
python legged_lab/scripts/z1/sim2sim.py \
  --policy checkpoints/walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err/best_so_far_model_36100.pt \
  --command 2.0 0.0 0.0 \
  --terrain gravel --terrain-level 5 \
  --generate-terrain
```

`--generate-terrain` 会生成本地 MuJoCo heightfield 资产到 `outputs/sim2sim_terrain/mjlab_gravel/`。
