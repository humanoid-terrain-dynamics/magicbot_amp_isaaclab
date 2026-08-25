# Z1 Sim2Sim

当前 upstream 只支持 Z1 sim2sim：

| robot | entry | checkpoint dir | model |
| --- | --- | --- | --- |
| Z1 23-DoF | `legged_lab/scripts/z1/sim2sim.py` | `checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/` | Z1 MJCF |

推荐 base checkpoint：

```text
checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt
```

示例：

```bash
python legged_lab/scripts/z1/sim2sim.py \
  --policy checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt \
  --command 2.0 0.0 0.0 \
  --terrain gravel --terrain-level 5
```
