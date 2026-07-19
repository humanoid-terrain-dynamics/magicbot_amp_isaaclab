# Seed004d Sim2Sim GIFs

Policy:

```text
checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt
```

Render setup:

- Script: `legged_lab/scripts/z1/sim2sim.py`
- Terrain: `gravel`
- Terrain level: `5`
- Duration: `8s`
- Source render: 50 FPS MP4
- GIF export: 12.5 FPS
- Auto-reset enabled; all four renders completed with `resets=0` and `fell=False`.

| Command | GIF |
| --- | --- |
| `vx=2.5` | `seed004d_vx2p5.gif` |
| `vy=-0.4` | `seed004d_vyneg0p4.gif` |
| `wz=1.0` | `seed004d_wz1p0.gif` |
| `vx=2.0, wz=-1.5` | `seed004d_vx2p0_wzneg1p5.gif` |
