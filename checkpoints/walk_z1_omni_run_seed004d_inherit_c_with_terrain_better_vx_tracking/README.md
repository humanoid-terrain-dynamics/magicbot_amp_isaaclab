# Z1 Seed004d Sim2Sim Base

Recommended Z1 sim2sim base checkpoint:

```text
checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt
```

This checkpoint is from the A100 run
`2026-07-19_03-52-39_real_4096_overwrite_seed004d_20260719_035157`.

Selection notes:

- TensorBoard `Train/mean_reward` best saved checkpoint: `model_11300.pt`.
- Local blind random-velocity gravel sim2sim batch: seed004d won 5 of 6 trials against seed003c.
- Use this checkpoint as the default Z1 gravel sim2sim base model.
- Performance GIFs for `vx=2.5`, `vy=-0.4`, `wz=1.0`, and `vx=2.0, wz=-1.5` are in
  `demo_gifs/`.

Example:

```bash
python legged_lab/scripts/z1/sim2sim.py \
  --policy checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt \
  --command 2.0 0.0 0.0 \
  --terrain gravel --terrain-level 5
```
