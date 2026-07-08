# Z1 Sim2Sim

Entry point:

```bash
python legged_lab/scripts/z1/sim2sim.py --policy checkpoints/walk_z1_transfer_vx6/model_3200.pt --command 1.0 0 0
```

Defaults:

- Robot/task family: `walk_z1_transfer`, `walk_z1_transfer_vx6`
- Checkpoint search dir: `checkpoints/walk_z1_transfer_vx6`
- MuJoCo XML: `legged_lab/assets/dreame_lite/dreame_z1/mjcf/MagicBotZ1_23dof_20260325.xml`

