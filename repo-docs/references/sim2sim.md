# MuJoCo Sim2Sim Layout

The clean IsaacLab skeleton keeps sim2sim entries separated by robot:

| robot | entry | default checkpoint dir | default MJCF |
| --- | --- | --- | --- |
| Z1 23-DoF | `legged_lab/scripts/z1/sim2sim.py` | `checkpoints/walk_z1_transfer_vx6/` | `legged_lab/assets/dreame_lite/dreame_z1/mjcf/MagicBotZ1_23dof_20260325.xml` |
| Z2 31-DoF | `legged_lab/scripts/z2/sim2sim.py` | `checkpoints/z2_walk/` | `legged_lab/assets/dreame_lite/z2/mjcf/MagicBotZ2_hosted.xml` |

Examples:

```bash
python legged_lab/scripts/z1/sim2sim.py --policy checkpoints/walk_z1_transfer_vx6/model_3200.pt --headless --smoke 200 --command 1.0 0 0
python legged_lab/scripts/z2/sim2sim.py --policy checkpoints/z2_walk/model_8100_best_reward_20260707.pt --headless --smoke 100 --command 1.0 0 0
```

The runner accepts either exported JIT policy files or raw `rsl_rl` checkpoints. It infers actor dimensions from the checkpoint and maps policy joints to MuJoCo joints by name.

Current local smoke results:

| robot | checkpoint | command | result |
| --- | --- | --- | --- |
| Z1 | `checkpoints/walk_z1_transfer_vx6/model_3200.pt` | `vx=1.0, vy=0.0, wz=0.0` | 6.0 s rollout, no fall, avg base velocity `[0.7279, -0.0732, -0.0031]` m/s |
| Z2 | `checkpoints/z2_walk/model_8100_best_reward_20260707.pt` | `vx=1.0, vy=0.0, wz=0.0` | 2.0 s smoke, no fall, avg base velocity `[0.7353, 0.0027, 0.0086]` m/s |

