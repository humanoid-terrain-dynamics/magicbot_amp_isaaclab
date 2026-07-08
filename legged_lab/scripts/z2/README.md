# Z2 Sim2Sim

Entry point:

```bash
python legged_lab/scripts/z2/sim2sim.py --policy checkpoints/z2_walk/model_8100_best_reward_20260707.pt --command 1.0 0 0
```

Defaults:

- Robot/task family: `z2_walk`
- Checkpoint search dir: `checkpoints/z2_walk`
- MuJoCo XML: `legged_lab/assets/dreame_lite/z2/mjcf/MagicBotZ2_hosted.xml`
