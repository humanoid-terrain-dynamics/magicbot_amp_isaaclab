# AMP 训练闭包

## Plain model

迁移 Z1/Z2 训练时，最容易漏掉的不是 `train.py`，而是 AMP 闭包。一次训练需要三类东西同时对齐：机器人资产给 IsaacLab 创建 articulation，task cfg 决定 observation/reward/command，`rsl_rl` 的 AMP runner 读取 expert motion 并训练 discriminator。三者任何一个顺序或维度错了，环境可能能启动，但 checkpoint 无法复现原来的行为。

## Code model

源码里这个闭包从 `runner_class_name = "AmpOnPolicyRunner"` 开始。Z1 transfer 在 `walk_z1_transfer_cfg.py` 指向 `motion_amp_expert/z1_transfer/`，Z2 在 `z2_walk_cfg.py` 指向 `motion_amp_expert/z2/`。`DreameEnv.get_amp_obs_for_expert_trans()` 生成 policy motion 与 expert motion 都要使用的 AMP observation。`rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` 再创建 `AMPLoader`、`Discriminator` 和 `Normalizer`。

迁移时不要把 `rsl_rl` 换成未修改的上游包。当前 checkpoint 里包含 `discriminator_state_dict` 和 `amp_normalizer`，本地读取也确认了这些字段存在。

最小检查方式是直接确认 checkpoint 字段：

```python
import torch

ckpt = torch.load("model_8300_best_so_far_20260708_manual.pt", map_location="cpu", weights_only=False)
print(ckpt.keys())
# dict_keys(['model_state_dict', 'optimizer_state_dict', 'discriminator_state_dict', 'amp_normalizer', 'iter', 'infos'])
```

## Read next

训练时这个闭包怎样被调用，读 [一次训练 walkthrough](../walkthroughs/one-real-run.md)。精确复制哪些路径，查 [迁移清单](../references/migration-checklist.md)。

证据状态：除特别标注外，本页基于当前源码和本地 checkpoint 字段检查确认。
