# AMP 训练闭包

一次 Z1 AMP 训练需要三类内容同时对齐：

- Z1 机器人资产：给 IsaacLab 创建 articulation。
- task/env cfg：决定 observation、reward、command、terrain、domain randomization。
- `rsl_rl` AMP runner：读取 Z1 expert motion，训练 discriminator，并把 AMP style reward 混入 task reward。

## 当前路径

Z1 omni baseline：

```text
walk_z1_omni_run_cfg.py
  -> amp_motion_files = datasets/motion_amp_expert/z1_omni_run_seed1/*.txt
  -> runner_class_name = "AmpOnPolicyRunner"
```

Z1 seed004d sim2sim base：

```text
checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt
```

`DreameEnv.get_amp_obs_for_expert_trans()` 生成 policy motion 与 expert motion 共用的 AMP observation。
`rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` 创建 `AMPLoader`、`Discriminator` 和 `Normalizer`。

不要把 vendored `rsl_rl` 换成未修改的上游包；当前 checkpoint 依赖这里的 AMP runner、
discriminator 和 AMP normalizer 字段。
