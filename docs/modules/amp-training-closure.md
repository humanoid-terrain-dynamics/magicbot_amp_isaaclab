# AMP 训练闭包

一次 AMP 训练需要三类内容同时对齐：

- 机器人资产：给 IsaacLab 创建 articulation。
- task/env cfg：决定 observation、reward、command、terrain、domain randomization。
- `rsl_rl` AMP runner：读取 expert motion，训练 discriminator，并把 AMP style reward 混入 task reward。

## 当前路径

Z1 omni baseline：

```text
walk_z1_omni_run_cfg.py
  -> amp_motion_files = datasets/motion_amp_expert/z1_omni_run_seed1/*.txt
  -> runner_class_name = "AmpOnPolicyRunner"
```

Z1 seeds：

```text
seed003_omni_idle20_prior23
  -> datasets/motion_amp_expert/z1_omni_run_seed3_idleboost/*.txt
```

Z2 / XS：

```text
z2_walk_cfg.py -> datasets/motion_amp_expert/z2/*.txt
xs_run_cfg.py -> datasets/motion_amp_expert/xs_run/*.txt
```

`DreameEnv.get_amp_obs_for_expert_trans()` 生成 policy motion 与 expert motion 都要使用的 AMP observation。`rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` 再创建 `AMPLoader`、`Discriminator` 和 `Normalizer`。

不要把 vendored `rsl_rl` 换成未修改的上游包；当前 checkpoint 依赖这里的 AMP runner、discriminator 和 AMP normalizer 字段。
