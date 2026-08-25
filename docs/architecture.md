# IsaacLab 架构概览

本文记录当前 Z1-only IsaacLab AMP 训练闭环。默认 registry 只注册：

- `walk_z1_omni_run`

实验 seed 放在 `legged_lab/envs/dreame/seeds/`，通过 `--extra_task_register` 显式注册。

## 总览

```mermaid
flowchart TB
    subgraph Data["数据与资产"]
        Z1A["Z1 assets<br/>assets/dreame_lite/dreame_z1"]
        Z1M["Z1 AMP motion<br/>motion_amp_expert/z1_omni_run_seed*"]
    end

    subgraph Env["任务配置"]
        REG["legged_lab/envs/__init__.py"]
        Z1CFG["walk_z1_omni_run_cfg.py"]
        DENV["DreameEnv"]
    end

    subgraph Train["训练"]
        TRAIN["legged_lab/scripts/train.py"]
        RUNNER["AmpOnPolicyRunner<br/>AMPPPO + discriminator"]
        OUT["logs/<experiment>/<run>/<br/>params/*.yaml + model_*.pt"]
    end

    subgraph Play["播放 / 导出 / sim2sim"]
        PLAYPY["legged_lab/scripts/play.py"]
        POLICY["exported/policy.pt<br/>exported/policy.onnx"]
        SIM2SIM["legged_lab/scripts/z1/sim2sim.py"]
    end

    Z1A --> Z1CFG
    Z1M --> RUNNER
    REG --> Z1CFG --> DENV
    DENV --> TRAIN --> RUNNER --> OUT --> PLAYPY --> POLICY --> SIM2SIM
```

## Z1 配置关系

```text
DreameWalkFlatEnvCfg / DreameWalkAgentCfg
  -> DreameZ1OmniRunFlatEnvCfg / DreameZ1OmniRunAgentCfg
      -> seed003 / seed003c / seed004c / seed004d / seed015 opt-in variants
```

`walk_cfg.py` 是 Z1 base，但 `walk` task 本身不注册。默认 registry 只保留
`walk_z1_omni_run`；所有 seed 都必须通过 `--extra_task_register` 显式导入。

## 输出

训练输出写入：

```text
logs/<experiment_name>/<timestamp>[_run_name]/
  params/env.yaml
  params/agent.yaml
  model_*.pt
```

`model_*.pt` 是完整训练 checkpoint；`play.py` 可导出部署推理用的 `policy.pt` 和
`policy.onnx`。当前推荐 Z1 sim2sim base 为：

```text
checkpoints/walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking/best_so_far_model_11300.pt
```
