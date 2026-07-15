# IsaacLab Architecture Overview

本文记录当前精简后的 IsaacLab AMP 训练闭环。默认注册任务只保留：

- `walk_z1_omni_run`
- `z2_walk`
- `xs_run`

实验 seed 仍放在 `legged_lab/envs/dreame/seeds/`，通过 `--extra_task_register` 显式注册。

## 总览

```mermaid
flowchart TB
    subgraph Data["数据与资产"]
        Z1A["Z1 assets<br/>assets/dreame_lite/dreame_z1"]
        Z2A["Z2 assets<br/>assets/dreame_lite/z2"]
        XSA["XS assets<br/>assets/dreame_lite/xs"]
        Z1M["Z1 omni AMP motion<br/>motion_amp_expert/z1_omni_run_seed*"]
        Z2M["Z2 AMP motion<br/>motion_amp_expert/z2"]
        XSM["XS AMP motion<br/>motion_amp_expert/xs_run"]
    end

    subgraph Env["任务配置"]
        REG["legged_lab/envs/__init__.py"]
        Z1CFG["walk_z1_omni_run_cfg.py<br/>DreameZ1OmniRunFlatEnvCfg"]
        Z2CFG["z2_walk_cfg.py<br/>DreameZ2WalkFlatEnvCfg"]
        XSCFG["xs_run_cfg.py<br/>DreameXSOmniRunFlatEnvCfg"]
        DENV["DreameEnv"]
    end

    subgraph Train["训练"]
        TRAIN["legged_lab/scripts/train.py"]
        RUNNER["AmpOnPolicyRunner<br/>AMPPPO + discriminator"]
        OUT["logs/<experiment>/<run>/<br/>params/*.yaml + model_*.pt"]
    end

    subgraph Play["播放/导出"]
        PLAYPY["legged_lab/scripts/play.py"]
        POLICY["exported/policy.pt<br/>exported/policy.onnx"]
        SIM2SIM["scripts/z1|z2/sim2sim.py"]
    end

    Z1A --> Z1CFG
    Z2A --> Z2CFG
    XSA --> XSCFG
    Z1M --> RUNNER
    Z2M --> RUNNER
    XSM --> RUNNER
    REG --> Z1CFG --> DENV
    REG --> Z2CFG --> DENV
    REG --> XSCFG --> DENV
    DENV --> TRAIN --> RUNNER --> OUT --> PLAYPY --> POLICY --> SIM2SIM
```

## Z1 配置关系

`walk_z1_omni_run_cfg.py` 现在直接继承 Z1 base：

```text
DreameWalkFlatEnvCfg / DreameWalkAgentCfg
  -> DreameZ1OmniRunFlatEnvCfg / DreameZ1OmniRunAgentCfg
      -> Seed003Z1OmniIdle20Prior23*Cfg
          -> future Z1 omni seeds
```

后续 Z1 omni seed 直接继承 seed003，不再 `seed004 -> seed005 -> seed008` 链式套娃。seed004/005/008 已扁平化为直接继承 seed003，并在各自文件中显式写出 gravel、AMP/PPO、reward/curriculum delta。

## 任务差异

| task | robot | source cfg | AMP motion | notes |
| --- | --- | --- | --- | --- |
| `walk_z1_omni_run` | Z1 23-DoF | `walk_z1_omni_run_cfg.py` | `z1_omni_run_seed1` | Z1 全向 `vx/vy/wz` baseline |
| `z2_walk` | Z2 31-DoF | `z2_walk_cfg.py` | `z2/*.txt` | Z2 独立配置 |
| `xs_run` | XS 15-DoF | `xs_run_cfg.py` | `xs_run/*.txt` | XS 独立配置 |

## 输出

训练输出写入：

```text
logs/<experiment_name>/<timestamp>[_run_name]/
  params/env.yaml
  params/agent.yaml
  model_*.pt
```

`model_*.pt` 是完整训练 checkpoint；`play.py` 会导出部署/推理用的 `policy.pt` 和 `policy.onnx`。
