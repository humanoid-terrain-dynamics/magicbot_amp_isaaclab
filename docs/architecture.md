# IsaacLab Architecture Overview

本文用与用户提供的 MJLab architecture 文档相同的视角，整理当前
`magicbot_amp_isaaclab` 工作区的框架。这里的主线不是 MuJoCo/MJLab 的
BVH -> NPZ -> ONNX 键盘宿主链路，而是一套干净的 IsaacLab AMP 训练骨架：
`legged_lab` 提供 task、cfg、资产、motion data 和 train/play 脚本，`rsl_rl`
提供本地 AMP runner、motion loader 和 discriminator。

---

## 1. 整体架构：IsaacLab 训练闭环

```mermaid
flowchart TB
    subgraph Data["① 数据与资产层 - legged_lab/assets + datasets"]
        direction TB
        Z1A["Z1 资产<br/>dreame_lite/dreame_z1<br/>USD / URDF / MJCF / meshes"]
        Z2A["Z2 资产<br/>dreame_lite/z2<br/>URDF / MJCF / meshes"]
        XSA["XS 资产<br/>dreame_lite/xs<br/>URDF / meshes / terrain collision filter"]
        Z1M["Z1 AMP motion<br/>motion_amp_expert/z1_transfer/*.txt<br/>motion_amp_expert/z1_omni_run_seed1/*.txt"]
        Z2M["Z2 AMP motion<br/>motion_amp_expert/z2/*.txt"]
        XSM["XS AMP motion<br/>motion_amp_expert/xs_run/*.txt"]
        VIZ["可视化 motion<br/>motion_visualization/"]
    end

    subgraph Env["② IsaacLab 任务层 - legged_lab/envs"]
        direction TB
        REG["envs/__init__.py<br/>只注册 5 个 task"]
        CFG1["walk_z1_transfer<br/>walk_z1_transfer_cfg.py"]
        CFG1V["walk_z1_transfer_vx6<br/>walk_z1_transfer_vx6_cfg.py"]
        CFG1O["walk_z1_omni_run<br/>walk_z1_omni_run_cfg.py"]
        CFG2["z2_walk<br/>z2_walk_cfg.py"]
        CFGX["xs_run<br/>xs_run_cfg.py"]
        DENV["DreameEnv<br/>InteractiveScene + robot + sensors + rewards + AMP obs"]

        REG --> CFG1
        REG --> CFG1V
        REG --> CFG1O
        REG --> CFG2
        REG --> CFGX
        CFG1 --> DENV
        CFG1V --> DENV
        CFG1O --> DENV
        CFG2 --> DENV
        CFGX --> DENV
    end

    subgraph Train["③ 训练层 - scripts/train.py + rsl_rl"]
        direction TB
        TRAIN["train.py<br/>AppLauncher + task_registry"]
        RUNNER["AmpOnPolicyRunner<br/>rollout + AMP_PPO + discriminator"]
        OUT["logs/&lt;experiment&gt;/&lt;timestamp&gt;/<br/>params/env.yaml<br/>params/agent.yaml<br/>model_*.pt"]
    end

    subgraph Deploy["④ 播放与导出层 - scripts/play.py + scripts/{z1,z2}/sim2sim.py"]
        direction TB
        PLAY["play.py<br/>加载同一 task cfg + checkpoint"]
        POLICY["exported/policy.pt<br/>exported/policy.onnx"]
        VIDEO["可选 video 输出"]
        SIM2SIM["sim2sim.py (z1/z2)<br/>MuJoCo 回放 exported policy"]
    end

    Z1A --> CFG1
    Z1A --> CFG1V
    Z1A --> CFG1O
    Z2A --> CFG2
    XSA --> CFGX
    Z1M --> RUNNER
    Z2M --> RUNNER
    XSM --> RUNNER
    VIZ --> DENV
    DENV --> TRAIN
    TRAIN --> RUNNER --> OUT
    OUT --> PLAY --> POLICY
    PLAY --> VIDEO
    POLICY --> SIM2SIM
```

读这张图时要抓住一个差异：MJLab 文档里的 upstream motion 生成和 downstream
MuJoCo 键盘宿主不属于这个干净目录。当前目录只保留 IsaacLab 训练、播放、导出
所需的闭环；motion `.txt` 文件被当作已准备好的输入。

---

## 2. 任务注册与资产装配

`train.py` 不直接知道 Z1、Z2 或 XS 的细节。它先启动 IsaacLab `AppLauncher`，再通过
`task_registry.get_cfgs(args_cli.task)` 和 `task_registry.get_task_class(...)`
取得环境类和配置。当前注册入口在
[任务注册文件](../legged_lab/envs/__init__.py)，只应该出现这五个 baseline task。

```mermaid
flowchart LR
    subgraph CLI["命令入口"]
        CMD["python legged_lab/scripts/train.py<br/>--task=&lt;task&gt; --num_envs=N --device=cuda:X"]
        ARGS["cli_args.py<br/>覆盖 seed / logger / max_iterations / resume"]
    end

    subgraph Registry["任务注册表"]
        R["task_registry"]
        T1["walk_z1_transfer"]
        T1V["walk_z1_transfer_vx6"]
        T1O["walk_z1_omni_run"]
        T2["z2_walk"]
        TX["xs_run"]
    end

    subgraph Config["配置装配"]
        C1["DreameZ1TransferWalkFlatEnvCfg<br/>DreameZ1TransferWalkAgentCfg"]
        C1V["DreameZ1TransferVx6WalkFlatEnvCfg<br/>DreameZ1TransferVx6WalkAgentCfg"]
        C1O["DreameZ1OmniRunFlatEnvCfg<br/>DreameZ1OmniRunAgentCfg"]
        C2["DreameZ2WalkFlatEnvCfg<br/>DreameZ2WalkAgentCfg"]
        CX["DreameXSOmniRunFlatEnvCfg<br/>DreameXSRunAgentCfg"]
    end

    subgraph Runtime["运行时"]
        ENV["DreameEnv"]
        SCENE["InteractiveScene<br/>robot + contact sensor + height scanner"]
        AMP["AMPLoaderDisplay + AMP obs"]
        REW["RewardManager + curriculum + reset checks"]
        RSL["AmpOnPolicyRunner"]
    end

    CMD --> ARGS --> R
    R --> T1 --> C1 --> ENV
    R --> T1V --> C1V --> ENV
    R --> T1O --> C1O --> ENV
    R --> T2 --> C2 --> ENV
    R --> TX --> CX --> ENV
    ENV --> SCENE
    ENV --> AMP
    ENV --> REW
    ENV --> RSL
```

Z1 transfer 配置继承自 `walk_cfg.py`，并在
[Z1 transfer 配置](../legged_lab/envs/dreame/walk_z1_transfer_cfg.py) 中换成
`z1_transfer` 的 AMP motion 和实验名。`walk_z1_transfer_vx6` 是高速命令范围的
变体。`walk_z1_omni_run` 在
[Z1 omni-run 配置](../legged_lab/envs/dreame/walk_z1_omni_run_cfg.py) 中继承同一套
Z1 基础，但切到 `z1_omni_run_seed1` motion 和全向命令范围。Z2 使用独立的
[Z2 配置](../legged_lab/envs/dreame/z2_walk_cfg.py)，绑定 `Z2_CFG` 和
`Z2_URDF_JOINT_NAMES`。XS 使用独立的
[XS 配置](../legged_lab/envs/dreame/xs_run_cfg.py)，绑定 `XS_CFG` 和
`XS_URDF_JOINT_NAMES`。

这些 task 的区分不在 env class，它们都进入 `DreameEnv`；区分度在 cfg 绑定的机器人、
命令空间、AMP motion、reward/termination 契约和实验输出名。

| task | 它训练什么 | 和其它 task 的核心区别 | 主要源码 |
| --- | --- | --- | --- |
| `walk_z1_transfer` | Z1 23-DoF transfer 走/跑策略 | 使用 Z1 资产和 `z1_transfer` expert clips；前向速度从 `0.5..2.8 m/s` 采样，并通过 curriculum 逐步推到 `3.5 m/s`；横向和 yaw 命令很窄，`heading_command=False` | [Z1 transfer 配置](../legged_lab/envs/dreame/walk_z1_transfer_cfg.py) |
| `walk_z1_transfer_vx6` | 同一套 Z1 transfer 任务的高速目标版本 | 继承 `walk_z1_transfer` 的机器人、motion、reward 和初始命令范围，只把 `lin_vel_x_final_max` 从 `3.5` 提到 `6.0`，并换实验名为 `walk_z1_transfer_vx6` | [Z1 vx6 配置](../legged_lab/envs/dreame/walk_z1_transfer_vx6_cfg.py) |
| `walk_z1_omni_run` | Z1 23-DoF 全向跑/走策略 | 继承 Z1 transfer 基础，但使用 MJLab `omni_run/seed1` 的 11 条 expert/display txt；命令范围为 `lin_vel_x=(-1.0, 3.0)`, `lin_vel_y=(-0.5, 0.5)`, `ang_vel_z=(-1.5, 1.5)`，关闭前向速度 curriculum；支持 CLI 覆盖 `num_steps_per_env`、`num_learning_epochs` 和 `num_mini_batches` 做快速 reward iteration | [Z1 omni-run 配置](../legged_lab/envs/dreame/walk_z1_omni_run_cfg.py) |
| `z2_walk` | Z2 31-DoF walk 策略 | 使用 Z2 资产、`Z2_URDF_JOINT_NAMES` 和 `z2` expert clips；命令空间包含倒退、侧向和转向，`heading_command=True`；reward/termination 针对 Z2 的 waist、head、wrist、gait 和 torque limits 单独定义 | [Z2 配置](../legged_lab/envs/dreame/z2_walk_cfg.py) |
| `xs_run` | XS 15-DoF high-speed run 策略 | 使用 XS 资产、`XS_URDF_JOINT_NAMES` 和 `xs_run` expert clips；URDF 保留所有 link collision 以保证 IsaacLab 导入完整 15-DoF articulation，再由 `xs_collision_filters.py` 在 `sim.reset()` 前过滤非接触 link 对地形的碰撞 | [XS 配置](../legged_lab/envs/dreame/xs_run_cfg.py) |

---

## 3. 机器人与 AMP motion 契约对比

| 维度 | Z1 transfer / omni-run | Z2 walk | XS run |
| --- | --- | --- | --- |
| task | `walk_z1_transfer`, `walk_z1_transfer_vx6`, `walk_z1_omni_run` | `z2_walk` | `xs_run` |
| env class | `DreameEnv` | `DreameEnv` | `DreameEnv` |
| robot cfg | `DREAMELITE_CFG` | `Z2_CFG` | `XS_CFG` |
| 主要配置文件 | `walk_cfg.py`, `walk_z1_transfer_cfg.py`, `walk_z1_transfer_vx6_cfg.py`, `walk_z1_omni_run_cfg.py` | `z2_walk_cfg.py` | `xs_run_cfg.py` |
| 资产目录 | `legged_lab/assets/dreame_lite/dreame_z1/` | `legged_lab/assets/dreame_lite/z2/` | `legged_lab/assets/dreame_lite/xs/` |
| 关节名来源 | 默认使用 `DreameEnv.URDF_JOINT_NAMES` | `Z2_URDF_JOINT_NAMES` | `XS_URDF_JOINT_NAMES` |
| AMP expert | `datasets/motion_amp_expert/z1_transfer/*.txt`, `datasets/motion_amp_expert/z1_omni_run_seed1/*.txt` | `datasets/motion_amp_expert/z2/*.txt` | `datasets/motion_amp_expert/xs_run/*.txt` |
| 可视化 motion | `legged_lab/envs/dreame/datasets/motion_visualization/z1_transfer/*.txt`, `motion_visualization/z1_omni_run_seed1/*.txt` | `legged_lab/envs/dreame/datasets/motion_visualization/walk_z2.txt`, `run_z2.txt` | `motion_visualization/xs_run/*.txt` |
| runner | `AmpOnPolicyRunner` | `AmpOnPolicyRunner` | `AmpOnPolicyRunner` |
| symmetry | 无 | `legged_lab/envs/dreame/symmetry.py`（Z2 `symmetry_cfg` 镜像数据增强 + mirror loss；`stride_length_symmetry` reward） | `legged_lab/envs/dreame/symmetry.py`（XS mirror loss） |
| 实验目录 | `logs/walk_z1_transfer/`, `logs/walk_z1_transfer_vx6/`, `logs/walk_z1_omni_run/` | `logs/z2_walk/` | `logs/xs_run/` |

Z1/Z2/XS 共享同一个 `DreameEnv`，但 cfg 会改变机器人资产、body 名、joint 名、
reward 权重、命令范围和 AMP motion。`DreameEnv` 在运行时把策略输出映射到
`urdf_joint_ids`，再把当前机器人状态拼成 policy observation 和 AMP observation。
本地 `rsl_rl` 的
[AMP runner](../rsl_rl/rsl_rl/runners/amp_on_policy_runner.py) 会读取 agent cfg 里的
`amp_motion_files`，预加载 expert transition，并用
[discriminator](../rsl_rl/rsl_rl/modules/discriminator.py) 给 AMP 奖励。

---

## 4. 命令流：安装 -> 训练 -> 播放/导出 -> 验证

```mermaid
flowchart TB
    INS["pip install -e .<br/>cd rsl_rl && pip install -e ."]:::install

    INS --> TR1["python legged_lab/scripts/train.py<br/>--task=walk_z1_transfer<br/>--headless --logger=tensorboard --num_envs=8"]
    INS --> TR1O["python legged_lab/scripts/train.py<br/>--task=walk_z1_omni_run<br/>--headless --logger=tensorboard --num_envs=8"]
    INS --> TR2["python legged_lab/scripts/train.py<br/>--task=z2_walk<br/>--headless --logger=tensorboard --num_envs=8"]
    INS --> TRX["python legged_lab/scripts/train.py<br/>--task=xs_run<br/>--headless --logger=tensorboard --num_envs=8"]

    TR1 --> LOG1["logs/walk_z1_transfer/&lt;run&gt;/<br/>params/*.yaml + model_*.pt"]
    TR1O --> LOG1O["logs/walk_z1_omni_run/&lt;run&gt;/<br/>params/*.yaml + model_*.pt"]
    TR2 --> LOG2["logs/z2_walk/&lt;run&gt;/<br/>params/*.yaml + model_*.pt"]
    TRX --> LOGX["logs/xs_run/&lt;run&gt;/<br/>params/*.yaml + model_*.pt"]

    LOG1 --> PLAY["python legged_lab/scripts/play.py<br/>--task=&lt;task&gt; --load_run &lt;run&gt;<br/>--checkpoint &lt;model.pt&gt; --headless --video"]
    LOG1O --> PLAY
    LOG2 --> PLAY
    LOGX --> PLAY
    PLAY --> EXP["exported/policy.pt<br/>exported/policy.onnx<br/>videos/"]
    EXP --> SIM2SIM["scripts/z1/sim2sim.py · scripts/z2/sim2sim.py<br/>MuJoCo 回放验证（见 references/sim2sim.md）"]

    INS -. 静态验证 .-> C1["python -m compileall -q legged_lab rsl_rl"]
    TR1 -. smoke .-> S1["--max_iterations=1<br/>Learning iteration 0/1"]
    TR2 -. smoke .-> S2["--max_iterations=1<br/>Learning iteration 0/1"]
    TRX -. smoke .-> SX["--max_iterations=1<br/>Learning iteration 0/1"]

    classDef install fill:#d4edda,stroke:#28a745;
```

在 A100 上的实际 smoke 结果已经验证过：`walk_z1_transfer` 和 `z2_walk` 都能在
`isaaclab_232` 环境里跑到 `Learning iteration 0/1`，并打印 `Total timesteps: 192`
和 AMP/PPO 指标。这个结果证明当前骨架至少能完成 IsaacSim headless 启动、task
注册、资产加载、motion 加载、runner 初始化和一次学习迭代。

---

## 5. 关键要点速览

| 层级 | 目录/文件 | 输入 | 输出 |
| --- | --- | --- | --- |
| 资产层 | `legged_lab/assets/dreame_lite/` | Z1/Z2/XS USD、URDF、MJCF、mesh；XS 非接触地形碰撞过滤 | IsaacLab articulation cfg |
| motion 层 | `legged_lab/envs/dreame/datasets/` | 已转换好的 AMP `.txt` | expert transition、可视化参考 motion |
| task 层 | `legged_lab/envs/__init__.py` | task name | env cfg、agent cfg、`DreameEnv` |
| env 层 | `legged_lab/envs/dreame/dreame_env.py` | cfg、action、scene state | observation、reward、reset、AMP obs |
| RL 层 | `rsl_rl/rsl_rl/runners/amp_on_policy_runner.py` | rollout + expert transition | `model_*.pt`、logger 指标 |
| runtime 层 | `legged_lab/scripts/train.py`, `play.py` | CLI args、checkpoint | logs、exported policy、video |
| env 扩展 | `legged_lab/envs/dreame/symmetry.py` | Z2/XS 关节状态 | 镜像数据增强 + mirror loss（Z2/XS） |
| seed variant | `legged_lab/envs/dreame/seeds/seed003_omni_idle20_prior23/` | baseline cfg + 实验覆盖 | 可选注册 task（`--extra_task_register`） |
| sim2sim | `legged_lab/scripts/z1/sim2sim.py`, `z2/sim2sim.py` | exported policy | MuJoCo 回放验证 |

维护时最容易踩错的是 task 范围。这个目录是干净 Z1/Z2/XS IsaacLab AMP 训练包，只应保留
`walk_z1_transfer`、`walk_z1_transfer_vx6`、`walk_z1_omni_run`、`z2_walk`、`xs_run`。旧的 `run`、
`walk_with_sensor`、`run_with_sensor`、`z1_12dof_walk` 以及旧工作区的临时日志、
渲染文件、ad hoc checkpoint 不应该重新进入这个骨架。

## 6. 实验性 seed variant（仅 seed003 入库）

baseline task 之外，`legged_lab/envs/dreame/seeds/` 下存放可选的实验性 seed variant。它们
**不在** `envs/__init__.py` 默认注册，必须通过 CLI `--extra_task_register` 显式注册：

```bash
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed003_omni_idle20_prior23.register \
  --task=walk_z1_omni_run_seed003_idle20_prior23 --seed=3 \
  --headless --logger=tensorboard --num_envs=8
```

`seeds/__init__.py` 是空文件（仅文档字符串），不会自动导入任何 seed。当前保留情况：

| seed | task | 基于 | 状态 |
| --- | --- | --- | --- |
| `seed003_omni_idle20_prior23` | `walk_z1_omni_run_seed003_idle20_prior23` | Z1 omni-run `rel_standing_envs=0.20` + idle prior `3/13≈23%` | 保留，使用专用 motion 目录 `datasets/motion_amp_expert/z1_omni_run_seed3_idleboost/` 与 `datasets/motion_visualization/z1_omni_run_seed3_idleboost/` |

完整的 seed 命名规则、对比和运行命令见 [任务与 seed variant 矩阵](references/task-seed-variants.md)。

证据状态：除特别标注外，本页基于当前源码、目录内容、2026-07-08 A100 smoke 运行结果，以及
2026-07-09 的 seed 范围（仅 seed003，seed001/002 已移除）确认。
