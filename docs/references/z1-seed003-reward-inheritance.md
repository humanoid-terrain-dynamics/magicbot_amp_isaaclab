# Z1 seed003 reward 继承关系

本文说明 `walk_z1_omni_run_seed003_idle20_prior23` 作为当前 Z1 omni 系列最早保留 seed 时，如何通过上级配置拿到实际 reward 结构。

## 一句话结论

`seed003` 自己不定义 reward。它继承 `DreameZ1OmniRunFlatEnvCfg`，而该父类设置了：

```python
reward = DreameZ1OmniRunRewardCfg()
```

所以 seed003 的实际 task reward 是：

```text
LiteRewardCfg 基础项
+ DreameZ1OmniRunRewardCfg 覆盖/新增的 omni-run 项
```

seed003 自己只改命令分布和 AMP prior：`rel_standing_envs=0.20`，并把 AMP motion 切到 `z1_omni_run_seed3_idleboost`，让 idle clip 采样占比约为 `3/13 ~= 23%`。

## 继承图

```mermaid
flowchart TD
    A["DreameWalkFlatEnvCfg<br/>legged_lab/envs/dreame/walk_cfg.py<br/>基础 env: scene / robot / domain_rand<br/>reward = LiteRewardCfg()"]
    C["DreameZ1OmniRunFlatEnvCfg<br/>walk_z1_omni_run_cfg.py<br/>omni command / termination<br/>reward = DreameZ1OmniRunRewardCfg()"]
    D["Seed003Z1OmniIdle20Prior23EnvCfg<br/>seed003/z1_omni_idle20_prior23_cfg.py<br/>只改 commands + AMP display<br/>没有 reward = ..."]
    E["task_registry.register<br/>walk_z1_omni_run_seed003_idle20_prior23"]

    R1["LiteRewardCfg<br/>walk_cfg.py<br/>基础 reward terms"]
    R2["DreameZ1OmniRunRewardCfg<br/>walk_z1_omni_run_cfg.py<br/>继承 LiteRewardCfg<br/>覆盖/新增 omni-run reward terms"]

    A --> C --> D --> E
    R1 --> R2
    R2 -. "C.reward = DreameZ1OmniRunRewardCfg()" .-> C
    C -. "D 没有重设 reward，所以继承 C.reward" .-> D
```

## 源码定位

| 角色 | 文件 | 关键点 |
| --- | --- | --- |
| 基础 reward | `legged_lab/envs/dreame/walk_cfg.py` | `LiteRewardCfg` 定义基础 reward 项；`DreameWalkFlatEnvCfg.reward = LiteRewardCfg()` |
| omni-run reward | `legged_lab/envs/dreame/walk_z1_omni_run_cfg.py` | `DreameZ1OmniRunRewardCfg(LiteRewardCfg)` 覆盖/新增 omni-run tracking、cmd-error、姿态和足滑项 |
| omni-run env | `legged_lab/envs/dreame/walk_z1_omni_run_cfg.py` | `DreameZ1OmniRunFlatEnvCfg.reward = DreameZ1OmniRunRewardCfg()` |
| seed003 env | `legged_lab/envs/dreame/seeds/seed003_omni_idle20_prior23/z1_omni_idle20_prior23_cfg.py` | `Seed003Z1OmniIdle20Prior23EnvCfg(DreameZ1OmniRunFlatEnvCfg)`，没有 `reward = ...` |
| seed003 注册 | `legged_lab/envs/dreame/seeds/seed003_omni_idle20_prior23/register.py` | 注册 task 名 `walk_z1_omni_run_seed003_idle20_prior23` |

## seed003 实际形态

当前 seed003 的 env 继承自 `DreameZ1OmniRunFlatEnvCfg`，显式修改的是：

```python
commands = CommandsCfg(
    resampling_time_range=(6.0, 10.0),
    rel_standing_envs=0.20,
    rel_turn_in_place_envs=0.12,
    rel_heading_envs=0.0,
    heading_command=False,
    enable_lin_vel_x_curriculum=False,
    ranges=CommandRangesCfg(
        lin_vel_x=(-1.0, 3.0),
        lin_vel_y=(-0.5, 0.5),
        ang_vel_z=(-1.5, 1.5),
        heading=(-math.pi, math.pi),
    ),
)
amp_motion_files_display = [...]
```

当前 seed003 的 agent 继承自 `DreameZ1OmniRunAgentCfg`，显式修改的是：

```python
seed = 3
experiment_name = "walk_z1_omni_run_seed003_idle20_prior23"
amp_motion_files = [...]
```

它没有改变 terrain，因此训练地形继承 base 的 `terrain_type="plane"`；也没有新增 seed 专属 reward term。

## 和 env.yaml 的关系

源码继承链用于理解“配置从哪里来”；训练产物里的 `params/env.yaml` 是启动时实例化后的最终快照。

因此判断某个 checkpoint 的实际 reward 时：

1. 读源码继承链，理解设计意图。
2. 读该 run 的 `params/env.yaml`，确认实际生效的 reward term、weight、params 和 curriculum target。

如果两者冲突，以对应 run 保存的 `env.yaml` 为复现实验的事实来源。

## 后续 seed 设计建议

后续 Z1 omni 实验 seed 建议直接继承 seed003，而不是继续 `seed004 -> seed005 -> seed008` 这种链式继承：

```text
Seed003Z1OmniIdle20Prior23EnvCfg
  -> new_seed_gravel
  -> new_seed_wide_vy
  -> new_seed_feet_width
```

这样每个 seed 只表达自己相对 seed003 的 delta，避免多层嵌套导致实验语义难以追踪。
