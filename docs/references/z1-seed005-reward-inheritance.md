# Z1 seed005 reward inheritance flow

这页说明 `walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err` 的 reward cfg 为什么是继承式组合，而不是一份独立的平铺 reward 表。

## 核心概念

这里的 inheritance 是 Python class inheritance：子类自动拥有父类里声明的 reward term；如果子类声明同名字段，就覆盖父类字段；如果声明新字段，就追加到最终 reward cfg。

因此 seed005 的实际 reward 不是只看 `Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg`，而是按下面顺序合成：

```text
LiteRewardCfg
  -> DreameZ1OmniRunRewardCfg
  -> Seed004Z1OmniGravelRewardCfg
  -> Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg
```

![Z1 seed005 reward inheritance](z1-seed005-reward-inheritance.svg)

## Mermaid source

```mermaid
flowchart TD
    A["LiteRewardCfg<br/>Z1 base reward terms"] --> B["DreameZ1OmniRunRewardCfg<br/>omni-run overrides/additions"]
    B --> C["Seed004Z1OmniGravelRewardCfg<br/>gravel + zero-command stability additions"]
    C --> D["Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg<br/>velocity-error pressure experiment"]

    A1["Inherited examples:<br/>lin_vel_z_l2 = -0.03<br/>joint_default_when_still = -0.5<br/>undesired_contacts = -3.0<br/>feet_y_distance = -1.0<br/>feet_force = -0.0001"] -. inherited by .-> A

    B1["Overrides/adds:<br/>track_lin_vel_xy_exp = +4.0<br/>track_ang_vel_z_exp = +3.5<br/>lin_vel_x_cmd_error_l2 = -1.0<br/>lin_vel_y_cmd_error_l2 = -2.0<br/>ang_vel_z_cmd_error_l2 = -1.5<br/>ang_vel_xy_l2 = -0.6<br/>feet_slide = -0.5<br/>body_orientation_l2 = -2.5"] -. changes .-> B

    C1["Adds:<br/>stand_still_lin_vel_l2 = -4.0<br/>stand_still_ang_vel_l2 = -2.0<br/>also switches env to gravel terrain"] -. adds .-> C

    D1["Keeps initial cmd-error weights,<br/>changes curriculum targets:<br/>lin_vel_x_cmd_error_l2 -> -1.5<br/>lin_vel_y_cmd_error_l2 -> -3.0<br/>ang_vel_z_cmd_error_l2 -> -2.5"] -. changes .-> D
```

## 为什么 reward cfg 用继承

seed005 是一个 focused experiment：它想测试“更强速度误差惩罚”是否改善 gravel 上的 command tracking。继承 seed004 可以让其它 reward、AMP prior、gravel terrain、zero-command stability penalty 保持不变，只改速度误差压力。

这让实验含义更清楚：

| 层级 | 作用 |
| --- | --- |
| `LiteRewardCfg` | 提供 Z1 共享的基础姿态、接触、脚部和动作平滑 reward |
| `DreameZ1OmniRunRewardCfg` | 把速度/yaw tracking 改成 omni-run 需要的权重和函数 |
| `Seed004Z1OmniGravelRewardCfg` | 增加零命令站稳惩罚，并配合 gravel env |
| `Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg` | 只加强 command velocity-error curriculum target |

源码入口：

- `legged_lab/envs/dreame/walk_cfg.py`
- `legged_lab/envs/dreame/walk_z1_omni_run_cfg.py`
- `legged_lab/envs/dreame/seeds/seed004_omni_gravel/z1_omni_gravel_cfg.py`
- `legged_lab/envs/dreame/seeds/seed005_omni_gravel_penalty_on_vel_err/z1_omni_gravel_penalty_on_vel_err_cfg.py`
