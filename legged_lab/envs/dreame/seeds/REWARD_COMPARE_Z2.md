# Z2 Reward 横向比对（base z2_walk vs seed006）

仅比较 **Z2 本体（31-DoF）**，**不跨本体**。Z2 在 `seeds/` 下只有 seed006 一个 seed，故与基线 `z2_walk`（`Z2LiteRewardCfg`）对比 —— seed006 的 docstring 也是这么定位的（针对 `z2_walk` best ckpt model_30900 在 vx≥2.0 时的 arc-walk / 侧向漂移、跟踪掉到 ~80%）。
继承链：`Z2LiteRewardCfg`（`z2_walk_cfg.py`，base）→ `Seed006Z2HighspeedYawidleRewardCfg`。

## 1. 共享基线（两者相同，继承自 `Z2LiteRewardCfg`）

| reward 项 | weight | 说明 |
|---|---|---|
| track_lin_vel_xy_exp | +2.0 | std 0.5 |
| track_ang_vel_z_exp | +1.5 | std 0.5 |
| lin_vel_z_l2 | -0.03 | |
| ang_vel_xy_l2 | -0.03 | waist_pitch |
| flat_orientation_l2 | -0.03 | waist_pitch |
| joint_default_when_still | -0.01 | |
| head_joint_zero | -1.0 | 头部归零（Z2 独有）|
| undesired_contacts | -3.0 | |
| feet_y_distance | -0.5 | |
| stride_length_symmetry | -0.8 | |
| feet_slide | -0.1 | |
| feet_force | -3e-3 | |
| feet_height_from_ground | +0.5 | |
| dof_pos_limits | -10.0 | |
| energy | -1e-4 | |
| action_rate_l2 | -0.01 | |
| termination_penalty | -200.0 | |
| gait_feet_frc_perio | +0.5 | |
| gait_feet_spd_perio | +0.5 | |
| gait_feet_frc_support_perio | +0.3 | |
| torque_limit_excess | -0.02 | |

## 2. seed006 相对 base 的 delta

| reward 项 | base z2_walk | seed006 highspeed_yawidle |
|---|---|---|
| lin_vel_x_cmd_error_l2 | — | **-1.0**（max_err 3.0）→ 课程 -1.5 |
| lin_vel_y_cmd_error_l2 | — | **-2.0**（max_err 2.0）→ 课程 **-3.0**（侧向权重更大，专治 arc-walk）|
| ang_vel_z_cmd_error_l2 | — | **-1.5**（max_err 2.0）→ 课程 -2.5 |

> base Z2 **完全没有** cmd_error_l2 项，只有 heading PD（指令侧软约束），仍出现 arc-walk；seed006 在**奖励侧**补上三项，侧向的 initial 权重和课程目标都调到最重。
> seed006 **没动** `track_lin_vel_xy_exp` / `track_ang_vel_z_exp`（仍是 base 的 2.0 / 1.5），只加误差惩罚。

## 3. 非 reward 差异

| | base z2_walk | seed006 |
|---|---|---|
| 命令范围 vx | -1.0..2.5 | **-1.0..3.5**（提速上限）|
| 命令范围 vy | -0.7..0.7 | **-0.5..0.5**（收窄侧向）|
| rel_standing_envs | 0.15 | **0.20**（对齐 Z1 seed003 idle20）|
| heading_command | True | True（保留 base heading PD）|
| enable_lin_vel_x_curriculum | base | False（直暴露高速；`lin_vel_x_final_max=3.5`）|
| AMP clips | base glob | **显式 17 条**（5 walk + 5 run + 2 sprint + 4 turn + 1 idle），sprint 片段与 Z1 seed003 对齐 |
