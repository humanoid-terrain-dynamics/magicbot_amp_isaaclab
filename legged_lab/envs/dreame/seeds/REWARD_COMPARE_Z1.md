# Z1 Reward 横向比对（seed003 / seed004 / seed005）

仅比较 **Z1 本体（23-DoF）** omni-run 系列三个 seed，**不跨本体**。
继承链：`LiteRewardCfg`（`walk_cfg.py` 基类）→ `DreameZ1OmniRunRewardCfg`（omni 基线 = seed003 的 reward）→ seed004 → seed005。

## 1. 共享基线（三者完全相同，继承自 `DreameZ1OmniRunRewardCfg` / `LiteRewardCfg`）

| reward 项 | weight | 说明 |
|---|---|---|
| track_lin_vel_xy_exp | +4.0 | 线速度跟踪（yaw-frame，std 0.35）|
| track_ang_vel_z_exp | +3.5 | 偏航角速度跟踪（world，std 0.30）|
| lin_vel_x_cmd_error_l2 | -1.0 | 前向速度跟踪误差（max_err 3.0）|
| lin_vel_y_cmd_error_l2 | -2.0 | 侧向速度跟踪误差（max_err 2.0）|
| ang_vel_z_cmd_error_l2 | -1.5 | 偏航角速度跟踪误差（max_err 2.0）|
| ang_vel_xy_l2 | -0.6 | torso 身 roll/pitch 角速度 |
| feet_slide | -0.5 | 足底滑动 |
| body_orientation_l2 | -2.5 | torso 身姿态 |
| lin_vel_z_l2 | -0.03 | 垂直速度 |
| undesired_contacts | -3.0 | 非期望接触 |
| feet_y_distance | -1.0 | 双足 y 间距 |
| feet_contact_yaw_twist | -0.2 | 接触偏航扭转 |
| feet_force | -1e-4 | 足底力 |
| joint_default_when_still | -0.5 | 静止时回归默认位姿 |
| dof_pos_limits | -10.0 | 关节限位 |
| action_rate_l2 | -3e-4 | 动作变化率 |
| termination_penalty | -200.0 | 终止惩罚 |
| gait_feet_contact_number | +2.0 | 步态接触数 |
| torque_limit_excess | -0.02 | 力矩越限 |

## 2. 各 seed 差异（仅列相对基线的 delta）

| reward 项 | seed003 (idle20/prior23) | seed004 (omni_gravel) | seed005 (gravel + vel-err penalty) |
|---|---|---|---|
| stand_still_lin_vel_l2 | — | **-4.0**（cmd_threshold 0.05）| -4.0（继承）|
| stand_still_ang_vel_l2 | — | **-2.0**（cmd_threshold 0.05）| -2.0（继承）|
| lin_vel_x_cmd_error_l2 课程目标 | -1.0（不变）| -1.0（不变）| **-1.5**（从 -1.0 渐变）|
| lin_vel_y_cmd_error_l2 课程目标 | -2.0 | -2.0 | **-3.0**（从 -2.0 渐变）|
| ang_vel_z_cmd_error_l2 课程目标 | -1.5 | -1.5 | **-2.5**（从 -1.5 渐变）|

> seed005 在 RewardCfg 里把三项 cmd_error 重声明为同样的 -1.0/-2.0/-1.5（initial 不变），真正差异是 `reward_weight_curriculum_targets` 把它们渐变到 -1.5/-3.0/-2.5 —— 训练后期速度跟踪惩罚更强。

## 3. 非 reward 的关键差异（影响行为，但不是 reward 权重）

| | seed003 | seed004 | seed005 |
|---|---|---|---|
| 地形 | flat | **GRAVEL generator + height_scan** | 同 seed004 |
| rel_standing_envs（idle 比例）| 0.20 | 0.20（继承）| 0.20（继承）|
| 命令范围 vx/vy/wz | -1..3 / -0.5..0.5 / -1.5..1.5 | 同 | 同 |
| amp_reward_coef | base | **0.2 → 0.8**（curriculum 6000 iters），amp_task_lerp 0.6 | 继承 seed004 |
| cmd_tracking 终止阈值 | lin 0.35 / yaw 0.25 / 3.0s | **lin 0.50 / yaw 0.35 / 4.0s**（放宽）| 继承 seed004 |
| PPO | base | s16 / e3 / mb4 | 继承 seed004 |

**要点**：
- idle20（`rel_standing_envs=0.20`）三个 seed 都有 —— 这就是三条线零命令都能站住、而 transfer 线（无 idle）站不住的根因。
- gravel 的 `height_scan` **只进 critic（特权观测），不进 actor**（见 `dreame_env.py:478` docstring + `:531-533`）。所以 sim2sim 只跑 actor + flat 地面时，看不到地形效果，也不存在 actor 观测失配。
