# XS Reward 横向比对（base xs_run；seed007 无 reward delta）

仅 **XS 本体（15-DoF）**，**不跨本体**。XS 在 `seeds/` 下只有 seed007，且 seed007 **只有 README、没有 cfg.py、不改 reward** —— 它是 base `xs_run_cfg.py`（`XSRewardCfg`）之上的 fast-update PPO 计时变体（s16/e3/mb4），不涉及任何 reward 权重。因此下表即 base `XSRewardCfg` 全量，seed007 沿用。

## XSRewardCfg（`xs_run_cfg.py`，base = seed007 共用）

| reward 项 | weight | 说明 |
|---|---|---|
| track_lin_vel_xy_exp | +4.0 | std 0.35 |
| track_ang_vel_z_exp | +3.0 | std 0.30 |
| lin_vel_x_cmd_error_l2 | -1.5 | max_err 3.0 |
| lin_vel_y_cmd_error_l2 | -2.0 | max_err 2.0 |
| ang_vel_z_cmd_error_l2 | -1.5 | max_err 2.0 |
| lin_vel_z_l2 | -0.05 | |
| ang_vel_xy_l2 | -0.5 | |
| flat_orientation_l2 | -2.0 | |
| joint_default_when_still | -0.01 | |
| undesired_contacts | -3.0 | |
| feet_y_distance | -0.5 | |
| stride_length_symmetry | -0.8 | cmd_threshold 0.1 |
| feet_slide | -0.3 | |
| feet_force | -3e-3 | |
| feet_height_from_ground | +0.4 | |
| dof_pos_limits | -10.0 | |
| energy | -1e-4 | |
| joint_acc_l2 | -1e-4 | |
| action_rate_l2 | -0.001 | 课程目标 -0.02 |
| termination_penalty | -200.0 | |
| gait_feet_frc_perio | +0.5 | |
| gait_feet_spd_perio | +0.5 | |
| torque_speed_constraint | -0.1 | （XS 独有）|
| torque_limit_excess | -0.02 | |

## seed007 相对 base 的 delta

**无 reward delta。** seed007_xs_run 只有 README，改动纯 PPO 计时（`num_steps_per_env` 24→16、`num_learning_epochs` 5→3、`num_mini_batches` 4 不变），目的是降单 iter 墙钟时间（A100 上 8.05s→~5.2s），reward 完全沿用 `XSRewardCfg`。

**XS 特有点**（来自 seed007 README）：`torque_speed_constraint` 力矩-速度约束惩罚；目标速度 3→12 m/s（10M steps curriculum）；AMP 判别器 [1024,512,256]，reward coef 0.1→0.6（8000 iters）；终止条件 tilt>45°/height<0.3m/cmd-tracking fail>2.5s。
