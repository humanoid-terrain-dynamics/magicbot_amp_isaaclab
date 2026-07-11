# XS Reward 横向比对（base xs_run + seed009 stance-fix）

仅 **XS 本体（15-DoF）**，**不跨本体**。XS 的 reward 演进：
- **base** `xs_run_cfg.py`（`XSRewardCfg`）—— 下表全量。2026-07-11 起 base 还带了 **init-pose bug fix**（在 asset `xs.py`：`init_state.pos` z `1.0→1.08` + 腿部重布姿让 CoM 落在脚掌上），这不是 reward 改动，但让 base 也能起训（不再 ep_len≈1.6）。
- **seed009_xs_stance_fix** —— 在 base reward 上 **新增 `stand_upright`**（唯一 delta，见下）。
- ~~seed007_xs_run~~（已删除）—— 曾经的 fast-update PPO 计时变体（s16/e3/mb4），无 reward delta。

## XSRewardCfg（`xs_run_cfg.py`，base）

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

## seed009_xs_stance_fix 相对 base 的 delta（2026-07-11）

| reward 项 | weight | 说明 |
|---|---|---|
| **stand_upright** | **+1.0** | std 0.3，`mdp.upright_exp`：**ungated 正向站立/平衡奖励**，`flat_orientation_l2` 的正向对偶。XS 原始站姿 CoM 落在脚后、被动 PD 撑不住 60 kg 本体（倒立摆，零动作最多 ~1.3 s）；base 其余正向项都是速度跟踪、零命令时 ≈ 0，摔倒/站立策略拿不到正梯度。本项给一个朝向"保持竖直"的梯度，让策略学主动平衡。**唯一 delta**，其余完全沿用 `XSRewardCfg`。 |

> 消融：base（pose-fixed / 无站立奖励）vs seed009（+ 站立奖励）。验收：短跑 ep_len 爬过 ~50、reward 不再卡 −2.2。

## seed007（已删除，历史）

seed007_xs_run 只有 README、无 cfg.py、**无 reward delta**，改动纯 PPO 计时（`num_steps_per_env` 24→16、`num_learning_epochs` 5→3、`num_mini_batches` 4），目的降单 iter 墙钟时间（A100 8.05s→~5.2s）。该 seed 已于 2026-07-11 前删除。

**XS reward 通用特点**：`torque_speed_constraint` 力矩-速度约束惩罚；目标速度 3→12 m/s（10M steps curriculum）；AMP 判别器 [1024,512,256]，reward coef 0.1→0.6（8000 iters）；终止条件 tilt>45°/height<0.3m/cmd-tracking fail>2.5s。
