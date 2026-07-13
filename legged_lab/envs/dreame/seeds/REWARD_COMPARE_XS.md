# XS Reward 横向比对（base xs_run + seed012/013 standing-ratio 消融）

仅 **XS 本体（15-DoF）**，**不跨本体**。XS 的 reward 演进：
- **base** `xs_run_cfg.py`（`XSRewardCfg`）—— 下表全量。base 还带 **init-pose bug fix**（asset `xs.py`：`init_state.pos` z `1.0→1.08` + 腿部重布姿让 CoM 落在脚掌上），这不是 reward 改动，但让 base 能起训。
- **seed012_xs_stand20** / **seed013_xs_stand10** —— 继承 base，做**站立比例消融**：`rel_standing_envs` 0.2 / 0.1（base 0.05），AMP 先验里站立 clip 的采样比例同步设为 0.2 / 0.1（靠 `MotionWeight`），AMP/PPO 配比用 TienKung-Lab 上游值（lerp 0.7 / coef 0.3），速度课程 cap 8 m/s。两 seed reward 完全相同（干净消融，唯一变量=站立比例）。
- ~~seed009_xs_stance_fix / seed010_xs_stand_bootstrap / seed011_xs_balance~~（**已删除**）—— 曾经的 stand-first（`rel_standing_envs=1.0`）路线，v2–v8 卡在 ~60 步。放弃纯静止站立，改为标准跑动配方（小站立比例 + 速度课程）。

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
| feet_height_from_ground | +0.4 | cmd_threshold 0.1（站立时 dormant）|
| dof_pos_limits | -10.0 | |
| energy | -1e-4 | |
| joint_acc_l2 | -1e-4 | |
| action_rate_l2 | -0.001 | 课程目标 -0.02 |
| termination_penalty | -200.0 | |
| gait_feet_frc_perio | +0.5 | cmd_threshold 0.1（站立时 dormant）|
| gait_feet_spd_perio | +0.5 | cmd_threshold 0.1（站立时 dormant）|
| torque_speed_constraint | -0.1 | （XS 独有）|
| torque_limit_excess | -0.02 | |

## seed012 / seed013 相对 base 的 delta（2026-07-13，干净消融）

两 seed **只有站立比例不同**（0.2 vs 0.1），reward 完全一致。每个 seed 的 delta：

| 项 | base | seed012 / seed013 | 说明 |
|---|---|---|---|
| `rel_standing_envs` | 0.05 | **0.2 / 0.1** | **消融变量**。0.2 = TienKung-Lab `run_cfg` 的取值 |
| `lin_vel_x_final_max` | 12.0 | **8.0** | 课程上限降到 8（指标触发自调速，`_update_command_curriculum`）|
| `com_over_feet` | — | **+1.0**（新增）| `mdp.com_over_feet_exp`（std 0.12）：水平平衡梯度，质心压脚心。站立/走动都受益 |
| `amp_task_reward_lerp` (α) | 0.5 | **0.7** | TienKung-Lab 上游值（70% PPO-task / 30% AMP）|
| `amp_reward_coef` (c) | 0.1→0.6 课程 | **0.3 固定**（关课程）| TienKung-Lab 上游值 |
| AMP 先验 clip | 5 跑 clip | 5 跑 clip + **加权 idle_stand 变体** | `MotionWeight` 使站立采样比例 = 0.2 / 0.1 |
| `amp_num_preload_transitions` | 200000 | 200000 | 不变 |
| reward 其余 24 项 | base | **完全沿用** | 干净消融 |

### AMP/PPO 配比公式（用户问的）

`total_reward = (1−α)·c·style + α·r_task`（`rsl_rl/modules/discriminator.py:124,141`）
- α = `amp_task_reward_lerp`（真·blend：α=0 纯 AMP，α=1 纯 task）
- c = `amp_reward_coef`（仅 AMP 半边的幅度倍率；开课程时按 iter 退火 `amp_on_policy_runner.py:449-454`）
- style = `max(0, 1−0.25(d−1)²)`（判别器 logit d 的 AMP 风格奖励）

seed012/013 用 TienKung-Lab 值：**α=0.7（70% task / 30% AMP），c=0.3 固定** → task 主导(0.7)，AMP 风格贡献 0.3×style。（base 是 α=0.5 / c 0.1→0.6；seed004 Z1 是 α=0.6 / c 0.2→0.8；TienKung 上游 run_cfg 是 α=0.7 / c=0.3 flat —— 以 TienKung 为准。）

### 跑步步频 gait（用户问的）

`XSGaitCfg.gait_cycle = 0.7 s` → **步频 1.43 Hz**（单腿 1.43 步/s，双腿合计 ~2.86 步/s）。L 相位 0.38 / R 0.88（Δ=0.5）+ `air_ratio 0.5` = **交替步态**（一脚摆动一脚支撑），非跳。`gait_feet_frc_perio` / `gait_feet_spd_perio` 被 `cmd>0.1` 门控 → 站立环境 dormant，只在移动环境激活。

### MotionWeight 先验比例（"把 motion prior 比例构造成两份"）

AMPLoader 按 `P(clip_i) = MotionWeight_i / Σ MotionWeight` 采样（clip 级，非 frame 级；`motion_loader.py:132,143`）。5 跑 clip 各 MW=0.5（和 S_run=2.5）+ 1 idle clip(MW=w) → 站立采样比例 = w/(w+2.5)。要凑 f：`w = 2.5·f/(1−f)` → f=0.2→w=0.625；f=0.1→w=0.278。由 `legged_lab/scripts/make_idle_stand_weighted.py` 生成 `idle_stand_xs_15dof_s0p2.txt` / `_s0p1.txt`（expert + viz 各一份），seed012 用 s0p2、seed013 用 s0p1。

> 站立怎么学？seed012/013 不是 stand-first：80-90% 环境跑速度课程（0→8 m/s 自调速），10-20% 站立练平衡。零命令环境靠 `track_lin_vel`(零命令=奖励不动)+`com_over_feet`+`flat_orientation`；移动环境靠速度跟踪 + gait。AMP 先验 70/30 (task/AMP)。这是标准人形跑动配方（vs 已删 seed010 的纯站 1.0）。

## XS domain_rand（与 CoM 相关）

seed012/013 继承 base `domain_rand`，**无专门 CoM 位置随机**，只有间接扰动：`add_base_mass`（waist ±3 kg，间接移 CoM）、`randomize_rigid_body_inertia`(×0.8–1.2)、`push_by_setting_velocity`(±1.5 m/s)、`randomize_pd_gains`(×0.8–1.3)。无随机方向 CoM 偏移（IsaacLab `randomize_rigid_body_mass` 不支持随机偏移向量）。

## 启动（A100，每个 seed 一张卡）

```bash
export XS_SKIP_TERRAIN_FILTER=1
# seed012 (站立 0.2)
python legged_lab/scripts/train.py \
  --extra_task_register=legged_lab.envs.dreame.seeds.seed012_xs_stand20.register \
  --task=xs_run_seed012_stand20 --seed=12 \
  --headless --logger=tensorboard --num_envs=4096 --device cuda:0 \
  --num-steps-per-env=16 --num-learning-epochs=3 --num-mini-batches=4
# seed013 (站立 0.1) 同上，--task=xs_run_seed013_stand10 --seed=13 --device cuda:1
```
PPO 用 fast-update 计时（s16/e3/mb4）。验收：ep_len 越过 ~60 步 plateau，速度课程从低速推进。
