# Z1 Omni-Run · idle20 / prior23 · `best_so_far_model_35700`

`walk_z1_omni_run_seed003_idle20_prior23` 线的 best-by-mean-reward checkpoint。**目前 sim2sim 实测中最理想的 Z1 策略**：idle20 训练成功补上了站立分支（零命令能静止），vx/wz 跟随正常；唯一缺口是 vy（训练无侧向内容，横向扰动即倒）。

## Checkpoint 信息（来自 `source_manifest.txt`）

| 字段 | 值 |
|---|---|
| 本地文件 | `best_so_far_model_35700.pt` |
| 任务 | `walk_z1_omni_run_seed003_idle20_prior23` |
| 选取标准 | `highest_mean_reward_checkpoint` |
| best_iter | 35700 |
| best_mean_reward | 143.31 |
| 远端来源 | `/data/pan-hh/magicbot_amp_isaaclab/logs/walk_z1_omni_run_seed003_idle20_prior23/2026-07-08_23-57-44_idle20_prior23_fastupd_s16_e3_mb2_env1024/model_35700.pt` |
| 文件大小 | 24 489 631 bytes |
| 机器人 | Magicbot Z1，23-DoF |

**训练变体（来自 run 名 `idle20_prior23_fastupd_s16_e3_mb2_env1024`）**：
- `idle20` —— 约 20% 环境用 idle / 静止重置，给策略补一个站立分支（这正是它能在零命令下静止的根因）。
- `prior23` —— AMP 先验系数 2.3。
- `fastupd_s16_e3_mb2_env1024` —— fast-update PPO，rollout 16 步、3 个 learning epoch、minibatch 2、1024 envs。

## 机器人 / 合约（Z1，与 transfer 线一致）

- 23 自由度 Z1。策略 obs/action 合约由权重自动推断（actor 输入/输出维度 → 关节数），无需手动设。
- MuJoCo XML（默认）：`legged_lab/assets/dreame_lite/dreame_z1/mjcf/MagicBotZ1_23dof_20260325.xml`
- **入口脚本：`legged_lab/scripts/z1/sim2sim.py`**（23-DoF Z1）。
- omni-run 任务建议用默认 `--command-profile unbounded`（双向 vx / 侧向 vy / yaw-rate，无前向 curriculum）。**不要套 `z1_transfer`**，它会把 vy 夹到 ±0.1、wz 夹到 ±0.2，对 omni 太窄。
- 所有命令在仓库根目录 `magicbot_amp_isaaclab/` 下运行；**PowerShell 整条写一行，不要 `\` 续行**。

## 运行

交互 viewer，零命令测静止：

```powershell
python legged_lab/scripts/z1/sim2sim.py --policy checkpoints/walk_z1_omni_run_seed003_idle20_prior23/best_so_far_model_35700.pt --command 0 0 0 --duration 60
```

或用启动器（位置参数 = 策略路径 + vx vy wz）：

```powershell
legged_lab\scripts\z1\run_sim2sim.cmd checkpoints\walk_z1_omni_run_seed003_idle20_prior23\best_so_far_model_35700.pt 0 0 0
```

前向 / 转向跟随示例：

```powershell
python legged_lab/scripts/z1/sim2sim.py --policy checkpoints/walk_z1_omni_run_seed003_idle20_prior23/best_so_far_model_35700.pt --command 1.0 0 0.5 --duration 60
```

其它模式：headless 录像加 `--headless-video exported/out.mp4`；CI 烟雾测试加 `--smoke 200 --headless`。

## 已观测行为（sim2sim, CPU MuJoCo, headless 8s, 2026-07-17 定量复测）

盲测矩阵（训练范围 vx∈[-1,3], vy∈[-0.5,0.5], wz∈[-1.5,1.5]；`avg_vel` 第三分量是垂直速度≈0，偏航看 `heading_error`）：

| cmd (vx,vy,wz) | 摔? | 实测 vx | 实测 vy | 航向Δrad | 判读 |
|---|---|---|---|---|---|
| (0,0,0) | 否 | 0 | 0 | 0 | ✅ idle20 站立稳，6s 漂移 3cm |
| (0.5,0,0) | 否 | 0.32 | 0 | -0.05 | 前向 65% |
| (1.0,0,0) | 否 | 0.67 | 0 | 0 | 前向 67% |
| (2.0,0,0) | 否 | 1.67 | -0.16 | -0.11 | 前向 84% |
| (3.0,0,0) | **是** | 0.64 | — | -2.16 | ❌ 前向上限就摔（骨盆→0.14m） |
| (-1.0,0,0) | 否 | -1.02 | 0 | 0 | ✅ **倒走 102%（最稳的一档）** |
| (0,±0.5,0) | 否 | — | ±0.07~0.15 | — | ❌ 侧向 ~15-31% |
| (0,0,±0.5~1.5) | 否 | ~0 | ~0 | ±(0.5~2.9) | ⚠️ 原地偏航 ~0.2-0.36 rad/s，方向不稳 |
| (1.0,0,0.5) 等 combo | 否 | 倒退/侧漂 | — | ±2~ | ❌ 任何 wz 都破坏前向步态，组合命令发散 |

**结论（已据定量复测修正先前定性结论）**：
- **整体仍是实测过最好的 Z1 策略**，但"最好"是相对的——缺口不少。
- ✅ **idle20 成功补站立**：零命令能静止（修掉了 transfer 线"AMP 走路先验→无法静止"的问题；对比 [../walk_z1_transfer/README.md](../walk_z1_transfer/README.md)）。
- ✅ **前向 ≤2.0 稳**（65-84%）、**倒走最稳**（-1.0→-1.02，102%）。
- ❌ **前向 3.0 摔**：AMP 专家步态自然上限 ~2，3.0 超出稳定域。
- ❌ **vy 仍弱**（训练无侧向内容）——与原文一致。
- ⚠️ **wz 并非"跟随正常"（修正）**：原地偏航只到 0.2-0.36 rad/s（指令 0.5-1.5）、方向不稳；**且任何 yaw 命令都会让前向步态发散**（停止前进、侧/后漂）。先前定性观测高估了 yaw——**多轴组合命令基本不可用**。
- **三大缺口**：yaw 跟踪、侧向、多轴组合；步态自然度仍有提升空间。
