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
- **入口脚本：`legged_lab/scripts/z1/sim2sim.py`**（23-DoF，不要用 `legged_lab/scripts/z2/sim2sim.py`）。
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

## 已观测行为（sim2sim, CPU MuJoCo）

- **整体最理想**：目前实测过的 Z1/Z2 checkpoint 里表现最好。
- **✅ idle20 成功补站立**：零命令 `(0,0,0)` 能站住不动 —— 修掉了 `walk_z1_transfer/model_12500` 那条"AMP 走路先验 → 无法静止"的问题（对比见 [../walk_z1_transfer/README.md](../walk_z1_transfer/README.md)）。这是 idle20 这条线相对普通 transfer 线的关键价值。
- **✅ vx / wz 跟随正常**：前向速度与 yaw-rate 跟踪都没问题。
- **❌ vy 缺口**：训练集没有侧向内容，**横向 push 直接倒**，侧向鲁棒性未学到。如需 vy 能力，要在命令采样里加入侧向命令重训。
- **改进方向**：步态还可以更拟人（自然度有提升空间）。
