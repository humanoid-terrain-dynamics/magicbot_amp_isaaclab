# Z1 Walk Transfer checkpoints（sim2sim, CPU MuJoCo）

`checkpoints/walk_z1_transfer/` 下三个 Z1（23-DoF）AMP+PPO 前向步行 checkpoint 的运行方式与 sim2sim 实测记录。

## 推荐 / 结论

| Checkpoint | mean reward | 状态 |
|---|---|---|
| `best_so_far_model_19100.pt` | 162.64 | ✅ manifest 推荐 best；本地 sim2sim 行为待测 |
| `model_12500_best_mean_reward_scan.pt` | 未记录 | 🔬 已测：**无 idle，零命令无法静止**（AMP 走路风格先验） |
| `model_8300_best_so_far_20260708_manual.pt` | 未记录 | 未测（manual 选取，iter 8300） |

部署/评估优先用 19100；12500 已有行为记录；8300 仅作回归对比。

## 共用信息：机器人 / 合约 / 运行方式

- 23 自由度 Z1。策略 obs/action 合约由权重自动推断（actor 输入/输出维度 → 关节数），无需手动设。
- MuJoCo XML（默认）：`legged_lab/assets/dreame_lite/dreame_z1/mjcf/MagicBotZ1_23dof_20260325.xml`
- 速度命令范围（`--command-profile z1_transfer`）：`vx ∈ [0.0, 3.5]`、`vy ∈ [-0.1, 0.1]`、`wz ∈ [-0.2, 0.2]`（m/s 与 rad/s）。注意该 profile **下限 vx=0**，即仅前向。
- **入口脚本：`legged_lab/scripts/z1/sim2sim.py`**（23-DoF）。不要用 `legged_lab/scripts/z2/sim2sim.py`。
- 所有命令在仓库根目录 `magicbot_amp_isaaclab/` 下运行。
- **PowerShell 里整条命令写一行**，不要用 bash 的 `\` 续行。

运行模板（把 `<CKPT>` 换成下面对应文件名）：

```powershell
python legged_lab/scripts/z1/sim2sim.py --policy checkpoints/walk_z1_transfer/<CKPT> --command-profile z1_transfer --command 1.5 0 0 --duration 100
```

其它模式：headless 录像加 `--headless-video exported/out.mp4`；CI 烟雾测试用 `--smoke 200 --headless`。

**交互 viewer 键位**（点击窗口获取焦点后生效）：`I/K`=vx 加减 · `J/L`=vy · `U/O`=wz · `X`=停（命令清零）· `R`=重置 · `Space`=暂停/继续。viewer 跑满 `--duration` 秒，或关窗即退出。

---

## `best_so_far_model_19100.pt`（推荐）

来源（`source_manifest.txt`）：`highest_mean_reward_checkpoint`，best_iter=19100，mean_reward=162.64，远端 `/data/pan-hh/logs/walk_z1_transfer/2026-07-07_22-19-04/model_19100.pt`，大小 24 489 695 bytes。

本地 sim2sim 行为：**待测**（与 12500 同线、reward 更高，预计行为更好但需实测确认零命令是否仍无法静止）。

---

## `model_12500_best_mean_reward_scan.pt`（已测）

来源：仅文件名可考 —— iter 12500，"best_mean_reward_scan" 选取；本地无独立 manifest，精确 mean reward 未记录。

已观测行为：
- **无 idle / 零命令无法静止**：命令 `(0,0,0)` 时机器人**不会站立保持**，而是持续迈步/前移。原因 —— AMP 判别器学到了强的"走路"风格先验，把策略牢牢钉在步态上，缺少站立分支。
- 本次测试命令 `--command 1.5 0 0` 下可前向行走（主要观察的是上述零命令行为）。
- 完整 vx 范围（上限）、`vy`、`wz` 未单独评估。

> 对比：这与 Z2 `best_so_far_model_33400.pt` 的"零命令原地踏步"同源（AMP 风格先验），但 Z1 这条线表现更强 —— 直接前移而非原地踏步，**无法靠零命令让它停住**。需要静止请改用带 idle/standstill 训练的策略（如 `walk_z1_omni_run_*_idle20_*` 那批带 idle20 的 seed）。

---

## `model_8300_best_so_far_20260708_manual.pt`（未测）

来源：仅文件名可考 —— iter 8300，日期 2026-07-08，manual 选取；本地无独立 manifest，精确 mean reward 未记录。

本地 sim2sim 行为：**未测**，仅作回归对比。
