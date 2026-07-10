# Z2 Walk checkpoints（sim2sim, CPU MuJoCo）

`checkpoints/z2_walk/` 下两个 Z2（31-DoF）AMP+PPO 步行 checkpoint 的运行方式与 sim2sim 实测记录。

## 推荐 / 结论

| Checkpoint | mean reward | vx 稳定范围 | 评价 |
|---|---|---|---|
| `best_so_far_model_33400.pt` | 88.01 | **[-1.0, 2.2] m/s** | ✅ 推荐，当前 best-by-reward |
| `model_8100_best_reward_20260707.pt` | 未记录 | ~(-?, 1.0) m/s | ⚠️ **不推荐**：vy 偏航严重 |

优先用 33400；8100 是更早的选取，性能明显更差，仅保留作训练回归对比。

## 共用信息：机器人 / 合约 / 运行方式

- 31 自由度 Z2。策略 obs/action 合约由权重自动推断（actor 输入/输出维度 → 关节数），无需手动设。
- MuJoCo XML（默认）：`legged_lab/assets/dreame_lite/z2/mjcf/MagicBotZ2_hosted.xml`
- 速度命令范围（`--command-profile z2_walk`）：`vx ∈ [-1.0, 2.5]`、`vy ∈ [-0.7, 0.7]`、`wz ∈ [-1.0, 1.0]`（m/s 与 rad/s）。
- **入口脚本：`legged_lab/scripts/z2/sim2sim.py`**。不要用 `legged_lab/scripts/z1/sim2sim.py`（Z1 是 23-DoF，DoF 校验会失败）。
- 所有命令在仓库根目录 `magicbot_amp_isaaclab/` 下运行。
- **PowerShell 里整条命令写一行**，不要用 bash 的 `\` 续行。

运行模板（把 `<CKPT>` 换成下面对应文件名）：

```powershell
python legged_lab/scripts/z2/sim2sim.py --policy checkpoints/z2_walk/<CKPT> --command-profile z2_walk --command 1.0 0 0 --duration 100
```

其它模式：headless 录像加 `--headless-video exported/out.mp4`；CI 烟雾测试用 `--smoke 200 --headless`。

**交互 viewer 键位**（点击窗口获取焦点后生效）：`I/K`=vx 加减 · `J/L`=vy · `U/O`=wz · `X`=停（命令清零）· `R`=重置 · `Space`=暂停/继续。viewer 跑满 `--duration` 秒，或关窗即退出。

---

## `best_so_far_model_33400.pt`（推荐）

来源（`source_manifest.txt`）：`highest_mean_reward_checkpoint`，best_iter=33400，mean_reward=88.01，远端 `/data/pan-hh/AMP/logs/z2_walk/2026-07-06_23-40-05/model_33400.pt`，大小 27 746 058 bytes。

已观测行为：
- **整体跟随 OK**：`vx ∈ [-1.0, 2.2] m/s` 前进/后退稳定跟随（profile 上限 2.5，实测稳到 2.2）。
- **wz OK**：yaw-rate 转向跟随正常（profile 内 ±1.0）。
- **vy 未测**：侧向命令未做评估，需要时自行验证。
- **零命令 `(0,0,0)` 原地踏步**：不给速度时会原地踏步保持平衡，不会"站稳不动"；要实际行走请给一个小的非零 `vx`（例如 `--command 0.5 0 0`）。

---

## `model_8100_best_reward_20260707.pt`（不推荐）

来源：仅文件名可考 —— iter 8100，日期 2026-07-07，"best_reward" 选取；本地无独立 manifest，精确 mean reward 未记录。

已观测行为：
- **vx 稳定范围窄**：前进仅到约 **1.0 m/s** 稳定（下限未测），远不及 33400 的 2.2。
- **vy 偏航严重**：给侧向命令时出现明显偏航/转向漂移，跟踪不可用。
- **结论**：性能明显弱于 33400，**不要用于部署/评估**，仅保留作训练回归对比。
