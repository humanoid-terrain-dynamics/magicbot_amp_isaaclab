# seed009 — XS stance-fix（站立奖励消融）

XS（15-DoF）`xs_run` 在 A100 跑 15.6k iters 后 **完全没学**（reward 一直 ≈ −2.2、ep_len ≈ 1.6 步）。本 seed 是针对该问题的修复实验。

## 诊断（MuJoCo 3.8，`magicbot-XS/sanity_stance.py` + 临时脚本）

1. **即时终止（ep_len≈1.6 的直接原因）** — 原 `init_state.pos z=1.0`，`knee_pitch_link` 在 reset 时已穿地；而 knee 在 `terminate_contacts_body_names` 里 → 每条 episode reset 即死。
2. **CoM 在脚后（结构性）** — URDF 整体 CoM(+0.024) 落在脚跟(+0.055)之后；上本身 CoM 在 hip 后方约 6 cm。零动作 PD 最多撑 ~1.3 s（60 kg 本体 + 8.5 cm 脚掌 = 倒立摆），PD 1×/4×/8×/16× 扫描证明 **PD 非瓶颈**（更强反而更快倒）。
3. **奖励层缺站立项** — base `XSRewardCfg` 所有正向项都是速度跟踪、零命令时 ≈ 0；站立/摔倒的策略拿不到正向梯度。

## 修复分工（base bug fix + seed 实验）

| 改动 | 位置 | 性质 |
| --- | --- | --- |
| `init_state.pos` z `1.0→1.08`（knee 不再穿地） | `legged_lab/assets/dreame_lite/xs.py`（**base**） | bug fix |
| 腿部重布姿 `hip −0.3→−0.04 / knee 0.6→0.30 / ankle −0.3→−0.26`（平足，CoM 移到脚掌正上方） | `legged_lab/assets/dreame_lite/xs.py`（**base**） | bug fix |
| 新增 `mdp.upright_exp` 奖励原语 | `legged_lab/mdp/rewards.py`（**base**） | 可复用原语 |
| **`stand_upright = +1.0`（std 0.3，ungated 正向站立奖励）** | 本 seed `xs_stance_fix_cfg.py` | **实验项** |

> base 的 init-pose 修复让 base `xs_run` 也能正常起训（不再 ep_len≈1.6），但没有站立奖励；本 seed 在其之上加 `stand_upright`，构成 **base（pose-fixed / 无站立奖励） vs seed009（+ 站立奖励）** 的干净消融。

## 验证（本地 MuJoCo）

- z=1.08：脚掌刚触地、knee 离地、CoM=+0.007 落在 sole[−0.028,+0.056] 内。
- 零动作 PD hold ~1.3 s（对比旧 stride 姿势 ~1.0 s 后向倾倒）。
- `py_compile` 通过。

## 注册与运行（A100）

```bash
# 注册（opt-in，不进默认 registry）
python legged_lab/scripts/train.py \
    --task=xs_run_seed009_stance_fix \
    --extra_task_register=legged_lab.envs.dreame.seeds.seed009_xs_stance_fix.register \
    --headless --logger=tensorboard --num_envs=4096 --device cuda:0

# smoke：--max_iterations=1 --num_envs=8
```

## 验收里程碑

1. smoke 打出 `Learning iteration 0/1` + AMP/PPO 指标（注册/加载通过）。
2. 短跑（~1–2k iters）确认 **ep_len 爬过 ~50**（即时死亡修复生效）、reward 不再卡在 −2.2。
3. 通过后再长跑。

## 兜底（若仍卡住，按序尝试）

- 加 `root_height_below_threshold_l2`（pelvis 下沉惩罚，base rewards.py 已有）。
- 把 `cmd_tracking_termination` 推迟到平衡里程碑之后再开（base `enable_cmd_tracking_termination=True`）。
- 降低 `termination_penalty`（base −200）量级。
