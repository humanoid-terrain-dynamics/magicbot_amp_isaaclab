# 一次 IsaacLab AMP 训练从命令到 checkpoint

本文跟踪当前精简 scope 下的一次训练。默认注册任务只有 `walk_z1_omni_run`、`z2_walk`、`xs_run`。

## Step 1: 启动命令

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=4096 --device cuda:0
python legged_lab/scripts/train.py --task=z2_walk --headless --logger=tensorboard --num_envs=64 --device cuda:0
python legged_lab/scripts/train.py --task=xs_run --headless --logger=tensorboard --num_envs=4096 --device cuda:0
```

`--device` 会写入 env cfg 和 agent cfg。最小 smoke 可加：

```bash
--max_iterations=1 --num_envs=8
```

## Step 2: task 注册

注册入口是 `legged_lab/envs/__init__.py`。

| task | env class | env cfg | agent cfg |
| --- | --- | --- | --- |
| `walk_z1_omni_run` | `DreameEnv` | `DreameZ1OmniRunFlatEnvCfg` | `DreameZ1OmniRunAgentCfg` |
| `z2_walk` | `DreameEnv` | `DreameZ2WalkFlatEnvCfg` | `DreameZ2WalkAgentCfg` |
| `xs_run` | `DreameEnv` | `DreameXSOmniRunFlatEnvCfg` | `DreameXSOmniRunAgentCfg` |

Seed 任务不在默认 registry 中，必须用 `--extra_task_register=<module>.register` 显式注册。

## Step 3: Z1 omni cfg

Z1 omni baseline 直接从 `walk_cfg.py` 的 Z1 base 继承：

```text
DreameWalkFlatEnvCfg / DreameWalkAgentCfg
  -> DreameZ1OmniRunFlatEnvCfg / DreameZ1OmniRunAgentCfg
```

`DreameZ1OmniRunFlatEnvCfg` 绑定：

- Z1 资产 `DREAMELITE_CFG`
- omni command 范围：`vx=(-1.0, 3.0)`, `vy=(-0.5, 0.5)`, `wz=(-1.5, 1.5)`
- `DreameZ1OmniRunRewardCfg`
- `z1_omni_run_seed1` AMP/display motion

Z1 seed 后续统一从 seed003 直接派生：

```text
Seed003Z1OmniIdle20Prior23*Cfg
  -> seed004 / seed005 / seed008 / future seeds
```

## Step 4: 环境与 runner

`DreameEnv` 创建 IsaacLab scene、robot、contact sensor、command generator、reward manager 和 AMP display loader。`AmpOnPolicyRunner` 读取 agent cfg 中的 `amp_motion_files`，预加载 expert transitions，并用 `AMPPPO` 训练 policy + discriminator。

## Step 5: 输出

训练输出：

```text
logs/<experiment>/<run>/
  params/env.yaml
  params/agent.yaml
  model_*.pt
```

`env.yaml` / `agent.yaml` 是该 run 的最终配置快照；`model_*.pt` 是可 resume 和可导出的完整训练 checkpoint。

## Step 6: 播放与导出

```bash
python legged_lab/scripts/play.py \
  --task=walk_z1_omni_run \
  --num_envs=1 \
  --headless --video \
  --duration_s 12 \
  --cmd_vx 2.0 --cmd_vy 0.0 --cmd_wz 0.0 \
  --load_run <run> \
  --checkpoint <model.pt>
```

`play.py` 会在 run 的 `exported/` 目录写出 `policy.pt` 和 `policy.onnx`。
