# 一次 Z1 训练路径

本文跟踪当前 Z1-only scope 下的一次训练。默认注册任务只包含 `walk_z1_omni_run`。

## 命令

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=4096 --device cuda:0
```

小规模 smoke：

```bash
python legged_lab/scripts/train.py --task=walk_z1_omni_run --headless --logger=tensorboard --num_envs=8 --max_iterations=1 --device cuda:0
```

## 注册链路

`train.py` 导入 `legged_lab.envs`，触发 `legged_lab/envs/__init__.py`：

| task | env class | env cfg | agent cfg |
| --- | --- | --- | --- |
| `walk_z1_omni_run` | `DreameEnv` | `DreameZ1OmniRunFlatEnvCfg` | `DreameZ1OmniRunAgentCfg` |

Seed 变体不自动注册；训练时通过 `--extra_task_register` 导入对应 `register.py`。

## 运行闭环

1. `train.py` 解析 CLI，并把 `--device` 写入 env cfg 和 agent cfg。
2. `DreameEnv` 构建 Z1 articulation、contact sensor、height scanner、command generator 和 reward manager。
3. `AmpOnPolicyRunner` 加载 Z1 AMP motion clips，运行 AMPPPO 与 discriminator。
4. 输出写入 `logs/<experiment>/<run>/model_*.pt`。
5. `play.py` 可从 checkpoint 导出 `policy.pt` / `policy.onnx`。
6. `legged_lab/scripts/z1/sim2sim.py` 用 MuJoCo 回放 checkpoint 或导出 policy。
