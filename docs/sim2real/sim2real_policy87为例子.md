# Z295 seed003_16800_policy87 Sim2Real 流程与未打通点

本文记录 Z295 真机上 `seed003_16800_policy87` 从训练 checkpoint 到板端状态机触发的完整部署链路。当前结论是：ONNX 已有，Z295 私有目录下的 controller 已编译完成，但新 RKNN 尚未生成/上传，FSM 87 还没有被新策略真正打通。

## 当前边界

| 项 | 当前值 |
| --- | --- |
| 机器人 | Z295 |
| 板端登录 | 公钥已经给了，可按现有 SSH 配置进入 `3588-board` |
| 板端用户 | `eame` |
| 私有工作目录 | `~/phh/seed003_16800_policy87/` |
| 目标 policy 槽位 | `policy_87` |
| 目标状态机 | FSM 87 / `fsm87Loop` |
| 安全边界 | 只在 `~/phh/seed003_16800_policy87/` 操作，不覆盖 `~/xinyuzhu/*` 或 `/opt/*` |

不要把本次模型接到 `policy_79`。当前模型是 `obs [1,840] -> action [1,23]`，和 `policy_87` 的 `84 x 10 -> 23` 对齐；`policy_79` 是 `49 x 6 -> 12`，维度不匹配。

## 当前状态

| 环节 | 状态 | 证据/说明 |
| --- | --- | --- |
| checkpoint | 已完成 | `checkpoints/walk_z1_omni_run_seed003_idle20_prior23_best_so_far_20260709_model16800/model_16800_best_so_far.pt` |
| ONNX 导出 | 已完成 | `checkpoints/walk_z1_omni_run_seed003_idle20_prior23_best_so_far_20260709_model16800/exported_direct/policy_actor_840x23_opset11.onnx` |
| ONNX 结构 | 已确认 | 输入 `obs [1,840]`，输出 `action [1,23]` |
| ONNX 本地 CPU 检查 | 已完成 | `onnxruntime` 可推理并输出 finite |
| RKNN 转换 | 未完成 | 当前本机缺 `rknn-toolkit2`，还没有 `policy_87_seed003_16800.rknn` |
| Z295 私有目录 | 已完成 | `~/phh/seed003_16800_policy87/rb` 与 `~/phh/seed003_16800_policy87/rl` 已存在 |
| 私有 controller 编译 | 已完成 | 板端 `~/phh/seed003_16800_policy87/rl/build/lib/controller` 与 `~/phh/seed003_16800_policy87/rl/build/lib/librlctrl.so` 已生成，aarch64 ELF，`ldd` 未见缺失依赖 |
| FSM 87 gait cycle | 已修正于私有副本 | `fsm87.cpp` 中 `gait_cycle = 1.0f`，匹配 checkpoint `env.yaml` |
| `ankle_pos` 越界风险 | 已修正于私有副本 | `Comm.cpp` 对 `ankle_pos[6]` 加了 `i < 6` 保护 |
| 新 RKNN 上传 | 未完成 | 等待 `policy_87_seed003_16800.rknn` |
| controller 加载新 RKNN | 未完成 | 还不能确认日志出现新模型 |
| FSM 87 触发新策略 | 未完成 | 还没有完成新 RKNN 加载验证，不能直接认为状态机已打通 |
| obs/action 预真机验证 | 未完成 | 需要在新 RKNN 加载后记录并检查 |
| 整机测试 | 未完成 | 必须等离线/低风险闭环通过 |

## 完整流程图

```mermaid
flowchart TD
    A["训练完成\nmodel_16800_best_so_far.pt\n状态: 已完成"] --> B["提取 actor / 导出 ONNX\npolicy_actor_840x23_opset11.onnx\nobs [1,840] -> action [1,23]\n状态: 已完成"]
    B --> C["ONNX 本地检查\nonnxruntime CPU 推理 finite\n状态: 已完成"]

    C --> D{"ONNX 转 RKNN\n需要 rknn-toolkit2"}
    D -- "当前阻塞" --> D1["未完成点 A\n本机缺 rknn-toolkit2\n解决: 进入 Windows/Linux/WSL 的 RKNNToolkit2 环境"]
    D1 --> D2["执行转换脚本\ndeploy/seed003_16800_policy87/convert_onnx_to_rknn.py\n输出 policy_87_seed003_16800.rknn\n状态: 待执行"]

    D2 --> E["上传 RKNN 到 Z295 私有目录\n~/phh/seed003_16800_policy87/rl/rknn_model/rl_models_z1/\n状态: 未完成"]
    E --> F["移走旧 policy_87*.rknn\n最终目录只保留 policy_87_seed003_16800.rknn\n状态: 未完成"]

    subgraph LocalArtifacts["本地训练/转换侧"]
        A
        B
        C
        D
        D1
        D2
    end

    subgraph BoardPrivate["Z295 板端 phh 私有副本"]
        G0["创建 ~/phh/seed003_16800_policy87\n状态: 已完成"]
        G1["复制 rb / rl 到私有目录\n状态: 已完成"]
        G2["修正 fsm87.cpp\ngait_cycle 0.8f -> 1.0f\n状态: 已完成"]
        G3["修正 Comm.cpp\nankle_pos[6] 拷贝保护\n状态: 已完成"]
        G4["CMake 编译\ncontroller + librlctrl.so\n状态: 已完成"]
    end

    F --> H["启动私有 controller\ncd ~/phh/seed003_16800_policy87/rl\n./build/lib/controller rknn_model/rl_models_z1/\n状态: 待测试"]
    G4 --> H

    H --> I{"日志是否加载新 RKNN?\n期望 policy_87_seed003_16800.rknn"}
    I -- "否" --> I1["未完成点 B\n排查文件名必须包含 policy_87\n同目录不能有多个 policy_87*.rknn\n确认 RKNN runtime 可加载"]
    I -- "是" --> J["进入 policy_87 槽位\nAgent::loadPolicy -> policy_87\n状态: 待验证"]

    J --> K{"触发 FSM 87 是否调用新 policy?"}
    K -- "未验证" --> K1["未完成点 C\n通过正常上层/手柄控制路径切 FSM 87\n确认 Agent.cpp case 87 -> handleFSM -> fsm87Loop"]
    K -- "验证通过" --> L["预真机离线闭环\n记录 obs/action\n状态: 未完成"]

    L --> M{"obs/action 是否安全?"}
    M -- "否" --> M1["回退排查\nobs 顺序 / history=10 / action_scale=0.25\n默认关节角 / 23 维关节顺序 / 符号单位"]
    M -- "是" --> N["整机低风险测试\n急停可控 / 清场 / 低速短时\n状态: 未完成"]
```

## FSM 87 注册与未完成状态机链路

```mermaid
flowchart TD
    A["模型目录扫描\nAgent::loadRknnFiles(model_dir)"] --> B{"文件名包含 policy_87 ?"}
    B -- "否" --> B1["不会进入 policy_87 槽位\n状态: 不可用"]
    B -- "是" --> C["Agent::loadPolicy\npolicy_87.setIONum(84, 23)\npolicy_87.setModelTypeandLoad(MLP)\npolicy_87.initModel()"]

    C --> D{"policy_87 模型是否初始化成功?"}
    D -- "否" --> D1["状态机不能用\n解决: 看 RKNN 加载日志和 runtime 依赖"]
    D -- "是" --> E["等待外部 FSM 指令\n目标 fsm_ = 87"]

    E --> F{"是否已通过正常控制路径切到 FSM 87?"}
    F -- "否: 当前状态" --> F1["未完成状态机\n还没有真实触发 seed003 新 policy\n不能认为部署完成"]
    F -- "是" --> G["Agent::policyLoopEvent case 87\nHIS_LEN = 10\nuse_waist_ = true\nwaist_indice_ = 1"]

    G --> H["Agent::handleFSM\ninput.resize(84 * 10)\nfsm87Loop(...)"]
    H --> I["fsm87Loop 拼单帧 84 维 obs\n滚动 10 帧 history\npolicy_87.policy_mlp->infer(input, output)"]
    I --> J["动作解释\naction = output * 0.25 + default_dof_wholebody"]
    J --> K{"动作是否合理且 finite?"}
    K -- "否" --> K1["停止上机\n排查 obs/action 契约"]
    K -- "是" --> K2["才能进入低风险整机测试"]
```

这条链路里，`policy_87` 的注册和私有编译已经具备基础条件，但“状态机已打通”必须同时满足三件事：

1. `policy_87_seed003_16800.rknn` 已生成并放入私有模型目录。
2. 启动私有 controller 后日志确认加载的是 `policy_87_seed003_16800.rknn`，不是旧的 `policy_87_xyz.rknn`。
3. 通过正常控制路径切到 FSM 87 后，`fsm87Loop` 实际调用新 RKNN，且 obs/action 日志合理。

目前第 1、2、3 都未完成，所以 FSM 87 仍标记为未完全解决。

## 文件与目录对照

| 目的 | 路径 |
| --- | --- |
| 原始 checkpoint | `checkpoints/walk_z1_omni_run_seed003_idle20_prior23_best_so_far_20260709_model16800/model_16800_best_so_far.pt` |
| 已有 ONNX | `checkpoints/walk_z1_omni_run_seed003_idle20_prior23_best_so_far_20260709_model16800/exported_direct/policy_actor_840x23_opset11.onnx` |
| 本地部署工作区 | `deploy/seed003_16800_policy87/` |
| RKNN 转换脚本 | `deploy/seed003_16800_policy87/convert_onnx_to_rknn.py` |
| 目标 RKNN 文件名 | `policy_87_seed003_16800.rknn` |
| Z295 私有目录 | `~/phh/seed003_16800_policy87/` |
| Z295 私有模型目录 | `~/phh/seed003_16800_policy87/rl/rknn_model/rl_models_z1/` |
| Z295 私有 controller | `~/phh/seed003_16800_policy87/rl/build/lib/controller` |
| Z295 私有 RL 动态库 | `~/phh/seed003_16800_policy87/rl/build/lib/librlctrl.so` |

## 为什么是 policy_87，不是 policy_79

当前模型：

```text
input  obs    [1, 840]
output action [1, 23]
```

新板快照中的槽位关系：

| 槽位 | 单帧 obs | history | RKNN 输入 | RKNN 输出 | 状态机 |
| --- | ---: | ---: | ---: | ---: | --- |
| `policy_87` | 84 | 10 | 840 | 23 | `fsm87Loop` |
| `policy_78` | 84 | 10 | 840 | 23 | `fsm78Loop` |
| `policy_79` | 49 | 6 | 294 | 12 | `fsm79Loop` |

所以本次模型应命名为：

```text
policy_87_seed003_16800.rknn
```

不要命名为：

```text
policy_79_seed003_16800.rknn
```

否则即使被扫描到，也会落入错误的 obs/action 契约。

## 下一步执行方案

### 1. 生成 RKNN

在有 `rknn-toolkit2` 的 x86 环境执行：

```bash
cd deploy/seed003_16800_policy87
python convert_onnx_to_rknn.py \
  --onnx policy_actor_840x23_opset11.onnx \
  --output policy_87_seed003_16800.rknn \
  --target-platform rk3588
```

第一版先用非量化：

```text
do_quantization = False
```

先跑通模型加载和动作闭环，再讨论 int8 量化。

### 2. 上传 RKNN 到 Z295 私有目录

上传到：

```text
~/phh/seed003_16800_policy87/rl/rknn_model/rl_models_z1/policy_87_seed003_16800.rknn
```

### 3. 移走旧 `policy_87` 模型，避免同槽位冲突

在 Z295 上执行：

```bash
cd ~/phh/seed003_16800_policy87/rl/rknn_model/rl_models_z1
mkdir -p disabled_policy87
mv policy_87*.rknn disabled_policy87/
mv disabled_policy87/policy_87_seed003_16800.rknn . 2>/dev/null || true
ls -lh policy_87*.rknn
```

最终该目录中同一槽位只应保留一个目标文件：

```text
policy_87_seed003_16800.rknn
```

### 4. 启动私有 controller 验证加载

```bash
cd ~/phh/seed003_16800_policy87/rl
./build/lib/controller rknn_model/rl_models_z1/
```

期望看到类似日志：

```text
policy_87 : rknn_model/rl_models_z1/policy_87_seed003_16800.rknn
```

如果日志仍是旧模型，例如 `policy_87_xyz.rknn`，说明目录中旧模型没有移走或启动路径不对。

### 5. 切入 FSM 87

只有在第 4 步确认加载新 RKNN 后，才切：

```text
FSM 87
```

预期链路：

```text
Agent.cpp case 87
  -> HIS_LEN = 10
  -> handleFSM(...)
  -> fsm87Loop(...)
  -> policy_87.policy_mlp->infer(...)
```

### 6. 预真机 obs/action 检查

上整机前至少确认：

```text
obs 无 NaN / Inf
action 无 NaN / Inf
history = 10 正常滚动
action_scale = 0.25 生效
action * 0.25 + default_dof_wholebody 后的 23 维关节目标合理
FSM 87 可切入、可退出，不崩溃
```

## 未打通点与解决方案

| 未打通点 | 影响 | 解决方案 |
| --- | --- | --- |
| 缺 `rknn-toolkit2` | 不能从 ONNX 得到 `.rknn` | 在 Windows/Linux/WSL 准备 RKNNToolkit2 环境，运行转换脚本 |
| 尚无 `policy_87_seed003_16800.rknn` | 板端只能加载旧 policy | 先非量化转换，得到目标 RKNN |
| 私有模型目录可能还有旧 `policy_87*.rknn` | `loadPolicy()` 可能加载/覆盖到旧模型 | 移入 `disabled_policy87/`，同槽位只保留新模型 |
| controller 尚未加载新 RKNN | 不能证明模型可用 | 启动私有 controller，看日志确认模型名 |
| FSM 87 尚未触发新模型 | 状态机未完全解决 | 在新 RKNN 加载成功后，通过正常控制路径切 FSM 87 |
| obs/action 契约未验证 | 有爆动作风险 | 加日志检查 84 维单帧、10 帧 history、23 维 action、默认关节角和单位符号 |
| 整机安全测试未做 | 不能直接上完整机器人 | 先离线/低风险闭环，再清场、急停可控、低速短时测试 |

## 安全规则

当前阶段只允许操作：

```text
~/phh/seed003_16800_policy87/
```

不要在未确认前覆盖：

```text
~/xinyuzhu/rb
~/xinyuzhu/rl
/opt/rbctrl
/opt/rlctrl
```

整机测试前必须满足：

```text
急停可控
机器人周围清场
先离线/低风险验证
先低速短时
记录模型名、controller 版本、FSM 编号和测试时间
```

证据状态：本地 artifact 与已拉取的 Z295 源码快照已核对；新 RKNN 的板端 runtime 加载和 FSM 87 触发仍未验证。
