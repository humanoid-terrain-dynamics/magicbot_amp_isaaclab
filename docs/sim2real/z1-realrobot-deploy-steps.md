# Z1 真机上机步骤（sim2real 部署参考，以 `dance_stop` 状态机为例）

> **范围与来源说明。** 本页来自一份外部的真机部署操作文档（原始 Word 文件《Z1-Robot sim2real 上机步骤（以执行 `dance_stop` 状态机为例）.docx》），描述的是训练**之后**、把策略部署到 Z1 真机的过程，属于本仓库训练 pipeline 的**下游环节**，不是本仓库内的代码。
>
> 这里涉及的 `Humanoid_Controller` / `mc-build` / `rbctrl` / `rl_ctrl_litehumanoid` / RKNN 模型 / `humanoid_controller.service` 等都属于真机端的**闭源部署框架**（在本仓库之外）。本仓库的职责到 `play.py` 导出 `exported/policy.{pt,onnx}` 为止；把 `.onnx` 转成 RKNN 模型、放到 3588 板子上由 `rl_ctrl_litehumanoid` 加载，是真机部署侧的工作。因此本页只作为**操作参考**，命令路径（如 `/ws`、`/lujie`、`rknn_model/rl_models_z1/`）都是真机板上的路径，**不要**在本仓库里找它们。

## 背景：两块开发板

Z1 真机上有两块开发板，各司其职：

| 开发板 | 角色 | 说明 |
| --- | --- | --- |
| **NVIDIA Jetson NX** | 处理图像 | 做视觉感知 |
| **RD3588** | 推理 policy + 运控 | 跑 RL 策略推理与机器人本体控制 |

> **运控方向的同学主要连 3588 这块板，不要连错。** 下文所有真机操作都发生在 3588 板上。

## 前置准备

本机电脑上需要先准备好两份代码/文档：

- `lite_humanoid_controller`
- `rl_ctrl_litehumanoid`

> ⚠️ 在做下面 Step 1–7 之前，先**在本仓库侧把训练 checkpoint 导成 onnx**——见文末「[本仓库侧：从 checkpoint 到真机的完整链路](#本仓库侧从-checkpoint-到真机的完整链路)」一节。没有 `exported/policy.onnx`，板子上就无策略可跑；你手里那个 `model_XXXX.pt` 是训练 checkpoint，**不能直接部署**。

## Step 1：本机编译生成 `mc-build`

按 `Humanoid_Controller` 新框架关于**真机**部分的编译、运行方式，编译生成 `mc-build`。参考命令：

```bash
# 1. 确认在 /ws
cd /ws
# 2. 创建构建目录
mkdir -p mc-build
# 3. 先编译 LCM 类型
cd /ws/third_party/biped_lcm_types
sudo ./make_types.sh
# 4. 进入 mc-build 目录执行构建
cd /ws/mc-build
../scripts/build_and_pack.sh
```

## Step 2：远程 SSH 连接控制板

把下面这段加到本机的 SSH config（`~/.ssh/config`），用别名直连两块板子：

```ssh-config
Host NX-board
    HostName 192.168.54.119
    User eame

Host 3588-board
    HostName 192.168.54.110
    User eame
```

连 3588 板：`ssh 3588-board`。

## Step 3：拷贝代码

把 Step 1 编译好的 `rl_ctrl_litehumanoid` 包拷到机器端 3588 板上（建议新建一个以自己名字命名的文件夹，例如 `/lujie/`）。可用 `scp -r`，或通过文件管理器的 "Other Locations" 连上后直接拖拽。

## Step 4：关闭机器人本体运控

在 3588 板上，先停掉机器人本机自带的运控服务，避免和我们要跑的 rb/rl 抢占控制权：

```bash
# 停止运控服务
sudo systemctl stop humanoid_controller.service
```

## Step 5：拷贝 `rbctrl`

把 Step 1 在 `mc-build` 下编译好的 `rbctrl` 包也拷到 3588 板上，与 `rl_ctrl_litehumanoid` 放在**同一个文件夹**下。目录结构应类似：

```
eame@debian:~/lujie$ ls
rbctrl  rl_ctrl_litehumanoid
```

## Step 6：启动 rb 和 rl

在 3588 板上开**两个终端**分别启动：

**终端 A — 启动 rl 推理：**

```bash
cd /lujie/rl_ctrl_litehumanoid
sudo taskset 20 ./build/lib/controller rknn_model/rl_models_z1/
```

**终端 B — 启动 rb 控制：**

```bash
cd /lujie/rbctrl
sudo LD_LIBRARY_PATH=./plugin:$LD_LIBRARY_PATH taskset c0 ./dreame_ctrl s 1 r g
```

> **命令字段说明**
> - `taskset 20` / `taskset c0`：用 CPU 亲和性把进程绑定到指定核。`20`、`c0` 是十六进制 CPU 掩码（`0x20`=核 5，`0xc0`=核 6、7）。rb 与 rl 分别绑到不同核，避免互相抢核。
> - `LD_LIBRARY_PATH=./plugin:$LD_LIBRARY_PATH`：把 `rbctrl/plugin` 下的动态库加入查找路径。（原文档此处写作 `$LLD_LIBRARY_PATH}`，多了一个 `L` 且右花括号不匹配，是笔误，应为 `$LD_LIBRARY_PATH`。）
> - `./dreame_ctrl s 1 r g`：`dreame_ctrl` 的启动参数，`s 1 r g` 对应 rb 控制的状态/模式组合，具体语义见真机端 `机器人小本本.txt`。

两个终端都正常起来后，效果应如下图（左：rb 控制日志，右：rl 推理日志）：

![rb + rl 两个终端正常运行](images/rb_rl_terminals.png)

## 3588 实机目录结构快照（2026-07-09 只读核验）

这台 `192.168.54.110` 上当前已经有两层部署结构：

| 路径 | 角色 |
| --- | --- |
| `/opt/rbctrl` | 系统服务正在使用的本体控制安装版，入口是 `dreame_ctrl` 和 `humanoid_controller.sh` |
| `/opt/rlctrl` | 系统服务正在使用的 RL 推理安装版，入口是 `controller`，模型目录是 `/opt/rlctrl/rknn_model/rl_models_z1/` |
| `/home/eame/yyh_lab_walk_run/rbctrl` | 可对照的开发副本 |
| `/home/eame/yyh_lab_walk_run/rl_ctrl_litehumanoid` | 可对照/可编译的 RL 控制开发副本，含 `src/RLCtrl/Agent.cpp`、`src/RLCtrl/FSM/*.cpp`、`build/lib/controller`、`build/lib/librlctrl.so` |

当前服务态不是手动双终端，而是 `humanoid_controller.service` 拉起 `/opt/rbctrl/humanoid_controller.sh`。该脚本会：

1. 重启 EtherCAT、设置 multicast route、清理日志。
2. 在 `/opt/rbctrl` 下以 `taskset c0 ./dreame_ctrl s 1 r g` 启动本体控制。
3. 在 `/opt/rlctrl` 下以 `taskset 20 bash /opt/rlctrl/rl_run_z1.sh` 启动 RL 推理；`rl_run_z1.sh` 实际执行：

```bash
/opt/rlctrl/controller /opt/rlctrl/rknn_model/rl_models_z1/
```

`rl_ctrl_litehumanoid` 的 `main.cpp` 只做三件事：创建 `RLCtrl::Agent`、从命令行传入目录 `loadRknnFiles(argv[1])`、然后 `start()`/`spin()`。真正的模型匹配和 FSM 逻辑在 `Agent.cpp` 和 `src/RLCtrl/FSM/*.cpp`。

### 与当前 `policy_79` 直接相关的槽位

2026-07-09 从新板 `~/xinyuzhu/{rb,rl}` 拉回的快照显示：`Agent.h` 里同时有
`LITEBOY_WALK_*` 和 `LITEBOY_RUN_*` 两套维度，但 `loadPolicy()` 对文件名包含
`policy_79` 的模型实际调用的是 `LITEBOY_WALK_INPUTNUMS/ACTION_NUMS`。切到 FSM 79 时，
`policyLoopEvent()` 会把 `HIS_LEN` 设为 `6`，所以当前 `policy_79` 不是 840→23，而是
49 单帧、6 帧 history、12 输出。

| 槽位 | 单帧输入 | history | RKNN 输入 | RKNN 输出 | FSM |
| --- | ---: | ---: | ---: | ---: | --- |
| `policy_79` | `LITEBOY_WALK_INPUTNUMS = 49` | `HIS_LEN = 6` | `294` | `LITEBOY_WALK_ACTION_NUMS = 12` | `fsm79Loop` |
| `policy_78` / `policy_87` | `LITEBOY_RUN_INPUTNUMS = 84` | `HIS_LEN = 10` | `840` | `LITEBOY_RUN_ACTION_NUMS = 23` | `fsm78Loop` / `fsm87Loop` |

`loadPolicy()` 按文件名包含关系匹配模型；只要 `.rknn` 文件名里包含 `policy_79`，就会加载到这个槽位。板端当前已有 `/opt/rlctrl/rknn_model/rl_models_z1/policy_79_1211_14000.rknn`，开发副本里也有 `policy_79_opt.rknn`。

`fsm79Loop` 的 49 维单帧 obs 主要顺序是：

```text
odom velocity estimate(3),
base angular velocity + roll/pitch(5),
command(3),
leg joint pos(12),
selected arm pos(2),
leg joint vel(12),
selected arm vel(2),
last actions(14),
foot/ankle features(6),
sin/cos phase(2)
```

这和本仓库当前 IsaacLab `DreameEnv.compute_current_observations()` 的 84 维训练观测并不等价；如果要把本仓库导出的 84→23 策略接到这套板端框架，更自然的候选是已有的 `policy_78` / `policy_87` run 槽位，或者需要修改板端 `policy_79` 的维度、history 和 `fsm79Loop` 拼 obs/action 的逻辑。RKNN 运行封装只负责 `float32 vector -> rknn_run -> float32 output`，不会帮忙检查 obs/action 语义。

## Step 7：用手柄切换 FSM 状态机，真机实操

rb/rl 都起来后，用**手柄控制器**切换机器人的 FSM 状态。本例执行的是 `dance_stop` 状态机。手柄按键映射参见 **云卓 T12 遥控器指南**（以执行 `dance_stop` 为例）。

> ⚠️ **真机实操，注意安全！** 确认机器人周围清场、急停可控后再切状态。

## 外部参考资料（原 docx 内引用，不在本仓库）

| 引用 | 说明 |
| --- | --- |
| `机器人小本本.txt` | 小人型机器人的命令/参数速查，`dreame_ctrl` 的 `s 1 r g` 等参数语义在其中 |
| 云卓 T12 遥控器指南 | 手柄按键与 FSM 切换的映射，以 `dance_stop` 为例 |
| `飞书20260618-115608.mp4` | 本例 `dance_stop` 的真机效果录像 |

## 本仓库侧：从 checkpoint 到真机的完整链路

> 本节回答两个问题：**你手里的 `.pt` 到底要导成什么**、以及**导出之后到真机之间还差哪几步**。本仓库的产出边界是 `exported/policy.onnx`；从这里到 3588 板上的 `.rknn` 属于部署侧，不在本仓库。

### 先分清两个 `.pt`

| 文件 | 是什么 | 用途 |
| --- | --- | --- |
| `model_XXXX.pt`（**你现在有的**） | 训练 checkpoint：actor + critic + 优化器 + AMP 判别器 + normalizer + iter | 只能 `--resume` 继续训，**不能直接部署** |
| `exported/policy.onnx`（**真机最终要的**） | 导出的 actor policy | 转 RKNN 后丢板子跑 |
| `exported/policy.pt` | TorchScript actor + normalizer | 仿真端 / 纯推理端用（sim2sim 可直接吃） |

### ① 在本仓库用 `play.py` 导出 onnx

`play.py` 没有单独的导出脚本——**每次跑都会自动**把 onnx 和 JIT pt 一起吐到 `<checkpoint 目录>/exported/`（源码 [`play.py:569-573`](../../../legged_lab/scripts/play.py)）：

```bash
python legged_lab/scripts/play.py \
    --task=walk_z1_transfer \
    --num_envs=1 --headless --device cuda:0 \
    --load_run <你的run目录名> --checkpoint model_XXXX.pt
```

跑完产物在 `logs/walk_z1_transfer/<run>/exported/policy.onnx`。

可选 seed 变体要先注册再导出。例如 `walk_z1_omni_run_seed003_idle20_prior23` 的模型需要加：

```bash
python legged_lab/scripts/play.py \
    --extra_task_register=legged_lab.envs.dreame.seeds.seed003_omni_idle20_prior23.register \
    --task=walk_z1_omni_run_seed003_idle20_prior23 \
    --num_envs=1 --headless --device cuda:0 \
    --load_run <你的run目录名> --checkpoint model_16800_best_so_far.pt
```

`play.py` 按 `logs/<experiment>/<run>/` 查 checkpoint。如果模型已经被归档到 `checkpoints/<name>/`，导出前先把 `model_*.pt`、`agent.yaml`、`env.yaml` 放回或链接到对应的 `logs/<experiment>/<run>/` 目录，再用上面的 `--load_run` 指向这个 run 目录名。

### 完整链路流程图

```mermaid
flowchart TB
    subgraph REPO["① 本仓库 — 训练 + 导出"]
        CKPT["model_XXXX.pt<br/>训练 checkpoint<br/>actor+critic+优化器+判别器+normalizer"]
        PLAY["play.py<br/>--task walk_z1_transfer<br/>--load_run &lt;run&gt; --checkpoint model_XXXX.pt"]
        ONNX["exported/policy.onnx<br/>导出的 actor policy<br/>（同时导出 policy.pt JIT）"]
        CKPT --> PLAY --> ONNX
    end
    subgraph X86["② 部署侧 — ONNX→RKNN（不在本仓库，rknn-toolkit2，一般在 x86 PC）"]
        CONV["rknn-toolkit2 转换"]
        RKNN["*.rknn"]
        CONV --> RKNN
    end
    subgraph BOARD["③ 3588 板 — 即本文 Step 1–7"]
        RBDIR["rknn_model/rl_models_z1/"]
        RBRL["rbctrl + rl_ctrl_litehumanoid<br/>双终端起 rb / rl"]
        FSM["手柄切 FSM（dance_stop …）"]
        ROBOT["Z1 真机运动"]
        RBDIR --> RBRL --> FSM --> ROBOT
    end
    ONNX -- "跨出本仓库边界" --> CONV
    RKNN --> RBDIR
```

### ② ONNX → RKNN（不在本仓库）

全仓库**没有任何 RKNN 转换脚本**。Step 6 终端 A 加载的 `rknn_model/rl_models_z1/*.rknn` 是用 Rockchip 的 **rknn-toolkit2**（一般在 x86 PC 上）把 `policy.onnx` 转出来的。这一步的具体工具版本、量化、mean/std 对齐方式，要找真机端（`rl_ctrl_litehumanoid` 那拨人）确认——文档里没写。

### 第一大隐患：obs/action 契约必须逐位对齐

onnx 只封装网络本身，**不含 obs 怎么拼、action 怎么解释**。板子上的 `rl_ctrl_litehumanoid` 组装 obs 的**顺序、维度、拼接方式**必须和训练时 [`dreame_env.py`](../../../legged_lab/envs/dreame/dreame_env.py) 的 `compute_current_observations()` 逐位一致，否则策略会**静默乱跑**（不报错，机器人直接摔）。action 输出同理：关节顺序（`urdf_joint_ids`）、action scale、PD 目标都要对上。

> **建议先拿 sim2sim 当中转验证**：onnx 在 MuJoCo 里能走出和 IsaacLab 一致的步态，再去碰真机——能把"obs 契约错了"这类问题在仿真里就暴露掉。权威契约见 [`repo-docs/references/sim2sim.md`](../references/sim2sim.md)（sim2sim 就是把 exported policy 接到另一个推理引擎的桥，和接 RKNN 是同一类问题）。

---

证据状态：本页真机操作步骤来自外部 Word 文档《Z1-Robot sim2real 上机步骤（以执行 `dance_stop` 状态机为例）.docx》（2026-07-09 整理）；原文档命令笔误（`$LLD_LIBRARY_PATH}`）已就地修正并标注。3588 快照基于 2026-07-09 对 `eame@192.168.54.110` 的只读 SSH 检查：`ps -ef`、`systemctl --type=service`、`/opt/rbctrl/humanoid_controller.sh`、`/opt/rlctrl/rl_run_z1.sh`、`/home/eame/yyh_lab_walk_run/rl_ctrl_litehumanoid/src/RLCtrl/Agent.cpp`、`src/RLCtrl/FSM/fsm79.cpp`。文末「本仓库侧」一节的导出命令基于本仓库源码确认（[`play.py:569-573`](../../../legged_lab/scripts/play.py)）；ONNX→RKNN 一节为部署侧流程，本仓库内无对应代码。
