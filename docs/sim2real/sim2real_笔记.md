rl：和运控相关（需要关注）
![alt text](image.png)

rb：和运控无关


状态机：需要自己写状态机在，再编译

https://gitlab.magiclab.top/a2409-magiclitehumanoid/lite_humanoid_controller


编译成rknn格式：docker 仿真/真机编译运行
https://dreametech.feishu.cn/wiki/S1QSwCG0NiYyofkzGSuc8nhDn3f

## 3588 部署框架速记

当前 3588 板：`eame@192.168.54.110`。

系统现在不是手动双终端启动，而是由服务拉起：

```text
humanoid_controller.service
  -> /opt/rbctrl/humanoid_controller.sh
      -> /opt/rbctrl/dreame_ctrl s 1 r g
      -> /opt/rlctrl/rl_run_z1.sh
          -> /opt/rlctrl/controller /opt/rlctrl/rknn_model/rl_models_z1/
```

目录分工：

| 路径 | 作用 |
| --- | --- |
| `/opt/rbctrl` | 当前系统正在跑的 rb 本体控制安装版 |
| `/opt/rlctrl` | 当前系统正在跑的 rl 推理安装版 |
| `/opt/rlctrl/rknn_model/rl_models_z1/` | 真机实际加载 `.rknn` policy 的目录 |
| `/home/eame/yyh_lab_walk_run/rbctrl` | rb 开发/对照副本 |
| `/home/eame/yyh_lab_walk_run/rl_ctrl_litehumanoid` | rl 控制源码副本，含 `Agent.cpp`、`FSM/*.cpp`、`build/lib/controller` |

`rl_ctrl_litehumanoid` 的核心逻辑：

```text
main.cpp
  -> Agent agent
  -> agent.loadRknnFiles(argv[1])
  -> agent.start()
  -> agent.spin()
```

`controller` 会扫描传入目录里的 `.rknn`，但不是随便有模型就能用。真正能不能被状态机调用，取决于 `Agent.cpp` 里是否有对应 `policy_xxx` 槽位和 FSM loop。

新板 `~/xinyuzhu/rl` 快照里，`policy_79` 实际不是 840 输入、23 输出，而是 walk 槽位：

| 槽位 | 单帧 obs | history | RKNN 输入 | RKNN 输出 | FSM |
| --- | ---: | ---: | ---: | ---: | --- |
| `policy_79` | 49 | 6 | 294 | 12 | `fsm79Loop` |
| `policy_78` / `policy_87` | 84 | 10 | 840 | 23 | `fsm78Loop` / `fsm87Loop` |

`fsm79Loop` 的单帧 49 维 obs 主要顺序：

```text
odom velocity estimate(3)
base angular velocity + roll/pitch(5)
command(3)
leg joint pos(12)
selected arm pos(2)
leg joint vel(12)
selected arm vel(2)
last actions(14)
foot/ankle features(6)
sin/cos phase(2)
```

这和 IsaacLab 里的 84 维 `DreameEnv.compute_current_observations()` 不一致。若要接本仓库 84→23 的策略，优先看 `policy_78` / `policy_87` 这类 run 槽位，或者改板端 `policy_79` 的维度、history、obs 拼接和 action 解释。

部署新 policy 的最小理解：

```text
model_*.pt checkpoint
  -> 导出 ONNX
  -> 用 rknn-toolkit2 转成 .rknn
  -> 文件名包含目标槽位名（例如 policy_78 / policy_87 / policy_79）
  -> 放到 /opt/rlctrl/rknn_model/rl_models_z1/
  -> 由 /opt/rlctrl/controller 加载
```

注意：

- 3588 上主要是 RKNN runtime，负责跑 `.rknn`，不一定有 ONNX 转 RKNN 的 toolkit。
- 不要直接拿 `model_*.pt` 放板子，它是训练 checkpoint。
- 替换 `/opt/rlctrl` 正在使用的模型前要备份原 `.rknn`，并确认机器人安全状态；不要在机器人未清场、急停不可控时重启服务或切 FSM。

## 导出 RKNN 流程备注

ONNX 转 RKNN 一般放在 x86 主机上做，Linux 或 WSL 都可以。这里用的是 Rockchip 的
`rknn-toolkit2` Python 包；`rknn.load_onnx()`、`rknn.build()`、`rknn.export_rknn()` 不是系统自带
函数，也不是 ONNX 自带函数，而是安装 `rknn-toolkit2` 后由 `rknn.api.RKNN` 类提供的本地 Python API。

基本流程：

```python
from rknn.api import RKNN

rknn = RKNN(verbose=True)

rknn.config(
    target_platform="rk3588",
)

rknn.load_onnx(model="policy.onnx")

rknn.build(
    do_quantization=False,
)

rknn.export_rknn("policy_79.rknn")
rknn.release()
```

建议第一版先用 `do_quantization=False` 跑通 FP16/非量化链路，再考虑 int8 量化。板端通常只需要
`rknn-toolkit-lite2` 或 RKNN runtime 来加载 `.rknn` 推理，不负责把 `.onnx` 转成 `.rknn`。

## 新板快照与部署流程文件对照

当前从新板 `~/xinyuzhu` 拉回的本地快照在：

```text
AAAtmp/xinyuzhu_3588_pull_20260709_225047/
  rb/
  rl/
```

这份快照是“已经编译并部署到板端的运行包 + RL 推理源码”，不是完整的训练/转换工程。对应关系如下：

| 部署流程步骤 | 快照里是否有 | 对应文件/目录 |
| --- | --- | --- |
| 训练得到 `policy.pt` | 没有 | 训练侧产物，不在真机拷贝包里 |
| actor 导出 `policy.onnx` | 没有 | 本仓库侧由 `legged_lab/scripts/play.py` 导出 |
| RKNNToolkit2 转 `policy.rknn` | 没有转换脚本；有结果 | `rl/rknn_model/rl_models_z1/*.rknn` |
| 把 `.rknn` 放进工程资源目录 | 有 | `rl/rknn_model/rl_models_z1/` |
| 加载 RKNN 模型 | 有 | `rl/src/main.cpp` 调 `Agent::loadRknnFiles(argv[1])`；`rl/src/RLCtrl/Agent.cpp` 的 `loadPolicy()` 按文件名匹配 `policy_xx` |
| RKNN runtime 推理封装 | 有 | `rl/src/RLCtrl/MlpRknn.cpp` / `LstmRknn.cpp` 调 `rknn_init`、`rknn_inputs_set`、`rknn_run`、`rknn_outputs_get` |
| 观测预处理、动作缩放 | 有 | 各 `rl/src/RLCtrl/FSM/fsm*.cpp`，例如 `fsm79.cpp` / `fsm87.cpp` |
| 步态/动作状态机 | 有 | `rl/src/RLCtrl/Agent.cpp` 的 `policyLoopEvent()` + `handleFSM()`；具体实现在 `rl/src/RLCtrl/FSM/` |
| CMake 编译 | 有 CMake 工程和已编译结果 | `rl/CMakeLists.txt`、`rl/build/lib/controller`、`rl/build/lib/librlctrl.so` |
| `pull_locomotion.sh` 拉依赖 | 没看到 | 快照不是上游工程完整构建入口，只有板端包和局部源码 |
| 上传 RK3855/RK3588 | 已经发生后的状态 | 当前快照就是从板端拉回来的部署状态 |
| 离线推理闭环/整机运行入口 | 有 | `rl/rl_run_z1.sh` 启动 RL；`rb/run_ctrl.sh` 启动本体控制 `dreame_ctrl` |

`rb` 与 `rl` 的运行分工：

```text
rb/run_ctrl.sh
  -> 配置 multicast / route
  -> 设置 LD_LIBRARY_PATH=./plugin
  -> taskset c0 ./dreame_ctrl ...

rl/rl_run_z1.sh
  -> /opt/rlctrl/controller /opt/rlctrl/rknn_model/rl_models_z1/

rl/src/main.cpp
  -> Agent::loadRknnFiles(model_dir)
  -> Agent::start()
  -> Agent::spin()
```

`rl` 通过 LCM 订阅 `state_estimator`、`leg_control_data`、`waist_control_data`、`arm_control_data`、`lowlevel_command_rl`、`lcm_response`，并发布 `leg_command`、`arm_command`、`waist_command`、`rl_state`。

## 部署全流程 flowchart

```mermaid
flowchart TD
    A["IsaacLab / RSL-RL 训练\n得到 model_*.pt checkpoint"] --> B["导出 actor policy\n生成 exported/policy.pt + exported/policy.onnx\n本仓库: legged_lab/scripts/play.py"]

    B --> C["ONNX 转 RKNN\nx86 Windows / Linux / WSL\nrknn-toolkit2: load_onnx -> build -> export_rknn"]
    C --> D["得到 policy_xx.rknn\n按目标槽位命名\n例: policy_78 / policy_87 / policy_79"]

    D --> E["放入 litecontroller 资源目录\n新板快照: rl/rknn_model/rl_models_z1/"]

    E --> F["修改/确认 RL 控制器源码\n新板快照: rl/src/RLCtrl/"]
    F --> F1["模型加载\nmain.cpp -> Agent::loadRknnFiles\nAgent.cpp -> loadPolicy 按文件名匹配 policy_xx"]
    F --> F2["RKNN runtime 封装\nMlpRknn.cpp / LstmRknn.cpp\nrknn_init / rknn_run / outputs_get"]
    F --> F3["观测预处理 + 动作缩放\nFSM/fsm*.cpp\n拼 obs, history, action_scale, default_dof"]
    F --> F4["步态/动作状态机\nAgent::policyLoopEvent + handleFSM\nFSM/fsm79.cpp, fsm87.cpp, ..."]

    F1 --> G["WSL Ubuntu / Linux 交叉编译\nCMake 生成 aarch64 产物\n新板快照已有: rl/build/lib/controller + librlctrl.so"]
    F2 --> G
    F3 --> G
    F4 --> G

    G --> H["上传到 RK3855/RK3588 板端\n可执行文件 + .rknn + 资源文件\n新板快照就是已上传后的 rb/rl 目录"]

    H --> I["板端离线预真机测试\n电脑网口直连板子\n先只看推理闭环输出是否合理"]
    I --> I1["启动 RL 推理\nrl/rl_run_z1.sh\ncontroller rknn_model/rl_models_z1/"]
    I --> I2["启动本体控制/通信侧\nrb/run_ctrl.sh\n配置 multicast + dreame_ctrl"]

    I1 --> J["LCM 闭环通信\n订阅 state_estimator / leg_control_data / lowlevel_command_rl\n发布 leg_command / arm_command / waist_command / rl_state"]
    I2 --> J

    J --> K{"动作/观测是否合理?\n无爆炸动作、无异常尺度、FSM 切换正常"}
    K -- "否" --> L["回到源码或模型侧排查\nobs 顺序 / history / action scale / joint order / RKNN 输入输出"]
    L --> F
    K -- "是" --> M["部署整机\n接入电机控制器\n上完整机器人真机"]
```

这张图里，新板快照能覆盖的是从 `rl/rknn_model/rl_models_z1/` 往后的板端加载、推理、FSM、CMake 产物和 rb/rl 运行入口；训练、ONNX 导出、RKNN 转换脚本不在这份真机拷贝包里。

## checkpoint `model_16800_best_so_far.pt` 当前状态

本地 checkpoint：

```text
checkpoints/walk_z1_omni_run_seed003_idle20_prior23_best_so_far_20260709_model16800/
  model_16800_best_so_far.pt
  agent.yaml
  env.yaml
  exported_direct/
    policy_actor_840x23.onnx
    policy_actor_840x23.onnx.data
    policy_actor_840x23_opset11.onnx
```

`policy_actor_840x23_opset11.onnx` 已经是单文件 ONNX，检查结果为：

```text
input  obs    [1, 840]
output action [1, 23]
```

当前这台 Windows 环境已有 `torch`、`onnx`、`onnxruntime`，可以做 ONNX 结构检查和 CPU 离线推理；缺 `isaaclab` / `isaacsim`，所以不能直接用标准 `play.py` 重新导出；缺 `rknn-toolkit2`，所以不能直接转 `.rknn`。

对新板快照来说，这个 ONNX 的维度更接近 `policy_78` / `policy_87`：

| 槽位 | 单帧 obs | history | 输入 | 输出 |
| --- | ---: | ---: | ---: | ---: |
| `policy_78` / `policy_87` | 84 | 10 | 840 | 23 |
| `policy_79` | 49 | 6 | 294 | 12 |

所以不要把这个模型命名成 `policy_79*.rknn` 直接丢进去。更合理的是先按 `policy_87*.rknn` 或 `policy_78*.rknn` 接入，并保证目录里同一槽位只保留一个目标模型，避免 `Agent::loadPolicy()` 扫目录时多个同名槽位模型互相覆盖。

上机前必须修/核对的风险点：

- `fsm87.cpp` 的 obs 顺序大体是 `ang_vel(3), projected_gravity(3), command(3), joint_pos_rel(23), joint_vel(23), last_actions(23), sin_phase(2), cos_phase(2), phase_ratio(2)`，和 84 维训练观测形状一致。
- 训练 `env.yaml` 里 `gait_cycle: 1.0`，但新板 `rl/src/RLCtrl/FSM/fsm87.cpp` 里写死 `gait_cycle = 0.8f`；这会改变相位特征，建议先改成 `1.0f` 后重新编译，或者确认训练时最终实际导出确实按 `0.8`。
- 训练和板端都显示 `action_scale = 0.25`，但仍需逐项核对默认关节角、23 个关节顺序、腰/手臂索引、速度单位和符号方向。
