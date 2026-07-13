# MagicBot XS 技术说明报告

生成日期：2026-07-12  
目录：`magicbot-XS/`

## 1. 概述

`magicbot-XS/` 是 MagicBot XS 15 自由度机器人的本地资产与动作数据预处理工作区。它不直接注册 IsaacLab 训练任务；训练任务在主工程的 `legged_lab/envs/dreame/xs_run_cfg.py` 中定义。该目录主要用于：

1. 保存 XS 机器人的 URDF、STL mesh、关节顺序配置和 MuJoCo 浮动基模型。
2. 用 MuJoCo/Tkinter 可视化 retarget 后的 `.pkl` 动作捕捉片段。
3. 从大量原始 `.pkl` 中筛选、平滑、裁剪出少量可训练动作片段，再交给主工程转换为 AMP `.txt` 数据。

最终训练链路为：

```text
原始 mocap PKL
  -> magicbot-XS/save_picks_to_motions.py
  -> magicbot-XS/motions/*_trim_*.pkl
  -> legged_lab/scripts/prepare_xs_amp_from_pkl.py
  -> legged_lab/envs/dreame/datasets/motion_amp_expert/xs_run/*.txt
  -> legged_lab/envs/dreame/xs_run_cfg.py 显式加载
```

## 2. 机器人模型

XS 是 15-DoF humanoid，浮动基 root link 为 `pelvis`。关节组成如下：

```text
左右腿：hip_yaw / hip_roll / hip_pitch / knee_pitch / ankle_pitch，共 10 DoF
腰部：waist_yaw，共 1 DoF
左右臂：shoulder_pitch / elbow_pitch，共 4 DoF
```

关键文件：

| 文件 | 作用 |
| --- | --- |
| `urdf/MagicBot_XS_202605-V02.urdf` | XS 原始 URDF |
| `meshes/*.STL` | 16 个 link 的可视化 mesh |
| `config/joint_names_MagicBot_XS_202605-V02.yaml` | PKL / MuJoCo / IsaacLab 对齐用关节顺序 |
| `mjcf/MagicBot_XS_floating.xml` | 由 URDF 生成的 MuJoCo 浮动基模型，`nq = 7 + 15 = 22` |
| `mjcf/build_floating_mjcf.py` | 重新生成浮动基 MJCF 的脚本 |

原始 URDF 在 MuJoCo 中是 fixed-base，不适合查看位移动作。因此本目录额外生成了带 free joint 的 `MagicBot_XS_floating.xml`，用于播放 mocap PKL 时显示机器人在地面上移动。

## 3. PKL 数据格式

当前 XS PKL 按 Python dict 保存，主要字段为：

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `root_pos` | `(N, 3)` | 世界系 pelvis 平移 |
| `root_rot` | `(N, 4)` | root 四元数，存储顺序为 `xyzw` |
| `dof_pos` | `(N, 15)` | 15 个关节角，顺序必须匹配 XS URDF 声明顺序 |
| `fps` | scalar | 源数据帧率，当前选中片段来自 240 Hz |
| `local_body_pos` | `(N, 16, 3)` | 各 link 相对 pelvis 的位置，用于 AMP end-effector 特征 |
| `link_body_list` | list | `local_body_pos` 第二维对应的 link 名称 |

注意：MuJoCo 的 `qpos[3:7]` 使用 `wxyz` 四元数顺序，所以可视化脚本加载 PKL 时会将 `root_rot` 从 `xyzw` 转为 `wxyz`。

## 4. 可视化与只读筛选

### `vis_pkl_dataset_xs.py`

用途：交互式查看 PKL 动作片段。

```bash
python vis_pkl_dataset_xs.py --pkl_folder <source-pkl-dir>
python vis_pkl_dataset_xs.py --pkl_folder <source-pkl-dir> --decimate 4 --smooth 24
```

其中：

- `--decimate 4`：播放时每 4 帧取 1 帧；240 Hz 源数据约等效为 60 Hz 预览。
- `--smooth 24`：只用于预览，不修改 PKL 文件。
- 运行时按 `S` 可在 raw / smoothed 之间切换。

### `analyze_xs_clips.py`

用途：对所有 PKL 做只读指标统计，帮助判断高速、转弯、后退等类别。

```bash
python analyze_xs_clips.py --pkl_folder <source-pkl-dir> --smooth 24 --target_fps 60
```

### `pick_xs_clips.py`

用途：在每个 clip 内滑动 3.0 到 5.0 秒窗口，分别为三类动作打分：

- `HIGH_SPEED`：高速直线跑，要求净 yaw 小、后退比例低、速度高。
- `YAW_CURVE`：带明显转向的高速曲线跑。
- `BACKWARD`：低速纯后退。

```bash
python pick_xs_clips.py --pkl_folder <source-pkl-dir> --smooth 24 --target_fps 30 --top 8
```

它只打印候选窗口，不保存文件。真正写文件的是 `save_picks_to_motions.py`。

## 5. 平滑机制

XS 当前使用的是简单的 **box filter / moving average filter**，不是 Butterworth、Savitzky-Golay、Kalman，也不是物理约束优化。

核心代码逻辑在 `save_picks_to_motions.py`：

```python
kernel = np.ones(window) / window
np.convolve(col, kernel, mode="same")
```

也就是对每个标量通道做固定窗口均值滤波。当前配置：

```python
SMOOTH_WINDOW = 24
TARGET_FPS = 60.0
```

源 PKL 多数为 240 Hz，所以 24 帧约等于 0.1 秒窗口。每一帧的关节角或 root 位置会被替换为附近约 100 ms 窗口的平均值。

被平滑的通道：

| 通道 | 处理方式 |
| --- | --- |
| `root_pos` | x/y/z 分量分别做 moving average |
| `dof_pos` | 每个关节角独立做 moving average |
| `local_body_pos` | 如果存在，则每个 body 的 x/y/z 分量分别平滑 |
| `root_rot` | 先 `xyzw -> wxyz`，四元数分量直接均值滤波，再归一化；保存前转回 `xyzw` |

处理顺序：

```text
加载完整源 PKL
  -> 在源帧率下平滑整段 clip
  -> 按 PICKS 中的 start_s / end_s 截取窗口
  -> decimate 到 60 Hz
  -> 保存新的 trimmed PKL
```

这样做的好处是：先低通再降采样，相当于一个简单 anti-aliasing 步骤；同时先平滑整段再裁剪，可减少 `np.convolve(..., mode="same")` 在窗口边界带来的边缘效应。

局限：

- 四元数平滑是分量均值 + 归一化，不是严格的 SLERP / SO(3) 滤波。
- box filter 会抹平尖锐动作，高速摆腿的峰值会被削弱。
- `mode="same"` 在源 clip 开头和结尾仍有边缘效应；如果 pick 靠近原始 clip 边界，需要人工检查。
- 当前滤波不是物理一致性优化，不保证速度、接触、足端轨迹完全动力学合理。

## 6. 当前已选动作片段

当前 `magicbot-XS/motions/` 下实际存在并用于后续转换的 smoothed/trimmed PKL 为 5 条：

| 文件 | 类型 | 源 FPS | 输出帧数 | 时长 |
| --- | --- | ---: | ---: | ---: |
| `TEST01_FULL_004_YU_trim_3500_6500.pkl` | high_speed | 240 | 180 | 3.00 s |
| `TEST01_FULL_001_YU_trim_2270_5770.pkl` | high_speed | 240 | 210 | 3.50 s |
| `GO_FOWARD_FULLRUN_240HZ_001_YU_trim_4000_6500.pkl` | high_speed | 240 | 150 | 2.50 s |
| `SIT_RUN_CICLE_240HZ_006_YU_trim_2930_7430.pkl` | yaw_curve | 240 | 270 | 4.50 s |
| `GO_BACK_240HZ_001_YU_trim_2000_5000.pkl` | backward | 240 | 180 | 3.00 s |

`TURNLEFT_9MM_240HZ_005_YU.pkl` 曾经作为候选出现，但当前实际文件、manifest 和训练配置中都不使用它。

## 7. 从 PKL 到 AMP `.txt`

转换脚本：

```bash
python legged_lab/scripts/prepare_xs_amp_from_pkl.py \
  --input_pkl magicbot-XS/motions/*.pkl \
  --output_fps 60
```

输出目录：

```text
legged_lab/envs/dreame/datasets/motion_amp_expert/xs_run/
legged_lab/envs/dreame/datasets/motion_visualization/xs_run/
```

AMP expert 每帧为 52 维：

```text
pos_part(17) + vel_part(17) + ee_part(18)
```

XS 当前 end-effector 名称：

```text
left_elbow_pitch_link
right_elbow_pitch_link
left_ankle_pitch_link
right_ankle_pitch_link
left_knee_pitch_link
right_knee_pitch_link
```

## 8. 训练侧使用哪些文件

`xs_run` 不是 glob 自动加载全部文件，而是在 `legged_lab/envs/dreame/xs_run_cfg.py` 中显式列出：

```python
_XS_RUN_CLIPS = [
    "GO_FOWARD_FULLRUN_240HZ_001_YU_trim_4000_6500.txt",
    "TEST01_FULL_001_YU_trim_2270_5770.txt",
    "TEST01_FULL_004_YU_trim_3500_6500.txt",
    "SIT_RUN_CICLE_240HZ_006_YU_trim_2930_7430.txt",
    "GO_BACK_240HZ_001_YU_trim_2000_5000.txt",
]
```

因此，向 `motion_amp_expert/xs_run/` 中随便加入 `.txt` 不会自动参与 XS 训练；必须同步修改 `_XS_RUN_CLIPS` 才会被训练使用。

## 9. 推荐交付说明

如果把整个 `magicbot-XS/` 发给同事，建议说明：

1. `motions/` 里是已经平滑、裁剪、降采样到 60 Hz 的当前选中 PKL。
2. `vis_pkl_dataset_xs.py --smooth` 只是预览，不会保存。
3. 真正改动输出 PKL 的脚本是 `save_picks_to_motions.py`。
4. 如果要重新选片段，先跑 `analyze_xs_clips.py` 和 `pick_xs_clips.py`，再人工修改 `PICKS`。
5. 如果要进入 IsaacLab AMP 训练，需要再运行 `prepare_xs_amp_from_pkl.py`，并确认 `xs_run_cfg.py` 的 `_XS_RUN_CLIPS` 列表包含对应 `.txt` 文件名。

## 10. 快速命令汇总

```bash
# 1. 查看原始 PKL，预览平滑效果
python magicbot-XS/vis_pkl_dataset_xs.py --pkl_folder <source-pkl-dir> --decimate 4 --smooth 24

# 2. 统计所有源 PKL 指标
python magicbot-XS/analyze_xs_clips.py --pkl_folder <source-pkl-dir> --smooth 24 --target_fps 60

# 3. 自动打分候选窗口
python magicbot-XS/pick_xs_clips.py --pkl_folder <source-pkl-dir> --smooth 24 --target_fps 30 --top 8

# 4. 根据 save_picks_to_motions.py 中的 PICKS 写出 smoothed/trimmed PKL
python magicbot-XS/save_picks_to_motions.py --src_folder <source-pkl-dir>

# 5. 转成 IsaacLab AMP expert/display .txt
python legged_lab/scripts/prepare_xs_amp_from_pkl.py --input_pkl magicbot-XS/motions/*.pkl --output_fps 60
```
