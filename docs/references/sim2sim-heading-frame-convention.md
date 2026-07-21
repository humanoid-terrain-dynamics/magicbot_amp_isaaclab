# Sim2Sim 中 `vx / vy / wz` 的正确朝向参考系

本文整理 `legged_lab/scripts/z1/_sim2sim_core.py` 中速度/偏航显示应采用的参考系，
用于提交 GitHub 更正时直接引用。

## 1. 目标

对于 `sim2sim` 叠字、日志和人工检查，推荐把三个量明确区分为：

- `vx`：机器人朝向参考系下的前向线速度
- `vy`：机器人朝向参考系下的侧向线速度
- `wz`：机体根部绕世界竖直轴的偏航角速度

其中：

- `vx / vy` 负责描述“相对机器人朝向”的平面运动
- `wz` 负责描述“机体本身在转向”

如果还想描述“整条轨迹是否在画圈”，那应当另行定义 `traj_wz` 或
`path_turn_rate`，不要与命令/策略语义里的 `wz` 混用。

## 2. 当前 sim2sim 的问题

当前 `z1` sim2sim 的 `_measured_velocity()` 为：

```python
vx_vy = np.array(self.data.qvel[self._free_dof_base:self._free_dof_base + 2], dtype=np.float64)
wz = float(self.data.qvel[self._free_dof_base + 5])
return np.array([vx_vy[0], vx_vy[1], wz], dtype=np.float64)
```

问题在于：

- `wz` 基本是合理的：它表示浮动基座绕世界竖直轴的偏航角速度
- 但 `vx / vy` 只是世界坐标系里的平面速度分量，不是机器人朝向参考系

这会导致：

- 机器人转身后，显示出来的 `vx / vy` 不再对应“前进/横移”
- 与训练中的速度命令语义不一致
- 叠字显示会误导人工检查

## 3. 与训练语义对齐的正确版本

训练侧的线速度跟踪本身就是“先取世界线速度，再按 root yaw 旋回朝向系”。
参考：

- `legged_lab/mdp/rewards.py`
- `track_lin_vel_xy_yaw_frame_exp()`
- `track_lin_vel_x_yaw_frame_exp()`
- `lin_vel_x_command_error_l2()`
- `lin_vel_y_command_error_l2()`

这些实现都遵循同一个逻辑：

1. 取根部世界线速度 `root_lin_vel_w`
2. 只保留 root 的 yaw 朝向
3. 把世界线速度旋到 yaw-frame
4. 在该参考系下解释 `vx / vy`

而偏航角速度跟踪使用的是根部的 `root_ang_vel_w[:, 2]`。

因此，面向 `sim2sim` 显示/记录时，推荐定义如下。

## 4. 推荐定义

### 4.1 `vx / vy`

先由 root 四元数提取 yaw，仅构造平面朝向基：

- `forward_xy`：机器人朝前方向在世界平面上的单位向量
- `left_xy`：机器人左侧方向在世界平面上的单位向量

然后把世界平面速度投影到该基底上：

```text
vx = dot(v_world_xy, forward_xy)
vy = dot(v_world_xy, left_xy)
```

其中 `v_world_xy` 推荐直接取根部/基座的世界平面线速度。

这一定义下：

- `vx > 0` 表示朝机器人当前朝向前进
- `vx < 0` 表示后退
- `vy > 0` 表示向左侧移
- `vy < 0` 表示向右侧移

### 4.2 `wz`

`wz` 推荐保留为根部偏航角速度：

```text
wz = root_ang_vel_w_z
```

等价地，也可写成：

```text
wz = d(yaw_root) / dt
```

这一定义更适合：

- 与命令 `command[..., 2]` 对齐
- 与训练 reward 对齐
- 与 sim2sim 键盘命令 `U / O` 的语义对齐

## 5. 不应混为 `wz` 的量

如果关心的是“机器人虽然 pelvis 不转，但整条路径在绕圈”，那是另外一个量：

```text
traj_wz = d(atan2(v_com_y, v_com_x)) / dt
```

这里的 `v_com` 可以来自整机 CoM 的世界速度。

这个量适合命名为：

- `traj_wz`
- `path_turn_rate`
- `trajectory_heading_rate`

但不建议直接命名为 `wz`，否则会与策略命令/训练奖励中的偏航角速度概念冲突。

## 6. 建议的 sim2sim 展示语义

推荐把 `sim2sim` 叠字和日志中的测量量统一成：

```text
meas: vx=<root-yaw-frame forward speed>
      vy=<root-yaw-frame lateral speed>
      wz=<root yaw rate about world vertical>
```

如果需要额外分析轨迹绕圈，可以补充第二行或调试字段：

```text
traj_wz=<trajectory turn rate>
```

而不是替换主显示里的 `wz`。

## 7. 对 `_measured_velocity()` 的更正建议

伪代码如下：

```python
def _measured_velocity(self) -> np.ndarray:
    if self._free_dof_base is None:
        return np.zeros(3, dtype=np.float64)

    v_world = np.array(
        self.data.qvel[self._free_dof_base:self._free_dof_base + 3],
        dtype=np.float64,
    )
    quat_wxyz = np.array(self.data.qpos[3:7], dtype=np.float64)
    q = quat_wxyz / (np.linalg.norm(quat_wxyz) + 1e-12)
    yaw = _quat_yaw(q)
    c = np.cos(yaw)
    s = np.sin(yaw)

    vx = c * v_world[0] + s * v_world[1]
    vy = -s * v_world[0] + c * v_world[1]
    wz = float(self.data.qvel[self._free_dof_base + 5])
    return np.array([vx, vy, wz], dtype=np.float64)
```

## 8. 一句话结论

对于 `sim2sim`：

- `vx / vy` 应该是 **root yaw 参考系下的平面线速度**
- `wz` 应该是 **root 的偏航角速度**
- “轨迹在画圈”应作为 **单独的轨迹指标**，不要直接拿来替代 `wz`
