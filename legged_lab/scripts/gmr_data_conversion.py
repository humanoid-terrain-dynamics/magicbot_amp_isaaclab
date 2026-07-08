"""pkl → motion_amp JSON txt.

GMR 等工具存的 `.pkl` 常为 joblib+numpy 格式：`pickle.load` 失败时用 `joblib.load`。

`--output_fps 30`：由源帧率（如 pkl 内 `frame_rate=120`）重采样到目标帧率，`FrameDuration=1/output_fps`。
"""

from __future__ import annotations

import argparse
import pickle

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


def _load_motion(path: str):
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            import joblib

            return joblib.load(path)


from legged_lab.assets.dreame_lite.dreame import Z1_23DOF_LEG_JOINT_INDICES

# GMR ``link_body_list[1:]`` order → Z2 policy / URDF order (legs → waist → head → arms).
_GMR_JOINT_NAMES_Z2 = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "head_pitch_joint",
    "head_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

Z2_URDF_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "head_pitch_joint",
    "head_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

GMR_TO_Z2_INDEX = [_GMR_JOINT_NAMES_Z2.index(n) for n in Z2_URDF_JOINT_NAMES]


def _normalize_motion_dict(raw) -> dict:
    if not isinstance(raw, dict):
        raise TypeError(f"Expected dict in pkl, got {type(raw)}")
    d = dict(raw)
    if "root_pos" not in d and "BASE_POS" in d:
        d["root_pos"] = d["BASE_POS"]
    if "dof_pos" not in d and "JOINT_POS" in d:
        d["dof_pos"] = d["JOINT_POS"]
    if "root_rot" not in d and "BASE_ROT" in d:
        d["root_rot"] = d["BASE_ROT"]
    return d


def _reorder_dof_for_robot(dof_pos: np.ndarray, robot: str) -> np.ndarray:
    if robot == "z1":
        return dof_pos
    if robot == "z1_12dof":
        if dof_pos.shape[1] == 12:
            return dof_pos
        if dof_pos.shape[1] != 23:
            raise ValueError(f"z1_12dof expects 12 or 23 DoF input, got {dof_pos.shape[1]}")
        return dof_pos[:, Z1_23DOF_LEG_JOINT_INDICES]
    if robot != "z2":
        raise ValueError(f"Unknown robot {robot!r}, expected 'z1' or 'z2'")
    if dof_pos.shape[1] != 31:
        raise ValueError(f"Z2 expects 31 DoF, got {dof_pos.shape[1]}")
    return dof_pos[:, GMR_TO_Z2_INDEX]


def _savgol_time_series(arr: np.ndarray, window: int, poly: int) -> np.ndarray:
    n = arr.shape[0]
    if window < 3 or n < window:
        return arr
    w = window if window % 2 == 1 else window + 1
    w = min(w, n if n % 2 == 1 else n - 1)
    if w < 3:
        return arr
    p = min(poly, w - 1)
    return savgol_filter(arr, w, p, axis=0, mode="interp")


def _vel_from_pos_euler(
    root_pos: np.ndarray,
    euler: np.ndarray,
    dof_pos: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """root_pos, euler, dof_pos 长度均为 M；写出 M-1 行：位置取[:-1]，速度为前向差分。"""
    root_lin_vel = (root_pos[1:] - root_pos[:-1]) / dt
    quat_prev = Rotation.from_euler("XYZ", euler[:-1], degrees=False).as_quat()
    quat_next = Rotation.from_euler("XYZ", euler[1:], degrees=False).as_quat()
    rot_prev = Rotation.from_quat(quat_prev)
    rot_next = Rotation.from_quat(quat_next)
    root_ang_vel = (rot_prev.inv() * rot_next).as_rotvec() / dt
    dof_vel = (dof_pos[1:] - dof_pos[:-1]) / dt
    return root_pos[:-1], euler[:-1], dof_pos[:-1], root_lin_vel, root_ang_vel, dof_vel


def convert_pkl_to_custom(
    input_pkl: str,
    output_txt: str,
    fps: float | None,
    smooth_window: int = 9,
    smooth_poly: int = 2,
    output_fps: float | None = None,
    robot: str = "z1",
) -> None:
    motion_data = _normalize_motion_dict(_load_motion(input_pkl))
    sw = smooth_window

    root_pos = np.asarray(motion_data["root_pos"], dtype=np.float64)
    root_rot_xyzw = np.asarray(motion_data["root_rot"], dtype=np.float64)
    dof_pos = _reorder_dof_for_robot(np.asarray(motion_data["dof_pos"], dtype=np.float64), robot)
    n_full = root_pos.shape[0]

    root_rot_wxyz = root_rot_xyzw[:, [3, 0, 1, 2]]

    file_fps = motion_data.get("frame_rate")
    if file_fps is None:
        file_fps = motion_data.get("fps")
    src_fps = float(file_fps) if file_fps is not None else float(fps if fps is not None else 30.0)
    dt_src = 1.0 / src_fps
    t_src = np.arange(n_full, dtype=np.float64) * dt_src

    euler_full = Rotation.from_quat(root_rot_wxyz[:, [1, 2, 3, 0]]).as_euler("XYZ", degrees=False)
    euler_full = np.unwrap(euler_full, axis=0)

    target_fps = float(output_fps) if output_fps is not None else src_fps
    dt_out = 1.0 / target_fps

    use_embedded_vel = (
        output_fps is None
        and motion_data.get("root_lin_vel") is not None
        and motion_data.get("root_ang_vel") is not None
        and motion_data.get("dof_vel") is not None
        and np.asarray(motion_data["root_lin_vel"]).shape[0] == n_full
    )

    if output_fps is not None and abs(target_fps - src_fps) > 1e-6:
        t_end = t_src[-1]
        t_out = np.arange(0.0, t_end + 1e-12, dt_out)
        if t_out.size < 2:
            raise ValueError("重采样后帧数过少，请降低 output_fps 或检查轨迹长度")

        f_p = interp1d(t_src, root_pos, axis=0, kind="linear", fill_value="extrapolate")
        f_e = interp1d(t_src, euler_full, axis=0, kind="linear", fill_value="extrapolate")
        f_d = interp1d(t_src, dof_pos, axis=0, kind="linear", fill_value="extrapolate")
        root_pos_w = f_p(t_out)
        euler_w = f_e(t_out)
        dof_pos_w = f_d(t_out)

        if smooth_window >= 3 and src_fps > 1e-6:
            sw = max(3, int(round(smooth_window * (target_fps / src_fps))) | 1)

        if smooth_window >= 3:
            dof_pos_w = _savgol_time_series(dof_pos_w, sw, smooth_poly)
            euler_w = _savgol_time_series(euler_w, sw, smooth_poly)

        root_pos_o, euler_o, dof_pos_o, root_lin_vel, root_ang_vel, dof_vel = _vel_from_pos_euler(
            root_pos_w, euler_w, dof_pos_w, dt_out
        )
        eff_fps = target_fps
    elif use_embedded_vel:
        root_lin_vel = np.asarray(motion_data["root_lin_vel"], dtype=np.float64)[:-1]
        root_ang_vel = np.asarray(motion_data["root_ang_vel"], dtype=np.float64)[:-1]
        dof_vel = np.asarray(motion_data["dof_vel"], dtype=np.float64)[:-1]
        euler_o = euler_full[:-1]
        root_pos_o = root_pos[:-1]
        dof_pos_o = dof_pos[:-1]

        if smooth_window >= 3:
            dof_s = _savgol_time_series(dof_pos.copy(), sw, smooth_poly)
            dof_vel = (dof_s[1:] - dof_s[:-1]) / dt_src
            dof_pos_o = dof_s[:-1]
            euler_s = _savgol_time_series(euler_full.copy(), sw, smooth_poly)
            euler_o = euler_s[:-1]
        eff_fps = src_fps
    else:
        root_pos_o, euler_o, dof_pos_o, root_lin_vel, root_ang_vel, dof_vel = _vel_from_pos_euler(
            root_pos, euler_full, dof_pos, dt_src
        )
        if smooth_window >= 3:
            dof_s = _savgol_time_series(dof_pos.copy(), sw, smooth_poly)
            dof_vel = (dof_s[1:] - dof_s[:-1]) / dt_src
            dof_pos_o = dof_s[:-1]
            euler_s = _savgol_time_series(euler_full.copy(), sw, smooth_poly)
            euler_o = euler_s[:-1]
        eff_fps = src_fps

    data_output = np.concatenate(
        (root_pos_o, euler_o, dof_pos_o, root_lin_vel, root_ang_vel, dof_vel),
        axis=1,
    )

    np.savetxt(output_txt, data_output, fmt="%f", delimiter=", ")
    with open(output_txt, encoding="utf-8") as f:
        frames_data = f.readlines()

    frames_data_len = len(frames_data)
    frame_duration = 1.0 / eff_fps
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write("{\n")
        f.write('"LoopMode": "Wrap",\n')
        f.write(f'"FrameDuration": {frame_duration:.6f},\n')
        f.write('"EnableCycleOffsetPosition": true,\n')
        f.write('"EnableCycleOffsetRotation": true,\n')
        f.write('"MotionWeight": 0.5,\n\n')
        f.write('"Frames":\n[\n')

        for i, line in enumerate(frames_data):
            line_start_str = "  ["
            if i == frames_data_len - 1:
                f.write(line_start_str + line.rstrip() + "]\n")
            else:
                f.write(line_start_str + line.rstrip() + "],\n")

        f.write("]\n}")
    note = f"smooth_window={sw}" if smooth_window >= 3 else "no Savitzky–Golay"
    frame_dim = int(data_output.shape[1])
    print(
        f"✅ Successfully converted {input_pkl} → {output_txt} "
        f"(robot={robot}, frame_dim={frame_dim}, FrameDuration={frame_duration:.6f}s, "
        f"output_fps={eff_fps:g}, src_fps={src_fps:g}, {note})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="pkl（含 joblib）→ motion_amp JSON txt")
    parser.add_argument("--input_pkl", type=str, required=True)
    parser.add_argument("--output_txt", type=str, required=True)
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="仅当 pkl 无 `frame_rate` 时用作源采样率。",
    )
    parser.add_argument(
        "--output_fps",
        type=float,
        default=None,
        help="写出 JSON 的帧率（如 30 → 30Hz，FrameDuration≈0.033333）。不设则与源相同。",
    )
    parser.add_argument("--smooth_window", type=int, default=9, help="0 关闭；重采样时窗口会按 fps 比例缩放")
    parser.add_argument("--smooth_poly", type=int, default=2)
    parser.add_argument(
        "--robot",
        type=str,
        default="z1",
        choices=("z1", "z1_12dof", "z2"),
        help="z1_12dof: keep only 12 leg joints; z2: GMR 31 → Z2 URDF order.",
    )
    args = parser.parse_args()

    convert_pkl_to_custom(
        args.input_pkl,
        args.output_txt,
        args.fps,
        smooth_window=args.smooth_window,
        smooth_poly=args.smooth_poly,
        output_fps=args.output_fps,
        robot=args.robot,
    )
