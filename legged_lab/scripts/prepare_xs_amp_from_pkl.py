#!/usr/bin/env python3
"""Prepare XS AMP expert .txt clips from smoothed PKL motion captures.

Input PKL format (60 Hz, 15-DoF MagicBot XS):
    root_pos:        (N, 3)  world-frame pelvis translation
    root_rot:        (N, 4)  quaternion xyzw (scipy convention)
    dof_pos:         (N, 15) joint angles in URDF declaration order
    fps:             float   ~60 Hz
    local_body_pos:  (N, 16, 3)  body positions relative to pelvis (root-frame)
    link_body_list:  list[str]   body name at each index

Output AMP expert .txt format (JSON, per-frame = 52 dims):
    [pos_part(17)] + [vel_part(17)] + [ee_part(18)]

    pos_part = [right_arm(2), left_arm(2), right_leg(5), left_leg(5), waist(1), torso_rp(2)]
    vel_part = [right_arm_vel(2), left_arm_vel(2), right_leg_vel(5), left_leg_vel(5),
                waist_vel(1), torso_ang_vel_xy(2)]
    ee_part  = 6 end-effectors x 3 = [elbow_l, elbow_r, ankle_l, ankle_r, knee_l, knee_r]

Usage:
    python legged_lab/scripts/prepare_xs_amp_from_pkl.py \\
        --input_pkl magicbot-XS/motions/*.pkl \\
        --output_fps 60
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

# XS URDF joint declaration order (matches xs.py XS_URDF_JOINT_NAMES).
XS_JOINT_NAMES = [
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_elbow_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_elbow_pitch_joint",
]

# AMP joint order: right_arm, left_arm, right_leg, left_leg, waist.
RIGHT_ARM = ["right_shoulder_pitch_joint", "right_elbow_pitch_joint"]
LEFT_ARM = ["left_shoulder_pitch_joint", "left_elbow_pitch_joint"]
RIGHT_LEG = ["right_hip_yaw_joint", "right_hip_roll_joint", "right_hip_pitch_joint",
             "right_knee_pitch_joint", "right_ankle_pitch_joint"]
LEFT_LEG = ["left_hip_yaw_joint", "left_hip_roll_joint", "left_hip_pitch_joint",
            "left_knee_pitch_joint", "left_ankle_pitch_joint"]
WAIST = ["waist_yaw_joint"]

AMP_JOINT_ORDER = RIGHT_ARM + LEFT_ARM + RIGHT_LEG + LEFT_LEG + WAIST
AMP_JOINT_SIZE = len(AMP_JOINT_ORDER) + 2  # +2 for torso roll/pitch = 17

# EE body names (must match cfg.robot.amp_end_effector_body_names order).
AMP_EE_BODY_NAMES = [
    "left_elbow_pitch_link",
    "right_elbow_pitch_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_knee_pitch_link",
    "right_knee_pitch_link",
]
AMP_EE_SIZE = len(AMP_EE_BODY_NAMES) * 3  # 18


def _joint_indices(joint_names: list[str]) -> np.ndarray:
    """Indices of the given joint names into the XS URDF order."""
    return np.array([XS_JOINT_NAMES.index(n) for n in joint_names], dtype=np.int32)


def _roll_pitch_from_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    qw = quat_wxyz[:, 0]
    qx = quat_wxyz[:, 1]
    qy = quat_wxyz[:, 2]
    qz = quat_wxyz[:, 3]
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    return np.stack([roll, pitch], axis=1)


def _resample(
    root_pos: np.ndarray,
    root_rot_xyzw: np.ndarray,
    dof_pos: np.ndarray,
    local_body_pos: np.ndarray,
    src_fps: float,
    output_fps: float,
) -> tuple[np.ndarray, ...]:
    """Resample all arrays to output_fps via linear interpolation + quaternion slerp."""
    n_src = root_pos.shape[0]
    if n_src < 2:
        raise ValueError("Need at least 2 source frames")

    t_src = np.arange(n_src, dtype=np.float64) / src_fps
    dt_out = 1.0 / output_fps
    t_out = np.arange(0.0, t_src[-1] + 1e-12, dt_out, dtype=np.float64)
    if t_out.shape[0] < 2:
        raise ValueError("Too few frames after resampling")

    root_pos_rs = interp1d(t_src, root_pos, axis=0, kind="linear")(t_out)
    dof_pos_rs = interp1d(t_src, dof_pos, axis=0, kind="linear")(t_out)
    body_pos_rs = interp1d(t_src, local_body_pos, axis=0, kind="linear")(t_out)
    quat_rs = Slerp(t_src, Rotation.from_quat(root_rot_xyzw))(t_out).as_quat()

    return root_pos_rs, quat_rs, dof_pos_rs, body_pos_rs, dt_out


def _compute_velocities(
    root_rot_xyzw: np.ndarray,
    dof_pos: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Finite-difference angular velocity (body-frame xy) and joint velocity."""
    # Root angular velocity in body frame.
    rot_prev = Rotation.from_quat(root_rot_xyzw[:-1])
    rot_next = Rotation.from_quat(root_rot_xyzw[1:])
    delta_rot = rot_prev.inv() * rot_next
    ang_vel = delta_rot.as_rotvec() / dt  # (N-1, 3) body-frame

    # Joint velocity.
    dof_vel = (dof_pos[1:] - dof_pos[:-1]) / dt

    return ang_vel[:, :2], dof_vel


def _build_expert_frames(
    dof_pos: np.ndarray,
    body_pos: np.ndarray,
    torso_rp: np.ndarray,
    torso_ang_vel_xy: np.ndarray,
    dof_vel: np.ndarray,
    body_indices: dict[str, int],
) -> np.ndarray:
    """Assemble AMP expert frames: [pos(17), vel(17), ee(18)] per timestep."""
    n_frames = dof_pos.shape[0] - 1  # velocities have N-1 frames
    expert = np.zeros((n_frames, AMP_JOINT_SIZE * 2 + AMP_EE_SIZE), dtype=np.float64)

    arm_r_idx = _joint_indices(RIGHT_ARM)
    arm_l_idx = _joint_indices(LEFT_ARM)
    leg_r_idx = _joint_indices(RIGHT_LEG)
    leg_l_idx = _joint_indices(LEFT_LEG)
    waist_idx = _joint_indices(WAIST)

    for i in range(n_frames):
        pos_part = np.concatenate([
            dof_pos[i, arm_r_idx],
            dof_pos[i, arm_l_idx],
            dof_pos[i, leg_r_idx],
            dof_pos[i, leg_l_idx],
            dof_pos[i, waist_idx],
            torso_rp[i],
        ])
        vel_part = np.concatenate([
            dof_vel[i, arm_r_idx],
            dof_vel[i, arm_l_idx],
            dof_vel[i, leg_r_idx],
            dof_vel[i, leg_l_idx],
            dof_vel[i, waist_idx],
            torso_ang_vel_xy[i],
        ])
        # EE positions: local_body_pos is already root-relative.
        ee_positions = []
        for name in AMP_EE_BODY_NAMES:
            ee_positions.append(body_pos[i, body_indices[name]])
        ee_part = np.concatenate(ee_positions)

        expert[i] = np.concatenate([pos_part, vel_part, ee_part])

    return expert


def _build_visualization_frames(
    root_pos: np.ndarray,
    root_rot_xyzw: np.ndarray,
    dof_pos: np.ndarray,
    root_ang_vel: np.ndarray,
    dof_vel: np.ndarray,
) -> np.ndarray:
    """Visualization format: [root_pos(3), root_euler(3), dof(15), root_lin_vel(3), root_ang_vel(3), dof_vel(15)]."""
    n_frames = root_pos.shape[0] - 1
    root_euler = Rotation.from_quat(root_rot_xyzw[:-1]).as_euler("XYZ", degrees=False)
    return np.concatenate([
        root_pos[:-1],
        root_euler,
        dof_pos[:-1],
        np.zeros((n_frames, 3)),  # root_lin_vel placeholder (not needed for viz)
        root_ang_vel,
        dof_vel,
    ], axis=1)


def _write_json(path: Path, meta: dict, frames: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(meta)
    payload["Frames"] = frames.tolist()
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def convert_one(input_pkl: Path, expert_path: Path, viz_path: Path, output_fps: float) -> dict:
    with open(input_pkl, "rb") as f:
        raw = pickle.load(f)

    root_pos = np.asarray(raw["root_pos"], dtype=np.float64)
    root_rot_xyzw = np.asarray(raw["root_rot"], dtype=np.float64)
    dof_pos = np.asarray(raw["dof_pos"], dtype=np.float64)
    local_body_pos = np.asarray(raw["local_body_pos"], dtype=np.float64)
    link_body_list = list(raw["link_body_list"])

    src_fps = float(raw.get("fps", raw.get("frame_rate", 60.0)))
    if hasattr(src_fps, "item"):
        src_fps = src_fps.item()
    src_fps = float(src_fps or 60.0)

    # Build body name → index map.
    body_indices = {name: idx for idx, name in enumerate(link_body_list)}

    # Verify EE bodies exist.
    missing = [n for n in AMP_EE_BODY_NAMES if n not in body_indices]
    if missing:
        raise ValueError(f"PKL {input_pkl.name} missing bodies: {missing}")

    # Resample.
    root_pos_rs, quat_rs, dof_pos_rs, body_pos_rs, dt_out = _resample(
        root_pos, root_rot_xyzw, dof_pos, local_body_pos, src_fps, output_fps
    )

    # Compute velocities.
    torso_ang_vel_xy, dof_vel = _compute_velocities(quat_rs, dof_pos_rs, dt_out)

    # Torso roll/pitch.
    quat_wxyz = quat_rs[:, [3, 0, 1, 2]]
    torso_rp = _roll_pitch_from_quat_wxyz(quat_wxyz)[:-1]  # N-1 frames (match velocities)

    # Build frames.
    expert_frames = _build_expert_frames(
        dof_pos_rs, body_pos_rs, torso_rp, torso_ang_vel_xy, dof_vel, body_indices
    )
    viz_frames = _build_visualization_frames(
        root_pos_rs, quat_rs, dof_pos_rs, torso_ang_vel_xy, dof_vel
    )

    expert_meta = {
        "LoopMode": "Wrap",
        "FrameDuration": dt_out,
        "EnableCycleOffsetPosition": True,
        "EnableCycleOffsetRotation": True,
        "MotionWeight": 0.5,
        "AmpJointPosSize": AMP_JOINT_SIZE,
        "AmpEndEffectorPosSize": AMP_EE_SIZE,
        "AmpEndEffectorNames": AMP_EE_BODY_NAMES,
    }
    viz_meta = {
        "LoopMode": "Wrap",
        "FrameDuration": dt_out,
        "EnableCycleOffsetPosition": True,
        "EnableCycleOffsetRotation": True,
        "MotionWeight": 0.5,
    }
    _write_json(expert_path, expert_meta, expert_frames)
    _write_json(viz_path, viz_meta, viz_frames)

    return {
        "input": input_pkl.name,
        "expert": str(expert_path),
        "viz": str(viz_path),
        "source_fps": src_fps,
        "output_fps": output_fps,
        "frames": int(expert_frames.shape[0]),
        "duration_s": float(expert_frames.shape[0] * dt_out),
        "frame_dim": int(expert_frames.shape[1]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_pkl", nargs="+", type=Path, required=True, help="One or more XS PKL clips")
    parser.add_argument(
        "--expert_dir",
        type=Path,
        default=Path("legged_lab/envs/dreame/datasets/motion_amp_expert/xs_run"),
        help="Output directory for AMP expert .txt clips",
    )
    parser.add_argument(
        "--visualization_dir",
        type=Path,
        default=Path("legged_lab/envs/dreame/datasets/motion_visualization/xs_run"),
        help="Output directory for visualization .txt clips",
    )
    parser.add_argument("--output_fps", type=float, default=60.0, help="Target clip frequency")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for input_pkl in args.input_pkl:
        input_pkl = input_pkl.resolve()
        if not input_pkl.is_file():
            raise FileNotFoundError(f"Missing PKL: {input_pkl}")
        out_name = f"{input_pkl.stem}.txt"
        summary = convert_one(
            input_pkl=input_pkl,
            expert_path=(args.expert_dir / out_name).resolve(),
            viz_path=(args.visualization_dir / out_name).resolve(),
            output_fps=float(args.output_fps),
        )
        print(
            f"{summary['input']} -> {Path(summary['expert']).name} | "
            f"src_fps={summary['source_fps']:.1f} | frames={summary['frames']} | "
            f"duration={summary['duration_s']:.3f}s | dim={summary['frame_dim']}"
        )


if __name__ == "__main__":
    main()
