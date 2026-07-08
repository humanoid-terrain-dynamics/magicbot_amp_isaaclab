#!/usr/bin/env python3
"""Prepare Z1 visualization and AMP expert clips from mocap PKLs using MuJoCo only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from play_pkl_mujoco import _Z1_23DOF_JOINT_NAMES, _load_motion, _normalize, _resolve_robot


RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
]
LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
]
RIGHT_LEG_JOINTS = [
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]
LEFT_LEG_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
]
WAIST_JOINTS = ["waist_yaw_joint"]

AMP_END_EFFECTOR_NAMES = [
    "left_hand",
    "right_hand",
    "left_foot",
    "right_foot",
    "left_elbow",
    "right_elbow",
    "left_knee",
    "right_knee",
    "head",
]
AMP_END_EFFECTOR_BODIES = {
    "left_hand": "left_wrist_yaw_link",
    "right_hand": "right_wrist_yaw_link",
    "left_foot": "left_ankle_roll_link",
    "right_foot": "right_ankle_roll_link",
    "left_elbow": "left_elbow_link",
    "right_elbow": "right_elbow_link",
    "left_knee": "left_knee_link",
    "right_knee": "right_knee_link",
    "head": "head_link",
}

AMP_JOINT_ORDER = RIGHT_ARM_JOINTS + LEFT_ARM_JOINTS + RIGHT_LEG_JOINTS + LEFT_LEG_JOINTS + WAIST_JOINTS
AMP_JOINT_SIZE = len(AMP_JOINT_ORDER) + 2
AMP_EE_SIZE = len(AMP_END_EFFECTOR_NAMES) * 3
Z1_24_TO_23_INDEX = np.array(
    [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
    ],
    dtype=np.int32,
)


def _motion_duration(n_frames: int, fps: float) -> float:
    return n_frames / fps if fps > 0 else 0.0


def _write_json(path: Path, meta: dict, frames: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(meta)
    payload["Frames"] = frames.tolist()
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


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


def _joint_indices(names: list[str]) -> np.ndarray:
    return np.array([_Z1_23DOF_JOINT_NAMES.index(name) for name in names], dtype=np.int32)


def _canonicalize_z1_dof(dof_pos: np.ndarray) -> tuple[np.ndarray, int]:
    dof_pos = np.asarray(dof_pos, dtype=np.float64)
    dof_width = int(dof_pos.shape[1])
    if dof_width == 23:
        return dof_pos, dof_width
    if dof_width == 24:
        return dof_pos[:, Z1_24_TO_23_INDEX], dof_width
    raise ValueError(f"Unsupported Z1 dof width {dof_width}; expected 23 or 24.")


def _resample_pkl_motion(raw: dict, output_fps: float) -> tuple[np.ndarray, ...]:
    motion = _normalize(raw)
    root_pos = np.asarray(motion["root_pos"], dtype=np.float64)
    root_rot_xyzw = np.asarray(motion["root_rot"], dtype=np.float64)
    dof_pos, src_dof_width = _canonicalize_z1_dof(np.asarray(motion["dof_pos"], dtype=np.float64))

    src_fps = motion.get("fps", motion.get("frame_rate", 30.0))
    if hasattr(src_fps, "item"):
        src_fps = src_fps.item()
    src_fps = float(src_fps or 30.0)
    if root_pos.shape[0] < 2:
        raise ValueError("Need at least two source frames")

    t_src = np.arange(root_pos.shape[0], dtype=np.float64) / src_fps
    dt_out = 1.0 / output_fps
    t_out = np.arange(0.0, t_src[-1] + 1e-12, dt_out, dtype=np.float64)
    if t_out.shape[0] < 2:
        raise ValueError("Too few frames after resampling")

    root_pos_rs = interp1d(t_src, root_pos, axis=0, kind="linear")(t_out)
    dof_pos_rs = interp1d(t_src, dof_pos, axis=0, kind="linear")(t_out)
    quat_rs = Slerp(t_src, Rotation.from_quat(root_rot_xyzw))(t_out).as_quat()

    root_lin_vel = (root_pos_rs[1:] - root_pos_rs[:-1]) / dt_out
    root_ang_vel = (Rotation.from_quat(quat_rs[:-1]).inv() * Rotation.from_quat(quat_rs[1:])).as_rotvec() / dt_out
    dof_vel = (dof_pos_rs[1:] - dof_pos_rs[:-1]) / dt_out

    pose_root_pos = root_pos_rs[:-1]
    pose_quat_xyzw = quat_rs[:-1]
    pose_dof_pos = dof_pos_rs[:-1]

    return pose_root_pos, pose_quat_xyzw, pose_dof_pos, root_lin_vel, root_ang_vel, dof_vel, dt_out, src_fps, src_dof_width


def _build_model_handles() -> tuple[mj.MjModel, mj.MjData, np.ndarray, dict[str, int], int]:
    _, xml_path, _, _ = _resolve_robot(23)
    model = mj.MjModel.from_xml_path(str(xml_path))
    data = mj.MjData(model)
    qpos_addr = np.array(
        [int(model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)]) for name in _Z1_23DOF_JOINT_NAMES],
        dtype=np.int32,
    )
    body_ids = {
        name: int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name))
        for name, body_name in AMP_END_EFFECTOR_BODIES.items()
    }
    root_body_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    return model, data, qpos_addr, body_ids, root_body_id


def _visualization_frames(
    root_pos: np.ndarray,
    quat_xyzw: np.ndarray,
    dof_pos: np.ndarray,
    root_lin_vel: np.ndarray,
    root_ang_vel: np.ndarray,
    dof_vel: np.ndarray,
) -> np.ndarray:
    root_euler = Rotation.from_quat(quat_xyzw).as_euler("XYZ", degrees=False)
    return np.concatenate([root_pos, root_euler, dof_pos, root_lin_vel, root_ang_vel, dof_vel], axis=1)


def _expert_frames(
    root_pos: np.ndarray,
    quat_xyzw: np.ndarray,
    dof_pos: np.ndarray,
    root_ang_vel: np.ndarray,
    dof_vel: np.ndarray,
    data: mj.MjData,
    qpos_addr: np.ndarray,
    body_ids: dict[str, int],
    root_body_id: int,
) -> np.ndarray:
    arm_right_idx = _joint_indices(RIGHT_ARM_JOINTS)
    arm_left_idx = _joint_indices(LEFT_ARM_JOINTS)
    leg_right_idx = _joint_indices(RIGHT_LEG_JOINTS)
    leg_left_idx = _joint_indices(LEFT_LEG_JOINTS)
    waist_idx = _joint_indices(WAIST_JOINTS)

    quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
    torso_rp = _roll_pitch_from_quat_wxyz(quat_wxyz)
    expert = np.zeros((root_pos.shape[0], AMP_JOINT_SIZE * 2 + AMP_EE_SIZE), dtype=np.float64)

    for i in range(root_pos.shape[0]):
        data.qpos[0:3] = root_pos[i]
        data.qpos[3:7] = quat_wxyz[i]
        data.qpos[qpos_addr] = dof_pos[i]
        data.qvel[:] = 0.0
        mj.mj_forward(data.model, data)

        root_world = data.xpos[root_body_id].copy()
        root_rot_inv = Rotation.from_quat(quat_xyzw[i]).inv()

        pos_part = np.concatenate(
            [
                dof_pos[i, arm_right_idx],
                dof_pos[i, arm_left_idx],
                dof_pos[i, leg_right_idx],
                dof_pos[i, leg_left_idx],
                dof_pos[i, waist_idx],
                torso_rp[i],
            ]
        )
        vel_part = np.concatenate(
            [
                dof_vel[i, arm_right_idx],
                dof_vel[i, arm_left_idx],
                dof_vel[i, leg_right_idx],
                dof_vel[i, leg_left_idx],
                dof_vel[i, waist_idx],
                root_ang_vel[i, :2],
            ]
        )

        ee_positions = []
        for name in AMP_END_EFFECTOR_NAMES:
            body_world = data.xpos[body_ids[name]].copy()
            ee_positions.append(root_rot_inv.apply(body_world - root_world))
        ee_part = np.concatenate(ee_positions, axis=0)

        expert[i] = np.concatenate([pos_part, vel_part, ee_part], axis=0)

    return expert


def convert_one(input_pkl: Path, expert_path: Path, visualization_path: Path, output_fps: float) -> dict:
    raw = _load_motion(input_pkl)
    (
        root_pos,
        quat_xyzw,
        dof_pos,
        root_lin_vel,
        root_ang_vel,
        dof_vel,
        frame_dt,
        src_fps,
        src_dof_width,
    ) = _resample_pkl_motion(raw, output_fps=output_fps)

    _, data, qpos_addr, body_ids, root_body_id = _build_model_handles()
    vis_frames = _visualization_frames(root_pos, quat_xyzw, dof_pos, root_lin_vel, root_ang_vel, dof_vel)
    expert_frames = _expert_frames(root_pos, quat_xyzw, dof_pos, root_ang_vel, dof_vel, data, qpos_addr, body_ids, root_body_id)

    vis_meta = {
        "LoopMode": "Wrap",
        "FrameDuration": frame_dt,
        "EnableCycleOffsetPosition": True,
        "EnableCycleOffsetRotation": True,
        "MotionWeight": 0.5,
    }
    expert_meta = {
        "LoopMode": "Wrap",
        "FrameDuration": frame_dt,
        "EnableCycleOffsetPosition": True,
        "EnableCycleOffsetRotation": True,
        "MotionWeight": 0.5,
        "AmpJointPosSize": AMP_JOINT_SIZE,
        "AmpEndEffectorPosSize": AMP_EE_SIZE,
        "AmpEndEffectorNames": AMP_END_EFFECTOR_NAMES,
    }
    _write_json(visualization_path, vis_meta, vis_frames)
    _write_json(expert_path, expert_meta, expert_frames)

    return {
        "input": input_pkl.name,
        "vis": str(visualization_path),
        "expert": str(expert_path),
        "source_fps": src_fps,
        "source_dof_width": src_dof_width,
        "output_fps": output_fps,
        "frames": int(expert_frames.shape[0]),
        "duration_s": float(expert_frames.shape[0] * frame_dt),
        "frame_dim_vis": int(vis_frames.shape[1]),
        "frame_dim_expert": int(expert_frames.shape[1]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_pkl", nargs="+", type=Path, required=True, help="One or more trimmed Z1 PKLs")
    parser.add_argument(
        "--visualization_dir",
        type=Path,
        default=Path("legged_lab/envs/dreame/datasets/motion_visualization/z1_transfer"),
        help="Output directory for 74-dim visualization clips",
    )
    parser.add_argument(
        "--expert_dir",
        type=Path,
        default=Path("legged_lab/envs/dreame/datasets/motion_amp_expert/z1_transfer"),
        help="Output directory for 77-dim AMP expert clips",
    )
    parser.add_argument("--output_fps", type=float, default=30.0, help="Target clip frequency")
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
            visualization_path=(args.visualization_dir / out_name).resolve(),
            output_fps=float(args.output_fps),
        )
        print(
            f"{summary['input']} -> {Path(summary['expert']).name} | "
            f"src_dof={summary['source_dof_width']} | frames={summary['frames']} | duration={summary['duration_s']:.3f}s | "
            f"vis_dim={summary['frame_dim_vis']} | expert_dim={summary['frame_dim_expert']}"
        )


if __name__ == "__main__":
    main()
