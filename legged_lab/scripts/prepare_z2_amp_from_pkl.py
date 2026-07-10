#!/usr/bin/env python3
"""Prepare Z2 AMP expert clips from GMR-retargeted PKLs using MuJoCo FK.

Produces 89-dim expert frames matching the exact layout that
``DreameEnv.get_amp_obs_for_expert_trans()`` emits for Z2:

  [joint_pos(31), joint_vel(31), ee_pos(27)]

  joint_pos = [right_arm(7), left_arm(7), right_leg(6), left_leg(6),
               waist(3), torso_rp(2)]
  joint_vel = [right_arm(7), left_arm(7), right_leg(6), left_leg(6),
               waist(3), torso_ang_vel_xy(2)]
  ee_pos    = [L_hand, R_hand, L_foot, R_foot, L_elbow, R_elbow,
               L_knee, R_knee, head]  (each xyz in pelvis local frame)

Head joints (head_pitch, head_yaw) are excluded from the 31 — only 29 actual
joints + 2 torso RP.  This matches the existing ``walk_z2.txt`` / ``run_z2.txt``.

Input PKL keys (GMR output): ``root_pos`` (N,3), ``root_rot`` (N,4 xyzw),
``dof_pos`` (N,31 in GMR body order), ``fps`` or ``frame_rate``.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

# ── GMR body-list order (waist → head → arms → legs) — the order GMR writes ──
GMR_JOINT_NAMES = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",        # 0-2
    "head_pitch_joint", "head_yaw_joint",                               # 3-4
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",                                             # 5-11
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",                                            # 12-18
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint",
    "left_ankle_roll_joint",                                            # 19-24
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint",
    "right_ankle_roll_joint",                                           # 25-30
]

# ── URDF / MJCF joint order (legs → waist → head → arms) — for MuJoCo qpos ──
URDF_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "head_pitch_joint", "head_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

# GMR dof_pos[:, i] → URDF qpos[7+j] mapping
GMR_TO_URDF = np.array(
    [GMR_JOINT_NAMES.index(n) for n in URDF_JOINT_NAMES], dtype=np.int32
)

# ── AMP expert group order (right before left, head excluded) ──
_AMP_29_JOINT_NAMES = [
    # right_arm (7)
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    # left_arm (7)
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    # right_leg (6)
    "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    # left_leg (6)
    "left_hip_pitch_joint", "left_hip_roll_joint",
    "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    # waist (3)
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
]
# GMR dof index for each of the 29 AMP joints
GMR_TO_AMP_29 = np.array(
    [GMR_JOINT_NAMES.index(n) for n in _AMP_29_JOINT_NAMES], dtype=np.int32
)

AMP_JOINT_POS_SIZE = 31   # 29 actual joints + 2 torso RP
AMP_EE_SIZE = 27          # 9 bodies × 3
FRAME_DIM = AMP_JOINT_POS_SIZE * 2 + AMP_EE_SIZE  # 89

# EE body names in the Z2 MJCF (order must match get_amp_obs_for_expert_trans)
AMP_EE_BODIES = [
    "left_wrist_yaw_link",    # left_hand
    "right_wrist_yaw_link",   # right_hand
    "left_ankle_roll_link",   # left_foot
    "right_ankle_roll_link",  # right_foot
    "left_elbow_link",        # left_elbow
    "right_elbow_link",       # right_elbow
    "left_knee_link",         # left_knee
    "right_knee_link",        # right_knee
    "head_yaw_link",          # head
]

AMP_EE_NAMES = [
    "left_hand", "right_hand", "left_foot", "right_foot",
    "left_elbow", "right_elbow", "left_knee", "right_knee", "head",
]


# ── PKL loading ──────────────────────────────────────────────────────────────

def _load_pkl(path: Path) -> dict:
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            import joblib
            return joblib.load(path)


def _normalize(raw: dict) -> dict:
    d = dict(raw)
    if "root_pos" not in d and "BASE_POS" in d:
        d["root_pos"] = d["BASE_POS"]
    if "root_rot" not in d and "BASE_ROT" in d:
        d["root_rot"] = d["BASE_ROT"]
    if "dof_pos" not in d and "JOINT_POS" in d:
        d["dof_pos"] = d["JOINT_POS"]
    return d


# ── Geometry helpers ─────────────────────────────────────────────────────────

def _roll_pitch_from_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    """(N,4) quaternion wxyz → (N,2) [roll, pitch]."""
    qw, qx, qy, qz = q_wxyz[:, 0], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3]
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    return np.stack([roll, pitch], axis=1)


# ── Resampling ───────────────────────────────────────────────────────────────

def _resample(raw: dict, output_fps: float):
    """Resample PKL motion to *output_fps*. Returns (pose arrays, dt_out, src_fps)."""
    motion = _normalize(raw)
    root_pos = np.asarray(motion["root_pos"], dtype=np.float64)
    root_rot_xyzw = np.asarray(motion["root_rot"], dtype=np.float64)
    dof_pos = np.asarray(motion["dof_pos"], dtype=np.float64)
    if dof_pos.shape[1] != 31:
        raise ValueError(f"Expected 31 DoF in PKL, got {dof_pos.shape[1]}")

    src_fps = motion.get("fps", motion.get("frame_rate", 30.0))
    if hasattr(src_fps, "item"):
        src_fps = src_fps.item()
    src_fps = float(src_fps or 30.0)

    n_src = root_pos.shape[0]
    if n_src < 2:
        raise ValueError("Need ≥ 2 frames in PKL")

    t_src = np.arange(n_src, dtype=np.float64) / src_fps
    dt_out = 1.0 / output_fps
    t_out = np.arange(0.0, t_src[-1] + 1e-12, dt_out, dtype=np.float64)
    if t_out.shape[0] < 2:
        raise ValueError("Too few frames after resampling — check duration / fps")

    root_pos_rs = interp1d(t_src, root_pos, axis=0, kind="linear")(t_out)
    dof_pos_rs = interp1d(t_src, dof_pos, axis=0, kind="linear")(t_out)
    quat_rs_xyzw = Slerp(t_src, Rotation.from_quat(root_rot_xyzw))(t_out).as_quat()

    # velocities (forward difference)
    root_lin_vel = (root_pos_rs[1:] - root_pos_rs[:-1]) / dt_out
    rot_prev = Rotation.from_quat(quat_rs_xyzw[:-1])
    rot_next = Rotation.from_quat(quat_rs_xyzw[1:])
    root_ang_vel = (rot_prev.inv() * rot_next).as_rotvec() / dt_out  # body frame
    dof_vel = (dof_pos_rs[1:] - dof_pos_rs[:-1]) / dt_out

    # poses are the :-1 slices (velocity is forward diff)
    return {
        "root_pos": root_pos_rs[:-1],
        "quat_xyzw": quat_rs_xyzw[:-1],
        "dof_pos": dof_pos_rs[:-1],
        "root_lin_vel": root_lin_vel,
        "root_ang_vel": root_ang_vel,
        "dof_vel": dof_vel,
        "dt": dt_out,
        "src_fps": src_fps,
    }


# ── Expert frame assembly ────────────────────────────────────────────────────

def _build_expert_frames(data: dict, xml_path: str) -> np.ndarray:
    """Build (N, 89) expert frames via MuJoCo FK for EE positions."""
    model = mj.MjModel.from_xml_path(xml_path)
    mdata = mj.MjData(model)

    root_body_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis"))
    ee_body_ids = [
        int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name))
        for name in AMP_EE_BODIES
    ]
    # qpos address for each URDF joint
    qpos_addr = np.array(
        [int(model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)])
         for name in URDF_JOINT_NAMES],
        dtype=np.int32,
    )

    N = data["root_pos"].shape[0]
    frames = np.zeros((N, FRAME_DIM), dtype=np.float64)

    dof_gmr = data["dof_pos"]        # (N, 31) in GMR order
    dof_vel_gmr = data["dof_vel"]    # (N-1, 31) — but we already sliced, so (N, 31)
    # NOTE: _resample already did [:-1] on both pose and vel arrays, so they're same length

    torso_rp = _roll_pitch_from_quat_wxyz(data["quat_xyzw"][:, [3, 0, 1, 2]])

    for i in range(N):
        # --- MuJoCo FK to get EE world positions ---
        mdata.qpos[0:3] = data["root_pos"][i]
        mdata.qpos[3:7] = data["quat_xyzw"][i, [3, 0, 1, 2]]  # xyzw → wxyz
        mdata.qpos[qpos_addr] = dof_gmr[i, GMR_TO_URDF]
        mdata.qvel[:] = 0.0
        mj.mj_forward(model, mdata)

        root_world = mdata.xpos[root_body_id].copy()
        root_rot_inv = Rotation.from_quat(data["quat_xyzw"][i]).inv()

        # --- assemble frame ---
        # joint_pos (29 actual + 2 torso_rp = 31)
        jp_29 = dof_gmr[i, GMR_TO_AMP_29]
        joint_pos = np.concatenate([jp_29, torso_rp[i]])

        # joint_vel (29 actual + 2 ang_vel_xy = 31)
        jv_29 = dof_vel_gmr[i, GMR_TO_AMP_29]
        joint_vel = np.concatenate([jv_29, data["root_ang_vel"][i, :2]])

        # ee_pos (9 bodies × 3 = 27), relative to root in local frame
        ee_positions = []
        for bid in ee_body_ids:
            body_world = mdata.xpos[bid].copy()
            ee_positions.append(root_rot_inv.apply(body_world - root_world))
        ee_part = np.concatenate(ee_positions)

        frames[i] = np.concatenate([joint_pos, joint_vel, ee_part])

    return frames


def _write_json(path: Path, frames: np.ndarray, frame_duration: float,
                motion_weight: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "LoopMode": "Wrap",
        "FrameDuration": frame_duration,
        "EnableCycleOffsetPosition": True,
        "EnableCycleOffsetRotation": True,
        "MotionWeight": motion_weight,
        "AmpJointPosSize": AMP_JOINT_POS_SIZE,
        "AmpEndEffectorPosSize": AMP_EE_SIZE,
        "AmpEndEffectorNames": AMP_EE_NAMES,
        "Frames": frames.tolist(),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ── Main ─────────────────────────────────────────────────────────────────────

def convert_one(input_pkl: Path, output_txt: Path, xml_path: str,
                output_fps: float = 30.0, motion_weight: float = 0.5) -> dict:
    raw = _normalize(_load_pkl(input_pkl))
    data = _resample(raw, output_fps=output_fps)
    frames = _build_expert_frames(data, xml_path)

    _write_json(output_txt, frames, data["dt"], motion_weight)

    return {
        "input": input_pkl.name,
        "output": str(output_txt),
        "src_fps": data["src_fps"],
        "out_fps": 1.0 / data["dt"],
        "frames": int(frames.shape[0]),
        "duration_s": float(frames.shape[0] * data["dt"]),
        "frame_dim": int(frames.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_pkl", nargs="+", type=Path, required=True,
                        help="One or more GMR-retargeted Z2 PKLs")
    parser.add_argument("--output_dir", type=Path,
                        default=Path("legged_lab/envs/dreame/datasets/motion_amp_expert/z2"),
                        help="Output directory for 89-dim AMP expert .txt clips")
    parser.add_argument("--robot_xml", type=str,
                        default=str(Path(__file__).resolve().parents[2] /
                                    "legged_lab" / "assets" / "dreame_lite" /
                                    "z2" / "mjcf" / "MagicBotZ2.xml"),
                        help="Z2 MJCF for FK computation")
    parser.add_argument("--output_fps", type=float, default=30.0)
    parser.add_argument("--motion_weight", type=float, default=0.5)
    args = parser.parse_args()

    for input_pkl in args.input_pkl:
        input_pkl = input_pkl.resolve()
        if not input_pkl.is_file():
            raise FileNotFoundError(f"Missing PKL: {input_pkl}")
        out_name = f"{input_pkl.stem}.txt"
        summary = convert_one(
            input_pkl=input_pkl,
            output_txt=(args.output_dir / out_name).resolve(),
            xml_path=args.robot_xml,
            output_fps=args.output_fps,
            motion_weight=args.motion_weight,
        )
        print(
            f"{summary['input']} -> {Path(summary['output']).name} | "
            f"src_fps={summary['src_fps']:g} → out_fps={summary['out_fps']:g} | "
            f"frames={summary['frames']} | duration={summary['duration_s']:.2f}s | "
            f"dim={summary['frame_dim']}"
        )


if __name__ == "__main__":
    main()
