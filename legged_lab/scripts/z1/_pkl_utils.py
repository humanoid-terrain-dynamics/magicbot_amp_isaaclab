from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def load_motion_pkl(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def motion_pkl_to_qpos(motion_data: dict) -> np.ndarray:
    root_pos = np.asarray(motion_data["root_pos"], dtype=np.float64)
    root_rot_xyzw = np.asarray(motion_data["root_rot"], dtype=np.float64)
    dof_pos = np.asarray(motion_data["dof_pos"], dtype=np.float64)
    # 23-dof GMR pkls omit the head joint `joint_hy` (locked at 0, matching the
    # training-side "head disabled"). Insert a zero column at dof index 13
    # (after joint_wy=12, before joint_la1=13) so qpos matches the 24-dof model
    # (nq = 3 root_pos + 4 root_quat + 24 dof = 31). 24-dof pkls pass through.
    # NB: this assumes the 23-dof order == JOINT_NAMES with joint_hy removed --
    # verified on the yyh 23-dof batch via the standing-pose check.
    if dof_pos.shape[1] == 23:
        head_yaw = np.zeros((dof_pos.shape[0], 1), dtype=dof_pos.dtype)
        dof_pos = np.concatenate([dof_pos[:, :13], head_yaw, dof_pos[:, 13:]], axis=1)
    root_rot_wxyz = root_rot_xyzw[:, [3, 0, 1, 2]]
    return np.concatenate([root_pos, root_rot_wxyz, dof_pos], axis=1)


def motion_pkl_fps(motion_data: dict) -> float:
    return float(np.asarray(motion_data["fps"]).reshape(-1)[0])


def write_qpos_npz(path: str | Path, qpos: np.ndarray, fps: float) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        qpos=np.asarray(qpos, dtype=np.float32),
        fps=np.asarray([float(fps)], dtype=np.float32),
    )
