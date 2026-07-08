"""Upgrade Z2 AMP expert clips to include torso RP and head.

Target layout: (33 joint-pos-like) + (33 joint-vel-like) + 27 end-effector = 93 dims.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TARGET_JOINT = 33
EE_SIZE = 27
TARGET_DIM = TARGET_JOINT * 2 + EE_SIZE  # 93


def _infer_joint_size(frame_dim: int, meta_joint_size: int | None) -> int:
    if meta_joint_size is not None:
        return int(meta_joint_size)
    if (frame_dim - EE_SIZE) % 2 != 0:
        raise ValueError(f"Cannot infer AMP joint size from frame dim={frame_dim}")
    return int((frame_dim - EE_SIZE) // 2)


def expand_frames(frames: np.ndarray, frame_duration: float, old_joint_size: int) -> np.ndarray:
    if frames.shape[1] == TARGET_DIM and old_joint_size == TARGET_JOINT:
        return frames
    if old_joint_size > TARGET_JOINT:
        raise ValueError(f"Unexpected old joint size {old_joint_size} > target {TARGET_JOINT}")

    body_pos = frames[:, :old_joint_size]
    ee_start = 2 * old_joint_size
    ee = frames[:, ee_start:]
    if ee.shape[1] != EE_SIZE:
        raise ValueError(f"Expected EE size {EE_SIZE}, got {ee.shape[1]}")

    appended = np.zeros((frames.shape[0], TARGET_JOINT - old_joint_size), dtype=np.float64)
    out = np.concatenate(
        [body_pos, appended, np.zeros((frames.shape[0], TARGET_JOINT), dtype=np.float64), ee], axis=1
    )

    pos = out[:, :TARGET_JOINT]
    vel = np.zeros((frames.shape[0], TARGET_JOINT), dtype=np.float64)
    if frames.shape[0] > 1:
        vel[1:] = (pos[1:] - pos[:-1]) / frame_duration
        vel[0] = vel[1]
    out[:, TARGET_JOINT : 2 * TARGET_JOINT] = vel
    return out


def migrate_file(path: Path, in_place: bool = True) -> Path:
    with path.open(encoding="utf-8") as f:
        meta = json.load(f)
    frames = np.asarray(meta["Frames"], dtype=np.float64)
    frame_duration = float(meta["FrameDuration"])
    old_joint_size = _infer_joint_size(int(frames.shape[1]), meta.get("AmpJointPosSize"))
    expanded = expand_frames(frames, frame_duration, old_joint_size)

    meta["AmpJointPosSize"] = TARGET_JOINT
    meta["Frames"] = expanded.tolist()

    out_path = path if in_place else path.with_name(path.stem + "_93.txt")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(f"{path.name}: {frames.shape} -> {expanded.shape}, AmpJointPosSize={TARGET_JOINT}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand Z2 AMP expert JSON with torso RP + head.")
    parser.add_argument("paths", nargs="+", type=Path, help="Expert txt/json files to upgrade.")
    parser.add_argument("--no-in-place", action="store_true", help="Write *_93.txt instead of overwriting.")
    args = parser.parse_args()

    for p in args.paths:
        migrate_file(p.resolve(), in_place=not args.no_in_place)


if __name__ == "__main__":
    main()
