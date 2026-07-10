#!/usr/bin/env python3
"""Batch retarget LAFAN1 BVH to Z2 AMP expert clips.

Pipeline per BVH:
  1. Load BVH (GMR lafan1 loader)
  2. Analyze root trajectory (forward velocity, yaw rate)
  3. Select best N-frame segment based on motion type (walk/run/turn)
  4. Retarget only that segment via GMR IK
  5. Save PKL

Then a second pass converts all PKLs to 89-dim AMP expert .txt via
prepare_z2_amp_from_pkl.py.

Usage:
  cd magicbot_amp_mjlab   (GMR must be importable)
  python <this_script> --output_pkl_dir <dir> [--clip_fps 30] [--segment_frames 120]
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

# ── Clip selection ───────────────────────────────────────────────────────────

LAFAN1_DIR = Path(r"D:\Users\20174\Downloads\lafan1")

CLIPS = {
    "walk": [
        "walk1_subject1.bvh",
        "walk2_subject1.bvh",
        "walk3_subject1.bvh",
        "walk3_subject2.bvh",
    ],
    "run": [
        "run1_subject2.bvh",
        "run1_subject5.bvh",
        "run2_subject1.bvh",
        "run2_subject4.bvh",
    ],
    "turn": [
        "walk1_subject2.bvh",
        "walk2_subject3.bvh",
        "walk3_subject3.bvh",
        "walk3_subject4.bvh",
    ],
    # sprint: explicit slices matching Z1 seed003 (sprint1_subject2 200-260,
    # sprint1_subject4 330-420). These are the only two LAFAN1 clips with
    # frame-exact trimming in the Z1 seed003 library; mirroring them for Z2
    # keeps the two robots' AMP priors aligned.
    "sprint": [
        "sprint1_subject2.bvh",
        "sprint1_subject4.bvh",
    ],
}

# Frame-exact slices taken from Z1 seed003 filenames. Override the automatic
# window-scoring selection so the Z2 sprint clips land on the exact same
# source frames the Z1 library uses.
EXPLICIT_SLICES = {
    "sprint1_subject2.bvh": (200, 260),
    "sprint1_subject4.bvh": (330, 420),
}

# Target velocity ranges (m/s) for segment selection
VEL_RANGE = {
    "walk": (0.6, 1.8),
    "run": (1.5, 4.0),
    "turn": (0.3, 2.0),   # turning while walking
    "sprint": (2.5, 5.0),
}

# Yaw rate threshold for turn detection (rad/s)
TURN_YAW_RATE = 0.3


def _extract_root_trajectory(frames: list[dict]) -> np.ndarray:
    """Extract root (Hips) XY position and yaw angle per frame.

    Returns (N, 3): [x, y, yaw_radians]
    """
    n = len(frames)
    traj = np.zeros((n, 3), dtype=np.float64)
    for i, frame in enumerate(frames):
        hips = frame["Hips"]
        pos = np.asarray(hips[0], dtype=np.float64)
        quat_xyzw = np.asarray(hips[1], dtype=np.float64)
        # yaw from quaternion (Z-up frame after GMR conversion)
        x, y, z, w = quat_xyzw
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        traj[i, 0] = pos[0]
        traj[i, 1] = pos[1]
        traj[i, 2] = yaw
    return traj


def _analyze_trajectory(traj: np.ndarray, fps: float, motion_type: str,
                         segment_frames: int):
    """Find the best continuous segment of *segment_frames* frames.

    Scoring:
      walk/run: reward segments with mean speed in target range + low yaw rate
      turn:     reward segments with high mean |yaw rate|
    """
    dt = 1.0 / fps
    n = traj.shape[0]

    # Smooth position (reduce noise)
    xy = traj[:, :2]
    xy_smooth = uniform_filter1d(xy, size=5, axis=0)

    # Velocity (forward difference)
    vel = np.zeros(n)
    vel[1:] = np.linalg.norm(np.diff(xy_smooth, axis=0), axis=1) / dt
    vel_smooth = uniform_filter1d(vel, size=10)

    # Yaw rate
    yaw = traj[:, 2]
    yaw_unwrapped = np.unwrap(yaw)
    yaw_rate = np.zeros(n)
    yaw_rate[1:] = (yaw_unwrapped[1:] - yaw_unwrapped[:-1]) / dt
    yaw_rate_smooth = uniform_filter1d(yaw_rate, size=10)

    # Score each window
    best_score = -np.inf
    best_start = 0
    vlo, vhi = VEL_RANGE[motion_type]

    for start in range(0, n - segment_frames):
        end = start + segment_frames
        v_mean = np.mean(vel_smooth[start:end])
        yr_mean = np.mean(np.abs(yaw_rate_smooth[start:end]))

        if motion_type in ("walk", "run"):
            # reward speed near preferred value, penalize turning
            heading_change = abs(yaw_unwrapped[end - 1] - yaw_unwrapped[start])
            # hard reject if segment turns more than 90 deg (1.57 rad)
            if heading_change > 1.57 or not (vlo <= v_mean <= vhi):
                score = -10.0
            else:
                # prefer center of velocity range, penalize yaw
                v_pref = (vlo + vhi) / 2
                v_score = 1.0 - abs(v_mean - v_pref) / (vhi - vlo)
                score = v_score + (1.0 - heading_change / 1.57) * 0.5 - 0.5 * yr_mean
        else:  # turn
            # reward high yaw rate with some forward velocity
            score = yr_mean - 0.5 * max(0, vlo - v_mean)

        if score > best_score:
            best_score = score
            best_start = start

    return {
        "start": best_start,
        "end": best_start + segment_frames,
        "vel_mean": float(np.mean(vel_smooth[best_start:best_start + segment_frames])),
        "yaw_rate_mean": float(np.mean(np.abs(yaw_rate_smooth[best_start:best_start + segment_frames]))),
        "vel_profile": vel_smooth,
        "yaw_rate_profile": yaw_rate_smooth,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_pkl_dir", type=Path, required=True)
    parser.add_argument("--gmr_src", type=str, default="src",
                        help="Path to GMR source dir (relative to magicbot_amp_mjlab)")
    parser.add_argument("--ik_config", type=str, default="configs/bvh_lafan1_to_z2.json")
    parser.add_argument("--clip_fps", type=float, default=30.0)
    parser.add_argument("--segment_frames", type=int, default=120,
                        help="Frames per clip (120 = 4s at 30fps)")
    parser.add_argument("--types", nargs="+", default=["walk", "run", "turn"],
                        choices=["walk", "run", "turn", "sprint"])
    parser.add_argument("--analyze_only", action="store_true",
                        help="Only analyze and print segments, don't retarget")
    args = parser.parse_args()

    # Add GMR to path
    gmr_root = Path(__file__).resolve().parents[2]  # magicbot_amp_isaaclab
    mjlab_root = gmr_root.parent / "magicbot_amp_mjlab"
    sys.path.insert(0, str(mjlab_root / args.gmr_src))

    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    from general_motion_retargeting.utils.lafan1 import load_bvh_file
    from general_motion_retargeting.motion_pkl import build_motion_data

    args.output_pkl_dir.mkdir(parents=True, exist_ok=True)
    retargeter = None  # lazy init

    for motion_type in args.types:
        print(f"\n{'='*60}")
        print(f"  {motion_type.upper()} clips ({len(CLIPS[motion_type])})")
        print(f"{'='*60}")

        for bvh_name in CLIPS[motion_type]:
            bvh_path = LAFAN1_DIR / bvh_name
            if not bvh_path.exists():
                print(f"\n  SKIP {bvh_name} — not found")
                continue

            print(f"\n  Loading {bvh_name}...")
            t0 = time.time()
            frames, human_height = load_bvh_file(str(bvh_path), format="lafan1")
            n_frames = len(frames)
            print(f"    {n_frames} frames ({n_frames/args.clip_fps:.1f}s), h={human_height:.3f}m")

            # Analyze — use explicit slice if this BVH has one, else auto-score
            traj = _extract_root_trajectory(frames)
            if bvh_name in EXPLICIT_SLICES:
                s, e = EXPLICIT_SLICES[bvh_name]
                dt = 1.0 / args.clip_fps
                import numpy as _np
                xy_s = _np.asarray(traj[:, :2], dtype=_np.float64)
                from scipy.ndimage import uniform_filter1d as _uf
                xy_sm = _uf(xy_s, size=5, axis=0)
                vel = _np.zeros(n_frames)
                vel[1:] = _np.linalg.norm(_np.diff(xy_sm, axis=0), axis=1) / dt
                vel_sm = _uf(vel, size=10)
                analysis = {
                    "start": s, "end": e,
                    "vel_mean": float(_np.mean(vel_sm[s:e])),
                    "yaw_rate_mean": float("nan"),
                    "vel_profile": vel_sm, "yaw_rate_profile": None,
                }
                print(f"    Explicit slice: [{s}:{e}] (from EXPLICIT_SLICES) "
                      f"v={analysis['vel_mean']:.2f}m/s")
            else:
                analysis = _analyze_trajectory(traj, args.clip_fps, motion_type,
                                                args.segment_frames)
                s, e = analysis["start"], analysis["end"]
                print(f"    Best segment: [{s}:{e}] "
                      f"v={analysis['vel_mean']:.2f}m/s "
                      f"yaw_rate={analysis['yaw_rate_mean']:.2f}rad/s")

            if args.analyze_only:
                continue

            # Lazy-init retargeter (only once)
            if retargeter is None:
                print(f"\n  Initializing GMR for dreame_z2...")
                retargeter = GMR(
                    src_human="bvh_lafan1",
                    tgt_robot="dreame_z2",
                    actual_human_height=human_height,
                    ik_config_path=args.ik_config,
                )
                print(f"    xml={os.path.basename(retargeter.xml_file)}")

            # Retarget selected segment
            t0 = time.time()
            qpos_list = []
            for i in range(s, e):
                q = retargeter.retarget(frames[i])
                qpos_list.append(q)
            dt_retarget = time.time() - t0

            # Build PKL
            motion = build_motion_data(qpos_list, retargeter.xml_file,
                                        motion_fps=args.clip_fps)
            dof = np.asarray(motion["dof_pos"])
            has_nan = not np.all(np.isfinite(dof))

            out_name = bvh_path.stem + f"_{motion_type}_z2.pkl"
            if bvh_name in EXPLICIT_SLICES:
                # match Z1 seed003 naming: sprint1_subject2_slice_0200_0260_z2.pkl
                out_name = bvh_path.stem + f"_slice_{s:04d}_{e:04d}_z2.pkl"
            out_path = args.output_pkl_dir / out_name
            with open(out_path, "wb") as f:
                pickle.dump(motion, f)

            print(f"    Retarget: {e-s} frames in {dt_retarget:.1f}s "
                  f"({dt_retarget/(e-s)*1000:.0f}ms/frame) "
                  f"| NaN={'YES' if has_nan else 'no'} "
                  f"| saved {out_path.name}")

    print(f"\n{'='*60}")
    if args.analyze_only:
        print("  Analysis complete (no retarget). Re-run without --analyze_only to retarget.")
    else:
        print(f"  Done. PKLs in {args.output_pkl_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
