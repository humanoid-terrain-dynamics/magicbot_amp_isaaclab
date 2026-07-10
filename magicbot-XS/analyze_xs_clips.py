#!/usr/bin/env python3
"""Read-only metric extractor for MagicBot XS PKL clips.

Computes per-clip locomotion metrics with the SAME smoothing pipeline the vis
tool uses (smooth at native fps, then decimate), so the numbers reflect what
you saw visually. Prints a sorted table so you can hand-pick 8 clips across
three target behaviors:

  HIGH_SPEED   - 10-15 m/s forward running (cruising speed)
  TURN         - significant heading change while moving
  BACKWARD     - body-forward velocity negative (walking/running backwards)

Defaults match the user-validated vis config: --smooth 24, decimate-to-60Hz.
Does NOT modify any pkl. Read-only.

Usage:
  python analyze_xs_clips.py
  python analyze_xs_clips.py --pkl_folder <dir> --smooth 24 --target_fps 60
  python analyze_xs_clips.py --csv out.csv     # also dump machine-readable table
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PKL_FOLDER = Path(
    r"D:/Users/20174/Downloads/260525_x1_xs_pkl/run_172_walk_pkl/pkl_xs"
)
XS_NUM_DOF = 15


# ---------- smoothing / decimate (mirrors vis_pkl_dataset_xs.py exactly) ----------

def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    if window < 3 or arr.shape[0] < window:
        return arr
    kernel = np.ones(window) / window
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, arr)


def smooth_arrays(root_pos, root_quat_wxyz, dof_pos, window):
    """Apply the vis tool's preview smoothing. Returns smoothed arrays."""
    if window < 3 or root_pos.shape[0] < window:
        return root_pos, root_quat_wxyz, dof_pos
    sm_root_pos = _moving_average(root_pos, window)
    sm_quat = _moving_average(root_quat_wxyz, window)
    sm_quat = sm_quat / np.linalg.norm(sm_quat, axis=1, keepdims=True).clip(min=1e-9)
    sm_dof = _moving_average(dof_pos, window)
    return sm_root_pos, sm_quat, sm_dof


def decimate(arr_list, k):
    if k <= 1:
        return arr_list
    return [a[::k] for a in arr_list]


# ---------- loading ----------

def load_raw_arrays(path: Path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    root_pos = np.asarray(data["root_pos"], dtype=np.float64)
    root_quat = np.asarray(data["root_rot"], dtype=np.float64)  # xyzw
    dof_pos = np.asarray(data["dof_pos"], dtype=np.float64)
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    if root_quat.shape[1] != 4:
        raise ValueError(f"{path.name}: root_rot shape {root_quat.shape}")
    # xyzw -> wxyz
    root_quat = root_quat[:, [3, 0, 1, 2]]
    return root_pos, root_quat, dof_pos, fps


# ---------- metrics ----------

def yaw_from_quat_wxyz(q):
    """Yaw (rotation about world Z) per frame, in radians, unwrapped."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.unwrap(yaw)


def compute_metrics(path, root_pos, root_quat, dof_pos, fps):
    N = root_pos.shape[0]
    if N < 4:
        return None

    dt = 1.0 / fps
    # xy velocity per frame (centered diff for symmetry)
    dxy = np.diff(root_pos[:, :2], axis=0)
    vmag = np.linalg.norm(dxy, axis=1) * fps  # per-frame speed magnitude

    # heading (yaw) and body-frame forward velocity
    yaw = yaw_from_quat_wxyz(root_quat)
    # Use yaw at frame t to project velocity from t->t+1
    cy, sy = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    vx_world = dxy[:, 0] * fps
    vy_world = dxy[:, 1] * fps
    v_fwd = vx_world * cy + vy_world * sy    # body +x
    v_side = -vx_world * sy + vy_world * cy  # body +y (left)

    # path length & net displacement
    path_len = float(vmag.sum() * dt)
    net_disp = float(np.linalg.norm(root_pos[-1, :2] - root_pos[0, :2]))
    straightness = net_disp / path_len if path_len > 1e-6 else 0.0

    # yaw metrics
    total_yaw_deg = float(np.sum(np.abs(np.diff(yaw))) * 180.0 / np.pi)
    net_yaw_deg = float((yaw[-1] - yaw[0]) * 180.0 / np.pi)

    # backward metrics
    backward_mask = v_fwd < -0.3  # m/s threshold
    backward_time_frac = float(np.mean(backward_mask))
    backward_distance_m = float(-np.sum(v_fwd[backward_mask]) * dt)

    # speed stats
    mean_speed = float(np.mean(vmag))
    peak_speed = float(np.max(vmag))
    p90_speed = float(np.percentile(vmag, 90))
    median_speed = float(np.median(vmag))
    mean_fwd = float(np.mean(v_fwd))

    return {
        "name": path.name,
        "fps_src": fps,
        "N": N,
        "duration_s": N / fps,
        "mean_speed": mean_speed,
        "median_speed": median_speed,
        "p90_speed": p90_speed,
        "peak_speed": peak_speed,
        "mean_fwd": mean_fwd,
        "path_len_m": path_len,
        "net_disp_m": net_disp,
        "straightness": straightness,
        "total_yaw_deg": total_yaw_deg,
        "net_yaw_deg": net_yaw_deg,
        "backward_time_frac": backward_time_frac,
        "backward_distance_m": backward_distance_m,
    }


# ---------- categorization ----------

@dataclass
class Category:
    tag: str
    rule: str

def categorize(m):
    tags = []
    # HIGH SPEED: data tops out around 9 m/s, so we tier the top end.
    if m["mean_speed"] >= 7.0 or m["p90_speed"] >= 8.0:
        tags.append("HIGH_SPEED")        # fastest available (target was 10-15, dataset peaks ~9)
    elif m["mean_speed"] >= 5.0 or m["p90_speed"] >= 6.0:
        tags.append("MED_SPEED")         # solid forward run

    # TURN: substantial NET heading change (signed) at speed -> real redirect,
    # not just posture wobble. Curve clips (full circles) get their own tag.
    if abs(m["net_yaw_deg"]) >= 60.0 and m["mean_speed"] >= 2.0:
        tags.append("TURN")
    if m["total_yaw_deg"] >= 360.0 and abs(m["net_yaw_deg"]) < 180.0:
        tags.append("CURVE_LOOP")        # circular/closed-track motion

    # BACKWARD: NET body-forward velocity must be negative. Use mean_fwd, which
    # is robust to per-frame jitter that inflated the old back_distance_m metric.
    if m["mean_fwd"] <= -0.4:
        tags.append("BACKWARD")

    if not tags:
        tags.append("OTHER")
    return ",".join(tags)


# ---------- table printing ----------

COLS = [
    ("name", 30, "s"),
    ("dur_s", 6, ".1f"),
    ("mean_spd", 8, ".2f"),
    ("p90_spd", 8, ".2f"),
    ("mean_fwd", 8, ".2f"),
    ("net_yaw", 8, ".0f"),
    ("tot_yaw", 8, ".0f"),
    ("back_frac", 9, ".2f"),
    ("straight", 8, ".2f"),
    ("fps", 5, ".0f"),
    ("category", 22, "s"),
]

def metric_to_row(m, category_tag):
    return {
        "name": m["name"],
        "dur_s": m["duration_s"],
        "mean_spd": m["mean_speed"],
        "p90_spd": m["p90_speed"],
        "mean_fwd": m["mean_fwd"],
        "net_yaw": m["net_yaw_deg"],
        "tot_yaw": m["total_yaw_deg"],
        "back_frac": m["backward_time_frac"],
        "straight": m["straightness"],
        "fps": m["fps_src"],
        "category": category_tag,
    }

def print_table(rows, sort_key, sort_desc, title):
    sorted_rows = sorted(rows, key=lambda r: r[sort_key], reverse=sort_desc)
    header = "  ".join(c[0].ljust(c[1]) for c in COLS)
    print(f"\n=== {title} (sorted by {sort_key} {'desc' if sort_desc else 'asc'}) ===")
    print(header)
    print("-" * len(header))
    for r in sorted_rows:
        line = "  ".join(
            format(r[c[0]], f"{c[2]}").ljust(c[1]) if c[2] != "s"
            else str(r[c[0]])[:c[1]].ljust(c[1])
            for c in COLS
        )
        print(line)
    return sorted_rows


# ---------- main ----------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkl_folder", default=str(DEFAULT_PKL_FOLDER))
    ap.add_argument("--smooth", type=int, default=24, help="Smoothing window in frames at native fps")
    ap.add_argument("--target_fps", type=float, default=60.0, help="Decimate to this output fps")
    ap.add_argument("--csv", default="", help="Optional CSV output path")
    return ap.parse_args()


def main():
    args = parse_args()
    folder = Path(args.pkl_folder)
    files = sorted(folder.rglob("*.pkl"))
    if not files:
        print(f"No pkl files under {folder}")
        return 1

    print(f"Loaded {len(files)} clips from {folder}")
    print(f"Smoothing window = {args.smooth} frames (at native fps); target fps = {args.target_fps}")

    rows = []
    for p in files:
        try:
            root_pos, root_quat, dof_pos, fps_src = load_raw_arrays(p)
        except Exception as e:
            print(f"  SKIP {p.name}: {e}")
            continue

        # smooth at native fps, then decimate to target_fps
        sm_pos, sm_quat, sm_dof = smooth_arrays(root_pos, root_quat, dof_pos, args.smooth)
        decimate_k = max(1, int(round(fps_src / args.target_fps)))
        sm_pos, sm_quat, sm_dof = decimate([sm_pos, sm_quat, sm_dof], decimate_k)
        fps_eff = fps_src / decimate_k

        m = compute_metrics(p, sm_pos, sm_quat, sm_dof, fps_eff)
        if m is None:
            print(f"  SKIP {p.name}: too short ({root_pos.shape[0]} frames)")
            continue
        tag = categorize(m)
        rows.append(metric_to_row(m, tag))

    print(f"\nComputed metrics for {len(rows)} clips.")

    # Group-print by category
    high = [r for r in rows if "HIGH_SPEED" in r["category"]]
    med = [r for r in rows if "MED_SPEED" in r["category"]]
    turn = [r for r in rows if "TURN" in r["category"] and "CURVE_LOOP" not in r["category"]]
    loop = [r for r in rows if "CURVE_LOOP" in r["category"]]
    back = [r for r in rows if "BACKWARD" in r["category"]]
    other = [r for r in rows if r["category"] == "OTHER"]

    print_table(high, "mean_spd", True, f"HIGH_SPEED candidates ({len(high)}, fastest available ~7-9 m/s)")
    print_table(med, "mean_spd", True, f"MED_SPEED candidates ({len(med)}, mean>=5)")
    print_table(turn, "net_yaw", True, f"TURN candidates ({len(turn)}, |net_yaw|>=60 with speed)")
    if loop:
        print_table(loop, "tot_yaw", True, f"CURVE_LOOP candidates ({len(loop)}, closed-circle captures)")
    print_table(back, "mean_fwd", False, f"BACKWARD candidates ({len(back)}, mean_fwd<=-0.4)")
    if other:
        print_table(other, "mean_spd", True, f"OTHER ({len(other)}) - not selected by any rule")

    # Summary
    print("\n=== SUMMARY ===")
    print(f"  HIGH_SPEED  (mean>=7 or p90>=8)            : {len(high)}")
    print(f"  MED_SPEED   (mean>=5 or p90>=6)            : {len(med)}")
    print(f"  TURN        (|net_yaw|>=60 while moving)   : {len(turn)}")
    print(f"  CURVE_LOOP  (total_yaw>=360, |net_yaw|<180): {len(loop)}")
    print(f"  BACKWARD    (mean_fwd<=-0.4)               : {len(back)}")
    print(f"  OTHER                                       : {len(other)}")
    print(f"  Dataset speed range: mean=[{min(r['mean_spd'] for r in rows):.2f}, "
          f"{max(r['mean_spd'] for r in rows):.2f}] m/s, "
          f"p90=[{min(r['p90_spd'] for r in rows):.2f}, {max(r['p90_spd'] for r in rows):.2f}] m/s")
    print(f"  NOTE: target was 10-15 m/s; dataset peaks at ~9 m/s. Top speed buckets below.")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([c[0] for c in COLS])
            for r in sorted(rows, key=lambda x: x["category"] + x["name"]):
                w.writerow([r[c[0]] for c in COLS])
        print(f"\nCSV written: {args.csv}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
