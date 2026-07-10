#!/usr/bin/env python3
"""Save hand-picked XS motion windows (smoothed + decimated) to motions/.

Pipeline per pick:
  1. Load source pkl (root_pos, root_rot xyzw, dof_pos, local_body_pos, fps)
  2. Smooth the WHOLE source clip at native fps with window=24 (matches the
     validated vis config and exactly what pick_xs_clips.py scored against)
  3. Extract [start_s, end_s] window as source frame indices
  4. Decimate the window to 60 Hz (XS-specific choice: source fps 240/120 both
     integer-decimate to 60; Nyquist 30 Hz has margin for 12 m/s running)
  5. Write <stem>_trim_<start_ms>_<end_ms>.pkl preserving the source schema
     (root_rot stays xyzw; local_body_pos + link_body_list carried through)

Picks are committed at the top of this file as PICKS. Edit that list to change
what gets saved; the rest of the script is mechanical.

Usage:
  python save_picks_to_motions.py
  python save_picks_to_motions.py --dry_run     # print plan, write nothing
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PKL_FOLDER = Path(
    r"D:/Users/20174/Downloads/260525_x1_xs_pkl/run_172_walk_pkl/pkl_xs"
)
OUT_FOLDER = SCRIPT_DIR / "motions"

# Validated smoothing window (matches --smooth 24 in vis_pkl_dataset_xs.py),
# applied at source fps BEFORE decimation. Independent of TARGET_FPS.
SMOOTH_WINDOW = 24
# XS is decoupled from Z1/Z2 (independent data acquisition, independent AMP
# registration allowed). Without the Z1/Z2 co-training constraint, 60 Hz wins:
#   - source fps integer decimation: 240/4 = 60, 120/2 = 60 (both clean)
#   - Nyquist 30 Hz comfortably captures high-speed gait harmonics (~10-15 Hz
#     at 12 m/s running); 30 Hz output's Nyquist of 15 Hz was on the edge
#   - 60 Hz > 50 Hz policy rate, so the AMP loader never upsamples expert
TARGET_FPS = 60.0
XS_NUM_DOF = 15

# Final 5 picks: 3 HIGH_SPEED + 1 YAW_CURVE + 1 BACKWARD.
# Windows are in seconds of the source clip (pre-decimation).
# Rationale:
#   - HIGH_SPEED weighted heavily because PPO will push to 12 m/s via task reward;
#     AMP expert only supplies gait style at the fastest speed the dataset has.
#   - TEST01_FULL_003/005 and TURNLEFT_9MM_240HZ_005 dropped after visual review.
#   - GO_FOWARD_FULLRUN window trimmed by 0.5s on the right (visual artifact at
#     end of original [4.0-7.0] window); new duration is 2.5s, below the 3-5s
#     target - extend start_s if a longer clip is needed.
#   - YAW_CURVE: SIT_RUN_CICLE for a continuous curve at speed.
#   - BACKWARD: a single slow pure-backward clip (mean_fwd -2.2 m/s, back_frac 1.0).
PICKS = [
    # (clip filename, start_s, end_s, behavior tag for the manifest)
    ("TEST01_FULL_004_YU.pkl",            3.50, 6.50, "high_speed"),
    ("TEST01_FULL_001_YU.pkl",            2.27, 5.77, "high_speed"),
    ("GO_FOWARD_FULLRUN_240HZ_001_YU.pkl", 4.00, 6.50, "high_speed"),
    ("SIT_RUN_CICLE_240HZ_006_YU.pkl",    2.93, 7.43, "yaw_curve"),
    ("GO_BACK_240HZ_001_YU.pkl",          2.00, 5.00, "backward"),
]


# ---------- smoothing (identical to analyze_xs_clips / vis tool) ----------

def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    if window < 3 or arr.shape[0] < window:
        return arr
    kernel = np.ones(window) / window
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, arr)


def smooth_arrays(root_pos, root_quat_wxyz, dof_pos, body_pos, window):
    """Apply the vis tool's preview smoothing. body_pos may be None."""
    if window < 3 or root_pos.shape[0] < window:
        return root_pos, root_quat_wxyz, dof_pos, body_pos
    sm_pos = _moving_average(root_pos, window)
    sm_quat = _moving_average(root_quat_wxyz, window)
    sm_quat = sm_quat / np.linalg.norm(sm_quat, axis=1, keepdims=True).clip(min=1e-9)
    sm_dof = _moving_average(dof_pos, window)
    sm_body = None
    if body_pos is not None and body_pos.ndim == 3 and body_pos.shape[0] == root_pos.shape[0]:
        sm_body = _moving_average(body_pos, window)
    return sm_pos, sm_quat, sm_dof, sm_body


# ---------- core ----------

def process_pick(src_path: Path, start_s: float, end_s: float, out_path: Path):
    with open(src_path, "rb") as f:
        data = pickle.load(f)

    root_pos = np.asarray(data["root_pos"], dtype=np.float64)
    root_quat_xyzw = np.asarray(data["root_rot"], dtype=np.float64)
    dof_pos = np.asarray(data["dof_pos"], dtype=np.float64)
    fps_src = float(np.asarray(data["fps"]).reshape(-1)[0])
    body_pos = data.get("local_body_pos")
    if body_pos is not None:
        body_pos = np.asarray(body_pos, dtype=np.float64)

    N_src = root_pos.shape[0]

    # xyzw -> wxyz for smoothing
    root_quat_wxyz = root_quat_xyzw[:, [3, 0, 1, 2]]

    # Smooth whole clip (matches what pick_xs_clips.py evaluated)
    sm_pos, sm_quat_wxyz, sm_dof, sm_body = smooth_arrays(
        root_pos, root_quat_wxyz, dof_pos, body_pos, SMOOTH_WINDOW
    )

    # Window -> source frame indices
    src_start = max(0, int(round(start_s * fps_src)))
    src_end = min(N_src, int(round(end_s * fps_src)))
    if src_end - src_start < 4:
        raise ValueError(f"window [{start_s},{end_s}]s -> {src_end - src_start} frames is too small")

    win_pos = sm_pos[src_start:src_end]
    win_quat_wxyz = sm_quat_wxyz[src_start:src_end]
    win_dof = sm_dof[src_start:src_end]
    win_body = sm_body[src_start:src_end] if sm_body is not None else None

    # Decimate to TARGET_FPS (k depends on source fps)
    k = max(1, int(round(fps_src / TARGET_FPS)))
    out_pos = win_pos[::k]
    out_quat_wxyz = win_quat_wxyz[::k]
    out_dof = win_dof[::k]
    out_body = win_body[::k] if win_body is not None else None
    out_fps = fps_src / k

    # wxyz -> xyzw for output (preserve source convention)
    out_quat_xyzw = out_quat_wxyz[:, [1, 2, 3, 0]]
    # Renormalize after decimation (cheap insurance)
    norms = np.linalg.norm(out_quat_xyzw, axis=1, keepdims=True).clip(min=1e-9)
    out_quat_xyzw = out_quat_xyzw / norms

    out_data = {
        "root_pos": out_pos,
        "root_rot": out_quat_xyzw,
        "dof_pos": out_dof,
        "fps": out_fps,
    }
    if out_body is not None:
        out_data["local_body_pos"] = out_body
    if "link_body_list" in data:
        out_data["link_body_list"] = data["link_body_list"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(out_data, f)

    return {
        "src_N": N_src,
        "src_fps": fps_src,
        "src_start": src_start,
        "src_end": src_end,
        "decimate_k": k,
        "out_fps": out_fps,
        "out_N": int(out_pos.shape[0]),
        "out_dur_s": out_pos.shape[0] / out_fps,
        "out_shape_dof": tuple(out_dof.shape),
        "out_body_shape": None if out_body is None else tuple(out_body.shape),
        "quat_norm_min": float(norms.min()),
        "quat_norm_max": float(norms.max()),
    }


def roundtrip_check(out_path: Path) -> None:
    """Reload saved pkl and assert schema invariants match what vis tool expects."""
    with open(out_path, "rb") as f:
        d = pickle.load(f)
    assert "root_pos" in d and d["root_pos"].shape[1] == 3, f"{out_path.name}: root_pos bad shape"
    assert "root_rot" in d and d["root_rot"].shape[1] == 4, f"{out_path.name}: root_rot bad shape"
    assert "dof_pos" in d and d["dof_pos"].shape[1] == XS_NUM_DOF, f"{out_path.name}: dof_pos bad shape"
    N = d["root_pos"].shape[0]
    assert d["root_rot"].shape[0] == N and d["dof_pos"].shape[0] == N, f"{out_path.name}: frame count mismatch"
    qnorms = np.linalg.norm(d["root_rot"], axis=1)
    assert float(qnorms.min()) > 0.99 and float(qnorms.max()) < 1.01, f"{out_path.name}: quat not unit-norm"
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    assert abs(fps - TARGET_FPS) < 0.01, f"{out_path.name}: fps {fps} != {TARGET_FPS}"


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src_folder", default=str(DEFAULT_PKL_FOLDER))
    ap.add_argument("--out_folder", default=str(OUT_FOLDER))
    ap.add_argument("--dry_run", action="store_true", help="Print plan only; do not write files.")
    args = ap.parse_args()

    src_folder = Path(args.src_folder)
    out_folder = Path(args.out_folder)

    print(f"Source folder: {src_folder}")
    print(f"Output folder: {out_folder}")
    print(f"Smooth window: {SMOOTH_WINDOW} (native fps); Target fps: {TARGET_FPS}")
    print(f"Picks: {len(PICKS)}")
    print()

    if args.dry_run:
        for name, s, e, tag in PICKS:
            src = src_folder / name
            out = out_folder / f"{src.stem}_trim_{int(round(s*1000)):04d}_{int(round(e*1000)):04d}.pkl"
            print(f"  [{tag:>11}] {name:<36} [{s:5.2f}-{e:5.2f}s] -> {out.name}")
        return 0

    out_folder.mkdir(parents=True, exist_ok=True)

    manifest = []
    for name, s, e, tag in PICKS:
        src = src_folder / name
        if not src.exists():
            print(f"  MISSING: {src}")
            return 1
        out_name = f"{src.stem}_trim_{int(round(s*1000)):04d}_{int(round(e*1000)):04d}.pkl"
        out = out_folder / out_name
        info = process_pick(src, s, e, out)
        info["clip"] = name
        info["tag"] = tag
        info["out_name"] = out_name
        manifest.append(info)
        print(
            f"  [{tag:>11}] {name:<36} [{s:5.2f}-{e:5.2f}s] "
            f"src {info['src_fps']:.0f}Hz x{info['decimate_k']} -> "
            f"{info['out_N']} frames @ {info['out_fps']:.1f}Hz = {info['out_dur_s']:.2f}s"
        )

    # Roundtrip check
    print("\nRoundtrip validation:")
    for m in manifest:
        out = out_folder / m["out_name"]
        try:
            roundtrip_check(out)
            print(f"  OK  {m['out_name']}")
        except AssertionError as e:
            print(f"  FAIL {e}")
            return 1

    # Manifest
    manifest_path = out_folder / "_manifest.txt"
    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(f"# XS motion picks - smoothed w={SMOOTH_WINDOW}, decimated to {TARGET_FPS}Hz\n")
        f.write(f"# Generated by save_picks_to_motions.py\n")
        f.write(f"# {'clip':<36} {'tag':<12} {'src_fps':>8} {'out_N':>6} {'out_dur_s':>10}\n")
        for m in manifest:
            f.write(
                f"  {m['clip']:<36} {m['tag']:<12} "
                f"{m['src_fps']:>8.0f} {m['out_N']:>6} {m['out_dur_s']:>10.2f}\n"
            )
    print(f"\nManifest written: {manifest_path}")

    print(f"\nDone. {len(manifest)} clips saved to {out_folder}")
    print("Inspect with:")
    print(f"  python vis_pkl_dataset_xs.py --pkl_folder {out_folder}")
    print("(vis defaults to --smooth 0 --decimate 1, so you'll see the saved data as-is.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
