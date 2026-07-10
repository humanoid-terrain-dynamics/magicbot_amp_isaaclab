#!/usr/bin/env python3
"""Windowed picker for MagicBot XS PKL clips.

For each clip: smooth at native fps, decimate to the AMP expert rate (30 Hz),
then slide 3-5s windows and score them separately for three PURE behaviors:

  HIGH_SPEED   - fast straight run (|net_yaw| small, forward only)
  YAW_CURVE    - running with substantial heading change at speed
  BACKWARD     - slow pure backward motion ("slight" = mean_speed low + mean_fwd<0)

Prints ranked top-N windows per behavior across ALL clips, then proposes a
final 8-pick (3 + 3 + 2). Does NOT save anything; read-only.

Usage:
  python pick_xs_clips.py
  python pick_xs_clips.py --top 8 --target_fps 30 --smooth 24
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# reuse loaders from the analyzer to keep smoothing identical
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_xs_clips import (  # noqa: E402
    DEFAULT_PKL_FOLDER,
    load_raw_arrays,
    smooth_arrays,
    decimate,
    yaw_from_quat_wxyz,
)


# ---------- per-frame signal ----------

def per_frame_signals(root_pos, root_quat, fps):
    """Return (speed, yaw_unwrapped_rad, v_fwd) arrays of length N-1."""
    dxy = np.diff(root_pos[:, :2], axis=0)
    speed = np.linalg.norm(dxy, axis=1) * fps
    yaw = yaw_from_quat_wxyz(root_quat)
    cy, sy = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    vx = dxy[:, 0] * fps
    vy = dxy[:, 1] * fps
    v_fwd = vx * cy + vy * sy
    return speed, yaw, v_fwd


# ---------- window scoring per behavior ----------

WINDOW_OPTIONS_SEC = (3.0, 3.5, 4.0, 4.5, 5.0)

def score_windows(speed, yaw, v_fwd, fps, behavior):
    """Slide windows across the clip and return scored candidates (one per start/length)."""
    N = len(speed)
    out = []
    for w_sec in WINDOW_OPTIONS_SEC:
        wf = int(round(w_sec * fps))
        if wf >= N - 1:
            continue
        step = max(1, wf // 6)  # ~6 offsets per window size
        for start in range(0, N - wf, step):
            end = start + wf
            s_win = speed[start:end]
            vf_win = v_fwd[start:end]
            ms = float(s_win.mean())
            mv = float(vf_win.mean())
            std_s = float(s_win.std())
            ny_rad = float(yaw[min(end, len(yaw) - 1)] - yaw[start])
            ny_deg = ny_rad * 180.0 / np.pi
            bf = float(np.mean(vf_win < -0.3))

            if behavior == "HIGH_SPEED":
                # pure straight fast: no yaw drift, no backward, high mean speed
                if abs(ny_deg) > 15.0:
                    continue
                if bf > 0.05:
                    continue
                if ms < 5.0:
                    continue
                score = ms - 0.4 * std_s  # reward magnitude, mildly penalize flicker
            elif behavior == "YAW_CURVE":
                # speed-coupled heading change, still forward
                if abs(ny_deg) < 25.0:
                    continue
                if bf > 0.05:
                    continue
                if ms < 4.0:
                    continue
                score = ms * (abs(ny_deg) / 45.0)
            elif behavior == "BACKWARD":
                # slow pure backward (微微后退)
                if mv > -0.4:
                    continue
                if ms > 3.5:
                    continue
                if bf < 0.5:
                    continue
                score = -mv  # stronger backward (more negative mv) -> higher score
            else:
                raise ValueError(behavior)

            out.append({
                "start_frame": int(start),
                "end_frame": int(end),
                "start_s": start / fps,
                "end_s": end / fps,
                "w_secs": w_sec,
                "score": score,
                "mean_speed": ms,
                "mean_fwd": mv,
                "net_yaw_deg": ny_deg,
                "back_frac": bf,
                "speed_std": std_s,
            })
    return out


def best_window_per_clip(speed, yaw, v_fwd, fps, behavior):
    cands = score_windows(speed, yaw, v_fwd, fps, behavior)
    return max(cands, key=lambda c: c["score"]) if cands else None


# ---------- table print ----------

def print_ranked(title, rows, top):
    rows = sorted(rows, key=lambda r: r["score"], reverse=True)[:top]
    print(f"\n=== {title} (top {len(rows)}) ===")
    header = (
        f"{'clip':<32} {'start':>6} {'end':>6} {'len':>4} "
        f"{'mean_spd':>8} {'net_yaw':>8} {'mean_fwd':>9} "
        f"{'back_frac':>9} {'score':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['clip']:<32} {r['start_s']:>6.2f} {r['end_s']:>6.2f} {r['w_secs']:>4.1f} "
            f"{r['mean_speed']:>8.2f} {r['net_yaw_deg']:>+8.1f} {r['mean_fwd']:>+9.2f} "
            f"{r['back_frac']:>9.2f} {r['score']:>7.2f}"
        )
    return rows


# ---------- main ----------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkl_folder", default=str(DEFAULT_PKL_FOLDER))
    ap.add_argument("--smooth", type=int, default=24, help="Smoothing window in frames at native fps")
    ap.add_argument("--target_fps", type=float, default=30.0, help="AMP expert output fps")
    ap.add_argument("--top", type=int, default=6, help="Top-N per behavior to print")
    return ap.parse_args()


def main():
    args = parse_args()
    folder = Path(args.pkl_folder)
    files = sorted(folder.rglob("*.pkl"))
    print(f"Loaded {len(files)} clips from {folder}")
    print(f"Smooth w={args.smooth} (native fps); decimate to {args.target_fps} Hz (AMP expert rate)")

    # Preprocess each clip once, reuse for all three behaviors.
    clips = []
    for p in files:
        try:
            rp, rq, dp, fps_src = load_raw_arrays(p)
        except Exception as e:
            print(f"  SKIP {p.name}: {e}")
            continue
        sm_pos, sm_quat, sm_dof = smooth_arrays(rp, rq, dp, args.smooth)
        k = max(1, int(round(fps_src / args.target_fps)))
        sm_pos, sm_quat, sm_dof = decimate([sm_pos, sm_quat, sm_dof], k)
        fps_eff = fps_src / k
        speed, yaw, v_fwd = per_frame_signals(sm_pos, sm_quat, fps_eff)
        clips.append({
            "path": p,
            "fps_eff": fps_eff,
            "N_eff": sm_pos.shape[0],
            "dur_eff_s": sm_pos.shape[0] / fps_eff,
            "speed": speed, "yaw": yaw, "v_fwd": v_fwd,
        })

    print(f"Preprocessed {len(clips)} clips.")

    behaviors = ["HIGH_SPEED", "YAW_CURVE", "BACKWARD"]
    titles = {
        "HIGH_SPEED": "HIGH_SPEED straight (pure fast, |yaw|<15, back<5%)",
        "YAW_CURVE": "YAW_CURVE at speed (|yaw|>=25 while running)",
        "BACKWARD": "BACKWARD slight (slow, mean_fwd<-0.4, back_frac>=0.5)",
    }
    proposed_counts = {"HIGH_SPEED": 3, "YAW_CURVE": 3, "BACKWARD": 2}

    behavior_top = {}
    for beh in behaviors:
        rows = []
        for c in clips:
            best = best_window_per_clip(c["speed"], c["yaw"], c["v_fwd"], c["fps_eff"], beh)
            if best is None:
                continue
            best["clip"] = c["path"].name
            best["clip_path"] = c["path"]
            best["fps_src"] = c["fps_eff"] * max(1, int(round(c["fps_eff"] / args.target_fps)))  # rough
            rows.append(best)
        behavior_top[beh] = print_ranked(titles[beh], rows, args.top)

    # Final proposed 8-pick
    print("\n" + "=" * 96)
    print("PROPOSED 8-PICK  (3 HIGH_SPEED + 3 YAW_CURVE + 2 BACKWARD)")
    print("=" * 96)
    final = []
    for beh in behaviors:
        picks = behavior_top[beh][:proposed_counts[beh]]
        for i, p in enumerate(picks, 1):
            tag = f"{beh}[{i}]"
            final.append((tag, p))
            print(
                f"  {tag:<14} {p['clip']:<32} [{p['start_s']:>5.2f}-{p['end_s']:>5.2f}s] "
                f"mean_spd={p['mean_speed']:>5.2f} net_yaw={p['net_yaw_deg']:>+6.1f} "
                f"mean_fwd={p['mean_fwd']:>+6.2f} back={p['back_frac']:.2f}"
            )

    print(f"\nTotal picked: {len(final)} clips")
    print("\nNext step: on your approval I will save each window as a smoothed+decimated")
    print("pkl under magicbot-XS/motions/ named <stem>_trim_<start_ms>_<end_ms>.pkl (30 Hz).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
