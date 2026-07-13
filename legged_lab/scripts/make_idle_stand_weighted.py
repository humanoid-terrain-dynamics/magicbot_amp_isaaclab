#!/usr/bin/env python3
"""Generate MotionWeight variants of the XS idle-stand AMP clip so its sampling
fraction = f when combined with the 5 XS run clips.

AMPLoader samples clips with P(clip_i) = MotionWeight_i / sum(MotionWeight) (clip-level,
not frame-level — `rsl_rl/rsl_rl/utils/motion_loader.py:132,143`). With 5 run clips
(total weight S_run) + 1 idle clip (weight w_idle), the standing sampling fraction is
w_idle / (w_idle + S_run). To hit a target fraction f:

    w_idle = S_run * f / (1 - f)

This reads the actual run-clip MotionWeights (does not hardcode), computes w_idle for
each requested f, and writes `idle_stand_xs_15dof_s0p{N}.txt` into BOTH the expert and
visualization `xs_idle_stand/` dirs. seed012 (f=0.2) and seed013 (f=0.1) point their
`amp_motion_files` at the matching variant, so the AMP prior's standing fraction mirrors
`rel_standing_envs`.

Usage:
    python legged_lab/scripts/make_idle_stand_weighted.py                 # f=0.2, 0.1
    python legged_lab/scripts/make_idle_stand_weighted.py --fractions 0.2 0.1 0.3
"""
import argparse
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_DREAME = os.path.normpath(os.path.join(_HERE, "..", "envs", "dreame"))

# Must match _XS_RUN_CLIPS in legged_lab/envs/dreame/xs_run_cfg.py.
_RUN_CLIPS = [
    "GO_FOWARD_FULLRUN_240HZ_001_YU_trim_4000_6500.txt",
    "TEST01_FULL_001_YU_trim_2270_5770.txt",
    "TEST01_FULL_004_YU_trim_3500_6500.txt",
    "SIT_RUN_CICLE_240HZ_006_YU_trim_2930_7430.txt",
    "GO_BACK_240HZ_001_YU_trim_2000_5000.txt",
]


def sum_run_weights(expert_run_dir: float) -> float:
    total = 0.0
    for name in _RUN_CLIPS:
        with open(os.path.join(expert_run_dir, name), encoding="utf-8") as f:
            total += float(json.load(f)["MotionWeight"])
    return total


def write_variant(src: str, dst: str, mw: float) -> None:
    with open(src, encoding="utf-8") as f:
        j = json.load(f)
    j["MotionWeight"] = float(mw)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(j, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.2, 0.1],
                    help="target standing fractions (default 0.2 0.1)")
    args = ap.parse_args()

    expert_idle = os.path.join(_DREAME, "datasets", "motion_amp_expert", "xs_idle_stand")
    viz_idle = os.path.join(_DREAME, "datasets", "motion_visualization", "xs_idle_stand")
    expert_run = os.path.join(_DREAME, "datasets", "motion_amp_expert", "xs_run")
    src_expert = os.path.join(expert_idle, "idle_stand_xs_15dof.txt")
    src_viz = os.path.join(viz_idle, "idle_stand_xs_15dof.txt")
    for src in (src_expert, src_viz):
        if not os.path.exists(src):
            raise FileNotFoundError(f"idle_stand source missing: {src}")

    s_run = sum_run_weights(expert_run)
    print(f"S_run (sum of {len(_RUN_CLIPS)} run-clip MotionWeights) = {s_run}")
    for f in args.fractions:
        if not 0.0 < f < 1.0:
            raise ValueError(f"fraction must be in (0,1), got {f}")
        w = s_run * f / (1.0 - f)
        achieved = w / (w + s_run)
        tag = f"s0p{int(round(f * 10))}"
        print(f"  f={f:.2f}: idle MotionWeight={w:.4f}  (check fraction={achieved:.4f})")
        write_variant(src_expert, os.path.join(expert_idle, f"idle_stand_xs_15dof_{tag}.txt"), w)
        write_variant(src_viz, os.path.join(viz_idle, f"idle_stand_xs_15dof_{tag}.txt"), w)
    print("done.")


if __name__ == "__main__":
    main()
