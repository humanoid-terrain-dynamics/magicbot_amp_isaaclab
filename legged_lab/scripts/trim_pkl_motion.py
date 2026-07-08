#!/usr/bin/env python3
"""Trim a mocap PKL by frame range, preserving the original dictionary structure."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


FRAME_KEYS = (
    "root_pos",
    "root_rot",
    "dof_pos",
    "root_lin_vel",
    "root_ang_vel",
    "dof_vel",
    "BASE_POS",
    "BASE_ROT",
    "JOINT_POS",
)


def _load_motion(path: Path):
    with path.open("rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            import joblib

            return joblib.load(path)


def _slice_value(value, start: int, stop: int):
    if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] >= stop:
        return value[start:stop].copy()
    if isinstance(value, list) and len(value) >= stop:
        return value[start:stop]
    return value


def trim_motion(input_path: Path, output_path: Path, start: int, stop: int) -> dict:
    raw = _load_motion(input_path)
    if not isinstance(raw, dict):
        raise TypeError(f"Expected dict PKL payload, got {type(raw)}")

    out = dict(raw)
    for key in FRAME_KEYS:
        if key in out:
            out[key] = _slice_value(out[key], start, stop)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source PKL path")
    parser.add_argument("--start", type=int, required=True, help="Inclusive start frame")
    parser.add_argument("--stop", type=int, required=True, help="Exclusive stop frame")
    parser.add_argument("--output", type=Path, required=True, help="Output PKL path")
    args = parser.parse_args()

    if args.start < 0 or args.stop <= args.start:
        raise ValueError("Require 0 <= start < stop")

    trimmed = trim_motion(args.input.resolve(), args.output.resolve(), args.start, args.stop)
    fps = trimmed.get("fps", trimmed.get("frame_rate", 30.0))
    if hasattr(fps, "item"):
        fps = fps.item()
    fps = float(fps or 30.0)
    n = None
    if "root_pos" in trimmed:
        n = int(np.asarray(trimmed["root_pos"]).shape[0])
    elif "BASE_POS" in trimmed:
        n = int(np.asarray(trimmed["BASE_POS"]).shape[0])
    print(
        f"trimmed {args.input.name} -> {args.output.name} | "
        f"frames=[{args.start},{args.stop}) | kept={n} | duration={n / fps:.3f}s"
    )


if __name__ == "__main__":
    main()
