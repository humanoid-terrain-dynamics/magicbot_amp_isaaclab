#!/usr/bin/env python3

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.motion_pkl import apply_height_and_origin_adjustments
from general_motion_retargeting.motion_pkl import build_motion_data
from general_motion_retargeting.utils.lafan1 import load_bvh_file

from _motion_compile import compile_qpos_to_amp
from _motion_compile import read_bvh_fps
from _pkl_utils import motion_pkl_to_qpos
from _pkl_utils import write_qpos_npz


def main():
    parser = argparse.ArgumentParser(description="Retarget a single BVH file to Z1 and export qpos/AMP NPZ artifacts.")
    parser.add_argument("--bvh_file", required=True, type=str, help="Input BVH file")
    parser.add_argument("--output_amp", required=True, type=str, help="Output AMP .npz file")
    parser.add_argument("--output_pkl", default=None, type=str, help="Optional output .pkl file")
    parser.add_argument("--output_qpos", default=None, type=str, help="Optional output qpos .npz file")
    parser.add_argument("--format", choices=["lafan1", "nokov"], default="lafan1")
    parser.add_argument("--robot", default="dreame_z1")
    parser.add_argument(
        "--motion_fps",
        default=None,
        type=float,
        help="Source BVH frame rate. Default (None) auto-detects from the BVH 'Frame Time' "
             "header. Hardcoding a wrong value distorts timing (e.g. 120 for a 30 fps "
             "LAFAN1 file plays 4x too fast).",
    )
    parser.add_argument("--output_fps", default=50, type=int, help="Output AMP frame rate")
    parser.add_argument(
        "--ik_config_path",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "bvh_lafan1_to_z1_24dof.json"),
        type=str,
        help="IK config JSON file",
    )
    parser.add_argument("--height_adjust", action="store_true")
    parser.add_argument("--perframe_height_adjust", action="store_true")
    parser.add_argument("--ground_offset", default=0.0, type=float)
    parser.add_argument("--root_origin_offset", action="store_true")
    parser.add_argument(
        "--start_frame",
        default=None,
        type=int,
        help="Optional 0-based inclusive start frame; retarget only frames [start_frame, end_frame).",
    )
    parser.add_argument(
        "--end_frame",
        default=None,
        type=int,
        help="Optional 0-based exclusive end frame. Default = full clip.",
    )
    args = parser.parse_args()

    bvh_file = Path(args.bvh_file).expanduser().resolve()
    output_amp = Path(args.output_amp).expanduser().resolve()
    output_pkl = None if args.output_pkl is None else Path(args.output_pkl).expanduser().resolve()
    output_qpos = None if args.output_qpos is None else Path(args.output_qpos).expanduser().resolve()

    # Source FPS: auto-detect from the BVH 'Frame Time' header unless explicitly overridden.
    detected_fps = read_bvh_fps(bvh_file)
    if args.motion_fps is None:
        source_fps = detected_fps
        print(f"[info] {bvh_file.name}: auto-detected {source_fps:.6g} fps from Frame Time")
    else:
        source_fps = float(args.motion_fps)
        if abs(source_fps - detected_fps) > 1e-3:
            print(
                f"[warn] --motion_fps={source_fps} overrides BVH Frame Time "
                f"({detected_fps:.6g} fps) for {bvh_file.name}"
            )

    frames, actual_human_height = load_bvh_file(str(bvh_file), format=args.format)

    # Optional sub-slice of the BVH (0-based, half-open [start, end)) so we only retarget
    # a chosen window (e.g. a few clean gait cycles) instead of the full clip.
    total_frames = len(frames)
    start_idx = 0 if args.start_frame is None else max(0, int(args.start_frame))
    end_idx = total_frames if args.end_frame is None else min(total_frames, int(args.end_frame))
    if start_idx != 0 or end_idx != total_frames:
        if end_idx <= start_idx:
            raise ValueError(
                f"--end_frame ({end_idx}) must exceed --start_frame ({start_idx}); "
                f"clip has {total_frames} frames"
            )
        print(
            f"[slice] {bvh_file.name}: frames [{start_idx}, {end_idx}) of {total_frames} "
            f"= {end_idx - start_idx} frames ({(end_idx - start_idx) / source_fps:.2f}s at {source_fps:g} fps)"
        )
        frames = frames[start_idx:end_idx]

    retargeter = GMR(
        src_human=f"bvh_{args.format}",
        tgt_robot=args.robot,
        actual_human_height=actual_human_height,
        ik_config_path=args.ik_config_path,
    )

    qpos_list = [retargeter.retarget(frame) for frame in frames]
    motion_data = build_motion_data(qpos_list, retargeter.xml_file, source_fps)
    apply_height_and_origin_adjustments(
        motion_data,
        retargeter.xml_file,
        height_adjust=args.height_adjust,
        perframe_height_adjust=args.perframe_height_adjust,
        root_origin_offset=args.root_origin_offset,
        ground_offset=args.ground_offset,
    )

    if output_pkl is not None:
        output_pkl.parent.mkdir(parents=True, exist_ok=True)
        with open(output_pkl, "wb") as f:
            pickle.dump(motion_data, f)

    qpos = motion_pkl_to_qpos(motion_data)
    if output_qpos is not None:
        write_qpos_npz(output_qpos, qpos, source_fps)

    compile_qpos_to_amp(
        qpos=qpos,
        input_fps=source_fps,
        output_fps=args.output_fps,
        output_file=output_amp,
        xml_file=Path(retargeter.xml_file),
    )
    print(
        f"[done] {bvh_file} -> {output_amp}  "
        f"(source {source_fps:g} fps -> {args.output_fps} fps, {len(qpos_list)} src frames, "
        f"{len(qpos_list) / source_fps:.2f}s real duration)"
    )


if __name__ == "__main__":
    main()
