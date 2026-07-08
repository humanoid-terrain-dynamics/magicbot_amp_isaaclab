# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 filtered self-collision between upper and lower body."""

from __future__ import annotations

from pxr import Usd, UsdPhysics

import isaacsim.core.utils.stage as stage_utils
from isaaclab.sim.utils import find_first_matching_prim, find_matching_prims

Z1_LOWER_BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "left_foot_toe_link",
    "left_foot_heel_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "right_foot_toe_link",
    "right_foot_heel_link",
)

Z1_UPPER_BODY_NAMES = (
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
    "head_link",
)


def _resolve_link_prim_path(robot_root: str, body_name: str) -> str | None:
    path = f"{robot_root}/{body_name}"
    prim = find_first_matching_prim(path)
    if prim is not None and prim.IsValid():
        return path
    return None


def _add_filtered_pair(stage: Usd.Stage, source_path: str, target_path: str) -> bool:
    src = stage.GetPrimAtPath(source_path)
    if not src.IsValid():
        return False
    tgt = stage.GetPrimAtPath(target_path)
    if not tgt.IsValid():
        return False
    if not src.HasAPI(UsdPhysics.FilteredPairsAPI):
        UsdPhysics.FilteredPairsAPI.Apply(src)
    rel = UsdPhysics.FilteredPairsAPI(src).GetFilteredPairsRel()
    for existing in rel.GetTargets():
        if existing.pathString == target_path:
            return False
    rel.AddTarget(target_path)
    return True


def _apply_pairs_for_robot(stage: Usd.Stage, robot_root: str) -> int:
    lower_paths = [_resolve_link_prim_path(robot_root, n) for n in Z1_LOWER_BODY_NAMES]
    lower_paths = [p for p in lower_paths if p is not None]
    upper_paths = [_resolve_link_prim_path(robot_root, n) for n in Z1_UPPER_BODY_NAMES]
    upper_paths = [p for p in upper_paths if p is not None]

    added = 0
    for upper_path in upper_paths:
        for lower_path in lower_paths:
            if upper_path == lower_path:
                continue
            if _add_filtered_pair(stage, upper_path, lower_path):
                added += 1
            if _add_filtered_pair(stage, lower_path, upper_path):
                added += 1
    return added


def apply_z1_upper_lower_filtered_pairs_pre_sim() -> int:
    """Ignore upper-vs-lower self-collisions on every env Robot before the first sim.reset()."""
    stage = stage_utils.get_current_stage()
    robot_prims = find_matching_prims("/World/envs/env_*/Robot", stage=stage)
    if not robot_prims:
        robot_prim = find_first_matching_prim("/World/envs/env_0/Robot", stage=stage)
        robot_prims = [robot_prim] if robot_prim is not None else []

    total = 0
    for robot_prim in robot_prims:
        if robot_prim is None or not robot_prim.IsValid():
            continue
        total += _apply_pairs_for_robot(stage, robot_prim.GetPath().pathString)
    return total
