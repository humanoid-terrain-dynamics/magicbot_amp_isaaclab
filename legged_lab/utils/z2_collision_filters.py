# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z2 head external collision + filtered self-collision vs upper body."""

from __future__ import annotations

from pxr import Usd, UsdPhysics

import isaacsim.core.utils.stage as stage_utils
from isaaclab.sim.utils import find_first_matching_prim, find_matching_prims

# Links that carry head collision (head_pitch has no collider; keep for FilteredPairs scope).
Z2_HEAD_BODY_NAMES = ("head_pitch_link", "head_yaw_link")

# Upper-body / arm links that overlap the head sphere when self-collisions are enabled.
Z2_HEAD_FILTER_BODY_NAMES = (
    "waist_pitch_link",
    "pelvis",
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
    # Hips (URDF uses rigth_* spelling on the right leg).
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "rigth_hip_pitch_link",
    "rigth_hip_roll_link",
    "rigth_hip_yaw_link",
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
    head_paths = [_resolve_link_prim_path(robot_root, n) for n in Z2_HEAD_BODY_NAMES]
    head_paths = [p for p in head_paths if p is not None]
    filter_paths = [_resolve_link_prim_path(robot_root, n) for n in Z2_HEAD_FILTER_BODY_NAMES]
    filter_paths = [p for p in filter_paths if p is not None]

    added = 0
    for head_path in head_paths:
        for other_path in filter_paths:
            if head_path == other_path:
                continue
            if _add_filtered_pair(stage, head_path, other_path):
                added += 1
            if _add_filtered_pair(stage, other_path, head_path):
                added += 1
    return added


def apply_z2_head_filtered_pairs_pre_sim() -> int:
    """Apply head-vs-upper-body filtered pairs on every env Robot before the first sim.reset().

    Must run after InteractiveScene spawns assets and before SimulationContext.reset() creates
    PhysX tensor views. Do not call make_uninstanceable here (it deletes collision prims).
    """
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
