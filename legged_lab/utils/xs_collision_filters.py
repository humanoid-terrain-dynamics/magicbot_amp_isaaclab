# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""XS external collision filtering for non-contact training bodies."""

from __future__ import annotations

from pxr import Sdf, Usd, UsdPhysics

import isaacsim.core.utils.stage as stage_utils
from isaaclab.sim.utils import find_first_matching_prim, find_matching_prims

# Keep collision geometry on every link so the URDF importer preserves all rigid
# bodies and joints. Only these links should produce terrain contact in training.
XS_TRAINING_CONTACT_BODY_NAMES = (
    "pelvis",
    "waist_yaw_link",
    "left_knee_pitch_link",
    "right_knee_pitch_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_elbow_pitch_link",
    "right_elbow_pitch_link",
)

XS_NON_CONTACT_BODY_NAMES = (
    "left_hip_yaw_link",
    "left_hip_roll_link",
    "left_hip_pitch_link",
    "right_hip_yaw_link",
    "right_hip_roll_link",
    "right_hip_pitch_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
)


def _resolve_link_prim_path(robot_root: str, body_name: str) -> str | None:
    path = f"{robot_root}/{body_name}"
    prim = find_first_matching_prim(path)
    if prim is not None and prim.IsValid():
        return path
    return None


def _ground_prim_paths(stage: Usd.Stage) -> list[str]:
    paths = ["/World/ground"]
    paths.extend(prim.GetPath().pathString for prim in find_matching_prims("/World/ground/.*", stage=stage))

    valid_paths: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if path in seen:
            continue
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            valid_paths.append(path)
            seen.add(path)
    return valid_paths


def _set_filtered_targets(stage: Usd.Stage, source_path: str, target_paths: list[str]) -> int:
    src = stage.GetPrimAtPath(source_path)
    if not src.IsValid():
        return 0
    valid_targets = []
    for target_path in target_paths:
        tgt = stage.GetPrimAtPath(target_path)
        if tgt.IsValid():
            valid_targets.append(target_path)
    if not valid_targets:
        return 0

    if not src.HasAPI(UsdPhysics.FilteredPairsAPI):
        UsdPhysics.FilteredPairsAPI.Apply(src)
    rel = UsdPhysics.FilteredPairsAPI(src).GetFilteredPairsRel()
    existing_targets = list(rel.GetTargets())
    existing_path_strings = {target.pathString for target in existing_targets}
    new_targets = [
        Sdf.Path(target_path)
        for target_path in valid_targets
        if target_path not in existing_path_strings
    ]
    if not new_targets:
        return 0
    rel.SetTargets(existing_targets + new_targets)
    return len(new_targets)


def _apply_pairs_for_robot(stage: Usd.Stage, robot_root: str, ground_paths: list[str]) -> int:
    non_contact_paths = [_resolve_link_prim_path(robot_root, n) for n in XS_NON_CONTACT_BODY_NAMES]
    non_contact_paths = [p for p in non_contact_paths if p is not None]

    added = 0
    for body_path in non_contact_paths:
        added += _set_filtered_targets(stage, body_path, ground_paths)
    return added


def apply_xs_non_contact_ground_filtered_pairs_pre_sim() -> int:
    """Ignore terrain contacts for XS links that are not contact/reward bodies.

    Must run after InteractiveScene spawns assets and before SimulationContext.reset()
    creates PhysX tensor views. This keeps all colliders in the imported articulation
    while making terrain contact effectively foot + reward/termination bodies only.
    """
    stage = stage_utils.get_current_stage()
    ground_paths = _ground_prim_paths(stage)
    if not ground_paths:
        return 0

    robot_prims = find_matching_prims("/World/envs/env_*/Robot", stage=stage)
    if not robot_prims:
        robot_prim = find_first_matching_prim("/World/envs/env_0/Robot", stage=stage)
        robot_prims = [robot_prim] if robot_prim is not None else []

    total = 0
    for robot_prim in robot_prims:
        if robot_prim is None or not robot_prim.IsValid():
            continue
        total += _apply_pairs_for_robot(stage, robot_prim.GetPath().pathString, ground_paths)
    return total
