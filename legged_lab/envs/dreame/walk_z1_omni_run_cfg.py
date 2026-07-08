# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 omni-run training config using the MJLab omni_run/seed1 AMP prior."""

from __future__ import annotations

import math
import os

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.envs.base.base_config import CommandRangesCfg, CommandsCfg
from legged_lab.envs.dreame.walk_cfg import LiteRewardCfg
from legged_lab.envs.dreame.walk_z1_transfer_cfg import (
    DreameZ1TransferWalkAgentCfg,
    DreameZ1TransferWalkFlatEnvCfg,
)

_DREAME_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_Z1_OMNI_RUN_AMP_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_amp_expert", "z1_omni_run_seed1")
_Z1_OMNI_RUN_VIZ_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization", "z1_omni_run_seed1")

_OMNI_RUN_SEED1_CLIPS = [
    "idle_stand_090.txt",
    "run_ahead_high_fast_004.txt",
    "sprint1_subject2_slice_0200_0260.txt",
    "sprint1_subject4_slice_0330_0420.txt",
    "walk_around_left_001.txt",
    "walk_around_left_high_001.txt",
    "walk_around_left_high_001_mirror.txt",
    "walk_around_right_001.txt",
    "walk_around_right_high_002.txt",
    "walk_back_002.txt",
    "walk_back_002_mirror.txt",
]


@configclass
class DreameZ1OmniRunRewardCfg(LiteRewardCfg):
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=4.0, params={"std": 0.35})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=3.5, params={"std": 0.30})
    lin_vel_x_cmd_error_l2 = RewTerm(
        func=mdp.lin_vel_x_command_error_l2,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 3.0},
    )
    lin_vel_y_cmd_error_l2 = RewTerm(
        func=mdp.lin_vel_y_command_error_l2,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 2.0},
    )
    ang_vel_z_cmd_error_l2 = RewTerm(
        func=mdp.ang_vel_z_command_error_l2,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 2.0},
    )
    ang_vel_xy_l2 = RewTerm(
        func=mdp.ang_vel_xy_l2,
        weight=-0.6,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2,
        weight=-2.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")},
    )


@configclass
class DreameZ1OmniRunFlatEnvCfg(DreameZ1TransferWalkFlatEnvCfg):
    amp_motion_files_display = [os.path.join(_Z1_OMNI_RUN_VIZ_DIR, name) for name in _OMNI_RUN_SEED1_CLIPS]
    reward = DreameZ1OmniRunRewardCfg()
    enable_cmd_tracking_termination: bool = True
    cmd_tracking_fail_time_s: float = 3.0
    cmd_tracking_min_lin_cmd: float = 0.2
    cmd_tracking_min_yaw_cmd: float = 0.2
    cmd_tracking_lin_err_threshold: float = 0.35
    cmd_tracking_yaw_err_threshold: float = 0.25
    reward_weight_curriculum_targets: dict[str, float] = {
        "lin_vel_z_l2": -0.3,
        "ang_vel_xy_l2": -0.6,
        "feet_force": -0.003,
        "action_rate_l2": -0.005,
        "body_orientation_l2": -2.5,
        "feet_slide": -0.5,
        "lin_vel_x_cmd_error_l2": -1.0,
        "lin_vel_y_cmd_error_l2": -2.0,
        "ang_vel_z_cmd_error_l2": -1.5,
    }
    commands: CommandsCfg = CommandsCfg(
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.10,
        rel_turn_in_place_envs=0.12,
        rel_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.5,
        debug_vis=False,
        enable_lin_vel_x_curriculum=False,
        lin_vel_x_final_max=None,
        lin_vel_x_curriculum_steps=5_000_000,
        lin_vel_x_curriculum_reward_term="track_lin_vel_xy_exp",
        lin_vel_x_curriculum_threshold_ratio=0.8,
        lin_vel_x_curriculum_increment=0.25,
        ranges=CommandRangesCfg(
            lin_vel_x=(-1.0, 3.0),
            lin_vel_y=(-0.5, 0.5),
            ang_vel_z=(-1.5, 1.5),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class DreameZ1OmniRunAgentCfg(DreameZ1TransferWalkAgentCfg):
    experiment_name = "walk_z1_omni_run"
    neptune_project = "walk_z1_omni_run"
    wandb_project = "walk_z1_omni_run"
    amp_motion_files = [os.path.join(_Z1_OMNI_RUN_AMP_DIR, name) for name in _OMNI_RUN_SEED1_CLIPS]
