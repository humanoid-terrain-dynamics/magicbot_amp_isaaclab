# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 transfer training config using curated Z1 AMP expert clips."""

from __future__ import annotations

import math
import os

from isaaclab.utils import configclass

from legged_lab.envs.base.base_config import CommandRangesCfg, CommandsCfg
from legged_lab.envs.dreame.walk_cfg import DreameWalkAgentCfg, DreameWalkFlatEnvCfg

_DREAME_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_Z1_TRANSFER_AMP_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_amp_expert", "z1_transfer")
_Z1_TRANSFER_VIZ_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization", "z1_transfer")


@configclass
class DreameZ1TransferWalkFlatEnvCfg(DreameWalkFlatEnvCfg):
    amp_motion_files_display = [
        os.path.join(_Z1_TRANSFER_VIZ_DIR, "idle_stand_090.txt"),
        os.path.join(_Z1_TRANSFER_VIZ_DIR, "run_ahead_high_fast_004_trim_0180_0600.txt"),
        os.path.join(_Z1_TRANSFER_VIZ_DIR, "run2_subject1__pure_run_03298__slice_00050_00150.txt"),
        os.path.join(_Z1_TRANSFER_VIZ_DIR, "run2_subject1__pure_run_03298__slice_00050_00150_mirror.txt"),
        os.path.join(_Z1_TRANSFER_VIZ_DIR, "walk_ahead_002_trim_0450_1500.txt"),
    ]
    commands: CommandsCfg = CommandsCfg(
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.10,
        rel_turn_in_place_envs=0.0,
        rel_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.5,
        debug_vis=False,
        enable_lin_vel_x_curriculum=True,
        lin_vel_x_final_max=3.5,
        lin_vel_x_curriculum_steps=5_000_000,
        lin_vel_x_curriculum_reward_term="track_lin_vel_xy_exp",
        lin_vel_x_curriculum_threshold_ratio=0.8,
        lin_vel_x_curriculum_increment=0.25,
        ranges=CommandRangesCfg(
            lin_vel_x=(0.5, 2.8),
            lin_vel_y=(-0.1, 0.1),
            ang_vel_z=(-0.2, 0.2),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class DreameZ1TransferWalkAgentCfg(DreameWalkAgentCfg):
    experiment_name = "walk_z1_transfer"
    neptune_project = "walk_z1_transfer"
    wandb_project = "walk_z1_transfer"
    amp_motion_files = [
        os.path.join(_Z1_TRANSFER_AMP_DIR, "idle_stand_090.txt"),
        os.path.join(_Z1_TRANSFER_AMP_DIR, "run_ahead_high_fast_004_trim_0180_0600.txt"),
        os.path.join(_Z1_TRANSFER_AMP_DIR, "run2_subject1__pure_run_03298__slice_00050_00150.txt"),
        os.path.join(_Z1_TRANSFER_AMP_DIR, "run2_subject1__pure_run_03298__slice_00050_00150_mirror.txt"),
        os.path.join(_Z1_TRANSFER_AMP_DIR, "walk_ahead_002_trim_0450_1500.txt"),
    ]
