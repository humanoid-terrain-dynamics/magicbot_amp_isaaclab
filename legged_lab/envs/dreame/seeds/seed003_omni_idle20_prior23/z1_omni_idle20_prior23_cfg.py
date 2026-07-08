# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 omni-run seed003 variant with 20% standing commands and ~23% idle AMP prior."""

from __future__ import annotations

import os
import math

from isaaclab.utils import configclass

from legged_lab.envs.base.base_config import CommandRangesCfg, CommandsCfg
from legged_lab.envs.dreame.walk_z1_omni_run_cfg import (
    DreameZ1OmniRunAgentCfg,
    DreameZ1OmniRunFlatEnvCfg,
)

_DREAME_PKG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_Z1_OMNI_RUN_SEED3_AMP_DIR = os.path.join(
    _DREAME_PKG_DIR, "datasets", "motion_amp_expert", "z1_omni_run_seed3_idleboost"
)
_Z1_OMNI_RUN_SEED3_VIZ_DIR = os.path.join(
    _DREAME_PKG_DIR, "datasets", "motion_visualization", "z1_omni_run_seed3_idleboost"
)

_OMNI_RUN_SEED3_CLIPS = [
    "idle_stand_090.txt",
    "idle_stand_090_boost_a.txt",
    "idle_stand_090_boost_b.txt",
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
class Seed003Z1OmniIdle20Prior23EnvCfg(DreameZ1OmniRunFlatEnvCfg):
    commands: CommandsCfg = CommandsCfg(
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.20,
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
    amp_motion_files_display = [os.path.join(_Z1_OMNI_RUN_SEED3_VIZ_DIR, name) for name in _OMNI_RUN_SEED3_CLIPS]


@configclass
class Seed003Z1OmniIdle20Prior23AgentCfg(DreameZ1OmniRunAgentCfg):
    seed = 3
    experiment_name = "walk_z1_omni_run_seed003_idle20_prior23"
    neptune_project = "walk_z1_omni_run_seed003_idle20_prior23"
    wandb_project = "walk_z1_omni_run_seed003_idle20_prior23"
    amp_motion_files = [os.path.join(_Z1_OMNI_RUN_SEED3_AMP_DIR, name) for name in _OMNI_RUN_SEED3_CLIPS]
