# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 transfer training config with a 6 m/s forward-velocity curriculum target."""

from __future__ import annotations

import math

from isaaclab.utils import configclass

from legged_lab.envs.base.base_config import CommandRangesCfg, CommandsCfg
from legged_lab.envs.dreame.walk_z1_transfer_cfg import (
    DreameZ1TransferWalkAgentCfg,
    DreameZ1TransferWalkFlatEnvCfg,
)


@configclass
class DreameZ1TransferVx6WalkFlatEnvCfg(DreameZ1TransferWalkFlatEnvCfg):
    commands: CommandsCfg = CommandsCfg(
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.10,
        rel_turn_in_place_envs=0.0,
        rel_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.5,
        debug_vis=False,
        enable_lin_vel_x_curriculum=True,
        lin_vel_x_final_max=6.0,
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
class DreameZ1TransferVx6WalkAgentCfg(DreameZ1TransferWalkAgentCfg):
    experiment_name = "walk_z1_transfer_vx6"
    neptune_project = "walk_z1_transfer_vx6"
    wandb_project = "walk_z1_transfer_vx6"
