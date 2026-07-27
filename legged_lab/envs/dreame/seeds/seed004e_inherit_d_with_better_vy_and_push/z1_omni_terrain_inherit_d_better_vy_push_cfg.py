# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 omni-run seed004e: seed004d plus stronger lateral tracking and push robustness."""

from __future__ import annotations

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.envs.base.base_config import (
    CommandRangesCfg,
    CommandsCfg,
)
from ..seed004d_inherit_c_with_terrain_better_vx_tracking import (
    z1_omni_terrain_inherit_c_better_vx_tracking_cfg as seed004d_cfg,
)


@configclass
class Seed004eZ1OmniTerrainInheritDBetterVyPushRewardCfg(
    seed004d_cfg.Seed004dZ1OmniTerrainInheritCBetterVxTrackingRewardCfg
):
    lin_vel_y_cmd_error_l2 = RewTerm(
        func=mdp.lin_vel_y_command_error_l2,
        weight=-3.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 2.0},
    )


@configclass
@configclass
class Seed004eZ1OmniTerrainInheritDBetterVyPushEnvCfg(
    seed004d_cfg.Seed004dZ1OmniTerrainInheritCBetterVxTrackingEnvCfg
):
    reward = Seed004eZ1OmniTerrainInheritDBetterVyPushRewardCfg()
    reward_weight_curriculum_targets: dict[str, float] = {
        "lin_vel_z_l2": -0.3,
        "ang_vel_xy_l2": -0.6,
        "feet_force": -0.003,
        "action_rate_l2": -0.005,
        "body_orientation_l2": -2.5,
        "feet_slide": -0.5,
        "lin_vel_x_cmd_error_l2": -1.5,
        "lin_vel_y_cmd_error_l2": -3.0,
        "ang_vel_z_cmd_error_l2": -1.5,
        "gait_feet_contact_number": 2.5,
        "feet_air_time": 1.0,
        "feet_height_from_ground": 0.35,
    }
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
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-1.5, 1.5),
            heading=(-math.pi, math.pi),
        ),
    )

    def __post_init__(self):
        parent_post_init = getattr(super(), "__post_init__", None)
        if parent_post_init is not None:
            parent_post_init()
        self.domain_rand.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(6.0, 10.0),
            params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.5, 1.5)}},
        )


@configclass
class Seed004eZ1OmniTerrainInheritDBetterVyPushAgentCfg(
    seed004d_cfg.Seed004dZ1OmniTerrainInheritCBetterVxTrackingAgentCfg
):
    seed = 4
    experiment_name = "walk_z1_omni_run_seed004e_inherit_d_with_better_vy_and_push"
    neptune_project = "walk_z1_omni_run_seed004e_inherit_d_with_better_vy_and_push"
    wandb_project = "walk_z1_omni_run_seed004e_inherit_d_with_better_vy_and_push"
