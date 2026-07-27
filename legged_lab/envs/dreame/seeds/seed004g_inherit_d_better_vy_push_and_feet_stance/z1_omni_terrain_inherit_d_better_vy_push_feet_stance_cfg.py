# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 omni-run seed004g: seed004d plus the union of seed004e and seed004f deltas.

Exactly four deltas vs seed004d (this is seed004e + seed004f combined):

  1. Stronger vy tracking -- ``lin_vel_y_cmd_error_l2`` from ``-2.5`` to ``-3.0`` (seed004e & f).
  2. Wider lateral command range -- ``lin_vel_y`` from ``(-0.5, 0.5)`` to ``(-1.0, 1.0)`` (seed004e & f).
  3. Stronger & more-frequent lateral push -- the inherited base ``push_robot`` (interval
     ``(10.0, 15.0) s``, y ``(-1.0, 1.0)``) is reassigned to interval ``(6.0, 10.0) s`` and
     y ``(-1.5, 1.5)`` (seed004e). All three seeds inherit a push from ``DreameWalkFlatEnvCfg``;
     this tightens it rather than adding it.
  4. Stand-still feet stance constraint -- ``feet_x_distance`` + ``feet_y_distance`` at weight
     ``-1.0`` each, command-gated to near-zero commands so they only shape the standing foot
     pose (seed004f).
"""

from __future__ import annotations

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.envs.base.base_config import CommandRangesCfg, CommandsCfg
from ..seed004d_inherit_c_with_terrain_better_vx_tracking import (
    z1_omni_terrain_inherit_c_better_vx_tracking_cfg as seed004d_cfg,
)


@configclass
class Seed004gZ1OmniTerrainInheritDBetterVyPushFeetStanceRewardCfg(
    seed004d_cfg.Seed004dZ1OmniTerrainInheritCBetterVxTrackingRewardCfg
):
    lin_vel_y_cmd_error_l2 = RewTerm(
        func=mdp.lin_vel_y_command_error_l2,
        weight=-3.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 2.0},
    )
    feet_x_distance = RewTerm(
        func=mdp.feet_x_distance,
        weight=-1.0,
        params={"cmd_threshold": 0.05},
    )
    feet_y_distance = RewTerm(
        func=mdp.feet_y_distance,
        weight=-1.0,
    )


@configclass
class Seed004gZ1OmniTerrainInheritDBetterVyPushFeetStanceEnvCfg(
    seed004d_cfg.Seed004dZ1OmniTerrainInheritCBetterVxTrackingEnvCfg
):
    reward = Seed004gZ1OmniTerrainInheritDBetterVyPushFeetStanceRewardCfg()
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
        "feet_x_distance": -1.0,
        "feet_y_distance": -1.0,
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
class Seed004gZ1OmniTerrainInheritDBetterVyPushFeetStanceAgentCfg(
    seed004d_cfg.Seed004dZ1OmniTerrainInheritCBetterVxTrackingAgentCfg
):
    seed = 4
    experiment_name = "walk_z1_omni_run_seed004g_inherit_d_better_vy_push_and_feet_stance"
    neptune_project = "walk_z1_omni_run_seed004g_inherit_d_better_vy_push_and_feet_stance"
    wandb_project = "walk_z1_omni_run_seed004g_inherit_d_better_vy_push_and_feet_stance"
