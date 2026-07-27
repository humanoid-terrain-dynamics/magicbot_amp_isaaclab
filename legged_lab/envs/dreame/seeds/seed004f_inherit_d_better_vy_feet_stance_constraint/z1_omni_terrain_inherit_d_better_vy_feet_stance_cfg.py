# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 omni-run seed004f: seed004d plus a stricter stand-still feet stance constraint, wider vy, and stronger vy tracking.

Exactly three deltas vs seed004d:

  1. Feet stance constraint (stricter) -- add ``feet_x_distance`` + ``feet_y_distance`` at weight
     ``-1.0`` each (2x the seed015 precedent of ``-0.5``). Both terms are command-gated to
     near-zero commands (``feet_x_distance`` on ``||cmd|| < 0.05``, ``feet_y_distance`` on
     ``|vy_cmd| < 0.1``), so they only shape the *standing* foot pose (fore-aft offset + lateral
     spacing) and never perturb the walking/running gait. This is what prioritizes a clean,
     repeatable stand when the velocity command is ``0 0 0``.

  2. Wider lateral command range -- ``lin_vel_y`` from ``(-0.5, 0.5)`` to ``(-1.0, 1.0)`` so the
     policy trains on -- and reacts more actively to -- stronger lateral commands.

  3. Stronger vy tracking -- ``lin_vel_y_cmd_error_l2`` from ``-2.5`` to ``-3.0`` so lateral
     velocity is tracked more aggressively across the now-wider command range.
"""

from __future__ import annotations

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.envs.base.base_config import CommandRangesCfg, CommandsCfg
from ..seed004d_inherit_c_with_terrain_better_vx_tracking import (
    z1_omni_terrain_inherit_c_better_vx_tracking_cfg as seed004d_cfg,
)


@configclass
class Seed004fZ1OmniTerrainInheritDBetterVyFeetStanceRewardCfg(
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
class Seed004fZ1OmniTerrainInheritDBetterVyFeetStanceEnvCfg(
    seed004d_cfg.Seed004dZ1OmniTerrainInheritCBetterVxTrackingEnvCfg
):
    reward = Seed004fZ1OmniTerrainInheritDBetterVyFeetStanceRewardCfg()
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


@configclass
class Seed004fZ1OmniTerrainInheritDBetterVyFeetStanceAgentCfg(
    seed004d_cfg.Seed004dZ1OmniTerrainInheritCBetterVxTrackingAgentCfg
):
    seed = 4
    experiment_name = "walk_z1_omni_run_seed004f_inherit_d_better_vy_feet_stance_constraint"
    neptune_project = "walk_z1_omni_run_seed004f_inherit_d_better_vy_feet_stance_constraint"
    wandb_project = "walk_z1_omni_run_seed004f_inherit_d_better_vy_feet_stance_constraint"
