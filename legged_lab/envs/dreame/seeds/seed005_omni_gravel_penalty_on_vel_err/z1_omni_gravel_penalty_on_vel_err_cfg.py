# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Seed005 Z1 omni gravel variant with stronger command velocity-error penalties."""

from __future__ import annotations

import copy

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.envs.dreame.seeds.seed004_omni_gravel.z1_omni_gravel_cfg import (
    Seed004Z1OmniGravelAgentCfg,
    Seed004Z1OmniGravelEnvCfg,
    Seed004Z1OmniGravelRewardCfg,
)


@configclass
class Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg(Seed004Z1OmniGravelRewardCfg):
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


@configclass
class Seed005Z1OmniGravelPenaltyOnVelErrEnvCfg(Seed004Z1OmniGravelEnvCfg):
    reward = Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg()
    reward_weight_curriculum_targets = copy.deepcopy(Seed004Z1OmniGravelEnvCfg().reward_weight_curriculum_targets)
    reward_weight_curriculum_targets.update(
        {
            "lin_vel_x_cmd_error_l2": -1.5,
            "lin_vel_y_cmd_error_l2": -3.0,
            "ang_vel_z_cmd_error_l2": -2.5,
        }
    )


@configclass
class Seed005Z1OmniGravelPenaltyOnVelErrAgentCfg(Seed004Z1OmniGravelAgentCfg):
    seed = 5
    experiment_name = "walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err"
    neptune_project = "walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err"
    wandb_project = "walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err"
