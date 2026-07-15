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
from legged_lab.envs.dreame.seeds.seed003_omni_idle20_prior23.z1_omni_idle20_prior23_cfg import (
    Seed003Z1OmniIdle20Prior23AgentCfg,
    Seed003Z1OmniIdle20Prior23EnvCfg,
)
from legged_lab.envs.dreame.seeds.seed004_omni_gravel.z1_omni_gravel_cfg import (
    stand_still_ang_vel_l2,
    stand_still_lin_vel_l2,
)
from legged_lab.envs.dreame.walk_z1_omni_run_cfg import DreameZ1OmniRunRewardCfg
from legged_lab.terrains import GRAVEL_TERRAINS_CFG


@configclass
class Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg(DreameZ1OmniRunRewardCfg):
    stand_still_lin_vel_l2 = RewTerm(
        func=stand_still_lin_vel_l2,
        weight=-4.0,
        params={"cmd_threshold": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )
    stand_still_ang_vel_l2 = RewTerm(
        func=stand_still_ang_vel_l2,
        weight=-2.0,
        params={"cmd_threshold": 0.05, "asset_cfg": SceneEntityCfg("robot")},
    )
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
class Seed005Z1OmniGravelPenaltyOnVelErrEnvCfg(Seed003Z1OmniIdle20Prior23EnvCfg):
    scene = copy.deepcopy(Seed003Z1OmniIdle20Prior23EnvCfg().scene)
    scene.num_envs = 4096
    scene.terrain_type = "generator"
    scene.terrain_generator = copy.deepcopy(GRAVEL_TERRAINS_CFG)
    scene.max_init_terrain_level = 0
    scene.height_scanner.enable_height_scan = True
    scene.height_scanner.resolution = 0.1
    scene.height_scanner.size = (1.6, 1.0)

    reward = Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg()
    cmd_tracking_fail_time_s: float = 4.0
    cmd_tracking_lin_err_threshold: float = 0.50
    cmd_tracking_yaw_err_threshold: float = 0.35
    reward_weight_curriculum_targets = copy.deepcopy(
        Seed003Z1OmniIdle20Prior23EnvCfg().reward_weight_curriculum_targets
    )
    reward_weight_curriculum_targets.update(
        {
            "lin_vel_x_cmd_error_l2": -1.5,
            "lin_vel_y_cmd_error_l2": -3.0,
            "ang_vel_z_cmd_error_l2": -2.5,
        }
    )


@configclass
class Seed005Z1OmniGravelPenaltyOnVelErrAgentCfg(Seed003Z1OmniIdle20Prior23AgentCfg):
    seed = 5
    experiment_name = "walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err"
    neptune_project = "walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err"
    wandb_project = "walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err"
    num_steps_per_env = 16
    algorithm = copy.deepcopy(Seed003Z1OmniIdle20Prior23AgentCfg().algorithm)
    algorithm.num_learning_epochs = 3
    algorithm.num_mini_batches = 4
    amp_reward_coef = 0.8
    amp_reward_coef_initial = 0.2
    amp_reward_coef_target = 0.8
    amp_reward_coef_curriculum_iters = 6000
    amp_task_reward_lerp = 0.6
