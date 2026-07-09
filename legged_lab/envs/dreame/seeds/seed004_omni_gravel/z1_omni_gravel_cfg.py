# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 omni-run seed004 variant for gravel terrain-generator training."""

from __future__ import annotations

import copy

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from legged_lab.envs.dreame.seeds.seed003_omni_idle20_prior23.z1_omni_idle20_prior23_cfg import (
    Seed003Z1OmniIdle20Prior23AgentCfg,
    Seed003Z1OmniIdle20Prior23EnvCfg,
)
from legged_lab.envs.dreame.walk_z1_omni_run_cfg import (
    DreameZ1OmniRunAgentCfg,
    DreameZ1OmniRunFlatEnvCfg,
    DreameZ1OmniRunRewardCfg,
)
from legged_lab.terrains import GRAVEL_TERRAINS_CFG


def stand_still_lin_vel_l2(
    env,
    cmd_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize horizontal drift only for near-zero velocity commands."""
    asset: Articulation = env.scene[asset_cfg.name]
    command_mag = torch.sum(torch.abs(env.command_generator.command[:, :3]), dim=1)
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    return torch.sum(torch.square(vel_yaw[:, :2]), dim=1) * (command_mag < cmd_threshold).float()


def stand_still_ang_vel_l2(
    env,
    cmd_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize yaw drift only for near-zero velocity commands."""
    asset: Articulation = env.scene[asset_cfg.name]
    command_mag = torch.sum(torch.abs(env.command_generator.command[:, :3]), dim=1)
    return torch.square(asset.data.root_ang_vel_b[:, 2]) * (command_mag < cmd_threshold).float()


@configclass
class Seed004Z1OmniGravelRewardCfg(DreameZ1OmniRunRewardCfg):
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


@configclass
class Seed004Z1OmniGravelEnvCfg(Seed003Z1OmniIdle20Prior23EnvCfg):
    scene = copy.deepcopy(DreameZ1OmniRunFlatEnvCfg().scene)
    scene.num_envs = 4096
    scene.terrain_type = "generator"
    scene.terrain_generator = copy.deepcopy(GRAVEL_TERRAINS_CFG)
    scene.max_init_terrain_level = 0
    scene.height_scanner.enable_height_scan = True
    scene.height_scanner.resolution = 0.1
    scene.height_scanner.size = (1.6, 1.0)

    reward = Seed004Z1OmniGravelRewardCfg()
    cmd_tracking_fail_time_s: float = 4.0
    cmd_tracking_lin_err_threshold: float = 0.50
    cmd_tracking_yaw_err_threshold: float = 0.35


@configclass
class Seed004Z1OmniGravelAgentCfg(Seed003Z1OmniIdle20Prior23AgentCfg):
    seed = 4
    experiment_name = "walk_z1_omni_run_seed004_omni_gravel"
    neptune_project = "walk_z1_omni_run_seed004_omni_gravel"
    wandb_project = "walk_z1_omni_run_seed004_omni_gravel"
    num_steps_per_env = 16
    algorithm = copy.deepcopy(DreameZ1OmniRunAgentCfg().algorithm)
    algorithm.num_learning_epochs = 3
    algorithm.num_mini_batches = 4
    amp_reward_coef = 0.8
    amp_reward_coef_initial = 0.2
    amp_reward_coef_target = 0.8
    amp_reward_coef_curriculum_iters = 6000
    amp_task_reward_lerp = 0.6
