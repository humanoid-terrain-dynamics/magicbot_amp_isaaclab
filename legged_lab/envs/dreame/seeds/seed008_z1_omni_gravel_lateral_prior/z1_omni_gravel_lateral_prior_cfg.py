# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Seed008 Z1 omni gravel variant with LAFAN1 lateral prior clips."""

from __future__ import annotations

import copy
import os

import torch
from isaaclab.assets import Articulation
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

_DREAME_PKG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SEED8_AMP_DIR = os.path.join(
    _DREAME_PKG_DIR, "datasets", "motion_amp_expert", "z1_omni_run_seed8_lateral"
)
_SEED8_VIZ_DIR = os.path.join(
    _DREAME_PKG_DIR, "datasets", "motion_visualization", "z1_omni_run_seed8_lateral"
)

_SEED8_CLIPS = [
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
    "walk2_subject1_5805_5865_lateral.txt",
    "obstacles2_subject2_5625_5685_lateral.txt",
]


def lateral_zero_yaw_rate_l2(
    env,
    min_lateral_cmd: float = 0.25,
    max_abs_yaw_cmd: float = 0.15,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize yaw drift during mostly-sideways, near-zero-yaw commands."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_generator.command
    mask = (torch.abs(cmd[:, 1]) > min_lateral_cmd) & (torch.abs(cmd[:, 2]) < max_abs_yaw_cmd)
    return torch.square(asset.data.root_ang_vel_b[:, 2]) * mask.float()


@configclass
class Seed008Z1OmniGravelLateralPriorRewardCfg(DreameZ1OmniRunRewardCfg):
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
    lateral_zero_yaw_rate_l2 = RewTerm(
        func=lateral_zero_yaw_rate_l2,
        weight=-1.5,
        params={
            "min_lateral_cmd": 0.25,
            "max_abs_yaw_cmd": 0.15,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


@configclass
class Seed008Z1OmniGravelLateralPriorEnvCfg(Seed003Z1OmniIdle20Prior23EnvCfg):
    scene = copy.deepcopy(Seed003Z1OmniIdle20Prior23EnvCfg().scene)
    scene.num_envs = 4096
    scene.terrain_type = "generator"
    scene.terrain_generator = copy.deepcopy(GRAVEL_TERRAINS_CFG)
    scene.max_init_terrain_level = 0
    scene.height_scanner.enable_height_scan = True
    scene.height_scanner.resolution = 0.1
    scene.height_scanner.size = (1.6, 1.0)

    amp_motion_files_display = [os.path.join(_SEED8_VIZ_DIR, name) for name in _SEED8_CLIPS]
    reward = Seed008Z1OmniGravelLateralPriorRewardCfg()
    commands = copy.deepcopy(Seed003Z1OmniIdle20Prior23EnvCfg().commands)
    commands.ranges.lin_vel_y = (-0.8, 0.8)
    cmd_tracking_fail_time_s: float = 4.0
    cmd_tracking_lin_err_threshold: float = 0.50
    cmd_tracking_yaw_err_threshold: float = 0.35
    reward_weight_curriculum_targets = copy.deepcopy(
        Seed003Z1OmniIdle20Prior23EnvCfg().reward_weight_curriculum_targets
    )
    reward_weight_curriculum_targets.update(
        {
            "lin_vel_x_cmd_error_l2": -1.5,
            "lin_vel_y_cmd_error_l2": -3.5,
            "ang_vel_z_cmd_error_l2": -2.5,
            "lateral_zero_yaw_rate_l2": -1.5,
        }
    )


@configclass
class Seed008Z1OmniGravelLateralPriorAgentCfg(Seed003Z1OmniIdle20Prior23AgentCfg):
    seed = 8
    experiment_name = "walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior"
    neptune_project = "walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior"
    wandb_project = "walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior"
    num_steps_per_env = 16
    algorithm = copy.deepcopy(Seed003Z1OmniIdle20Prior23AgentCfg().algorithm)
    algorithm.num_learning_epochs = 3
    algorithm.num_mini_batches = 4
    amp_reward_coef = 0.8
    amp_reward_coef_initial = 0.2
    amp_reward_coef_target = 0.8
    amp_reward_coef_curriculum_iters = 6000
    amp_task_reward_lerp = 0.6
    amp_motion_files = [os.path.join(_SEED8_AMP_DIR, name) for name in _SEED8_CLIPS]
