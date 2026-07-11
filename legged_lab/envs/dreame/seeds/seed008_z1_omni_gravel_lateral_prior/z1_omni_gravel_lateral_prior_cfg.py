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

from legged_lab.envs.dreame.seeds.seed005_omni_gravel_penalty_on_vel_err.z1_omni_gravel_penalty_on_vel_err_cfg import (
    Seed005Z1OmniGravelPenaltyOnVelErrAgentCfg,
    Seed005Z1OmniGravelPenaltyOnVelErrEnvCfg,
    Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg,
)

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
class Seed008Z1OmniGravelLateralPriorRewardCfg(Seed005Z1OmniGravelPenaltyOnVelErrRewardCfg):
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
class Seed008Z1OmniGravelLateralPriorEnvCfg(Seed005Z1OmniGravelPenaltyOnVelErrEnvCfg):
    amp_motion_files_display = [os.path.join(_SEED8_VIZ_DIR, name) for name in _SEED8_CLIPS]
    reward = Seed008Z1OmniGravelLateralPriorRewardCfg()
    commands = copy.deepcopy(Seed005Z1OmniGravelPenaltyOnVelErrEnvCfg().commands)
    commands.ranges.lin_vel_y = (-0.8, 0.8)
    reward_weight_curriculum_targets = copy.deepcopy(
        Seed005Z1OmniGravelPenaltyOnVelErrEnvCfg().reward_weight_curriculum_targets
    )
    reward_weight_curriculum_targets.update(
        {
            "lin_vel_y_cmd_error_l2": -3.5,
            "lateral_zero_yaw_rate_l2": -1.5,
        }
    )


@configclass
class Seed008Z1OmniGravelLateralPriorAgentCfg(Seed005Z1OmniGravelPenaltyOnVelErrAgentCfg):
    seed = 8
    experiment_name = "walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior"
    neptune_project = "walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior"
    wandb_project = "walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior"
    amp_motion_files = [os.path.join(_SEED8_AMP_DIR, name) for name in _SEED8_CLIPS]
