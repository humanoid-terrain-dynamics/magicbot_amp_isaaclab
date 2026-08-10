# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Seed007_a ablation with only the upstream foot-clearance target-height delta."""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from ..seed007_a_static_long_stride_cmdweighted.z1_omni_static_long_stride_cmdweighted_cfg import (
    Seed007AZ1OmniStaticLongStrideCmdweightedAgentCfg,
    Seed007AZ1OmniStaticLongStrideCmdweightedEnvCfg,
    Seed007AZ1OmniStaticLongStrideCmdweightedRewardCfg,
)


@configclass
class Seed007AStaticLongStrideCmdweightedClearance025RewardCfg(Seed007AZ1OmniStaticLongStrideCmdweightedRewardCfg):
    """Referenced seed007_a reward config with only target_height changed."""

    feet_height_from_ground = RewTerm(
        func=mdp.feet_clearance_swing_reward,
        weight=0.35,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "target_height": 0.25,
            "sigma": 0.05,
            "cmd_threshold": 0.1,
        },
    )


@configclass
class Seed007AStaticLongStrideCmdweightedClearance025EnvCfg(Seed007AZ1OmniStaticLongStrideCmdweightedEnvCfg):
    """Referenced seed007_a environment with the clearance025 reward config."""

    reward = Seed007AStaticLongStrideCmdweightedClearance025RewardCfg()


@configclass
class Seed007AStaticLongStrideCmdweightedClearance025AgentCfg(Seed007AZ1OmniStaticLongStrideCmdweightedAgentCfg):
    """Referenced seed007_a agent config with a distinct run identity."""

    experiment_name = "walk_z1_omni_run_seed007_a_cmdweighted_clearance025"
    neptune_project = "walk_z1_omni_run_seed007_a_cmdweighted_clearance025"
    wandb_project = "walk_z1_omni_run_seed007_a_cmdweighted_clearance025"
