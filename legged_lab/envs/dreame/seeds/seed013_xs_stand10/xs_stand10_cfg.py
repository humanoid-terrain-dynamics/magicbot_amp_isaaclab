# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved. SPDX-License-Identifier: BSD-3-Clause

"""Seed013 XS standing-ratio ablation: 10% standing envs + 10% standing AMP prior.

Identical to seed012 except the standing fraction is 0.1 (more aggressive -- less
standing, more walking). Together seed012 (0.2) and seed013 (0.1) form a clean
ablation of the standing-ratio variable on top of the standard running recipe
(forward-velocity curriculum capped at 8 m/s + TienKung-Lab AMP/PPO blend).

See seed012_xs_stand20/xs_stand20_cfg.py for the full design notes.
"""

from __future__ import annotations

import copy
import os

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.envs.dreame.xs_run_cfg import (
    DreameXSOmniRunAgentCfg,
    DreameXSOmniRunFlatEnvCfg,
    XSRewardCfg,
    _DREAME_PKG_DIR,
    _XS_AMP_MOTION_DIR,
    _XS_RUN_CLIPS,
)

STAND_FRACTION = 0.1
_IDLE_TAG = "s0p1"  # idle_stand_xs_15dof_s0p1.txt (MotionWeight -> 0.1 standing fraction)
_XS_FOOT_BODIES = SceneEntityCfg(
    "robot", body_names=["left_ankle_pitch_link", "right_ankle_pitch_link"]
)


@configclass
class Seed013Stand10RewardCfg(XSRewardCfg):
    com_over_feet = RewTerm(
        func=mdp.com_over_feet_exp,
        weight=1.0,
        params={"std": 0.12, "foot_offset_x": 0.06, "asset_cfg": _XS_FOOT_BODIES},
    )


@configclass
class Seed013Stand10EnvCfg(DreameXSOmniRunFlatEnvCfg):
    reward = Seed013Stand10RewardCfg()

    commands = copy.deepcopy(DreameXSOmniRunFlatEnvCfg().commands)
    commands.rel_standing_envs = STAND_FRACTION
    commands.lin_vel_x_final_max = 8.0

    amp_motion_files_display = [
        os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization", "xs_run", n) for n in _XS_RUN_CLIPS
    ] + [
        os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization", "xs_idle_stand",
                     f"idle_stand_xs_15dof_{_IDLE_TAG}.txt")
    ]


@configclass
class Seed013Stand10AgentCfg(DreameXSOmniRunAgentCfg):
    seed = 13
    experiment_name = "xs_run_seed013_stand10"
    neptune_project = "xs_run_seed013_stand10"
    wandb_project = "xs_run_seed013_stand10"
    run_name = ""

    amp_motion_files = [os.path.join(_XS_AMP_MOTION_DIR, n) for n in _XS_RUN_CLIPS] + [
        os.path.join(_DREAME_PKG_DIR, "datasets", "motion_amp_expert", "xs_idle_stand",
                     f"idle_stand_xs_15dof_{_IDLE_TAG}.txt")
    ]
    amp_num_preload_transitions = 200000

    amp_task_reward_lerp = 0.7
    amp_reward_coef = 0.3
    enable_amp_reward_coef_curriculum = False
