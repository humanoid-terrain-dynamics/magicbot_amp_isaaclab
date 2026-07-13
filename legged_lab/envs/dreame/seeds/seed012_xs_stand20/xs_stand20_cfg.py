# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved. SPDX-License-Identifier: BSD-3-Clause

"""Seed012 XS standing-ratio ablation: 20% standing envs + 20% standing AMP prior.

Inherits base ``xs_run`` (the standard running task), NOT the failed stand-first
seed010. This is the canonical humanoid-running recipe -- a forward-velocity
curriculum (metric-gated, capped at 8 m/s) with a SMALL standing fraction for
robustness -- matching TienKung-Lab's ``run_cfg`` (``rel_standing_envs=0.2``),
the upstream rsl_rl AMP basis this repo credits.

Delta vs base ``xs_run``:
  * ``commands.rel_standing_envs`` 0.05 -> **0.2** (the ablation variable).
  * ``commands.lin_vel_x_final_max`` 12 -> **8** (user-set cap; self-paces via metric gate).
  * reward: base ``XSRewardCfg`` + ``com_over_feet``(+1.0) (balance gradient).
  * AMP/PPO blend = TienKung-Lab canonical: ``amp_task_reward_lerp=0.7`` (70% task /
    30% AMP), ``amp_reward_coef=0.3`` flat (no curriculum).
  * motion prior: 5 run clips + a weighted ``idle_stand`` variant whose ``MotionWeight``
    makes the standing sampling fraction = 0.2 (mirrors ``rel_standing_envs``).

Sibling seed013 is identical except standing fraction = 0.1. Clean ablation of the
standing-ratio variable. PPO keeps the repo fast-update timing (s16 / e3 / mb4).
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

STAND_FRACTION = 0.2
_IDLE_TAG = "s0p2"  # idle_stand_xs_15dof_s0p2.txt (MotionWeight -> 0.2 standing fraction)
_XS_FOOT_BODIES = SceneEntityCfg(
    "robot", body_names=["left_ankle_pitch_link", "right_ankle_pitch_link"]
)


@configclass
class Seed012Stand20RewardCfg(XSRewardCfg):
    # Horizontal-balance gradient: reward CoM (pelvis xy) over the foot support center.
    com_over_feet = RewTerm(
        func=mdp.com_over_feet_exp,
        weight=1.0,
        params={"std": 0.12, "foot_offset_x": 0.06, "asset_cfg": _XS_FOOT_BODIES},
    )


@configclass
class Seed012Stand20EnvCfg(DreameXSOmniRunFlatEnvCfg):
    reward = Seed012Stand20RewardCfg()

    # ablation variable: 20% standing envs (base 0.05; TienKung run_cfg uses 0.2)
    commands = copy.deepcopy(DreameXSOmniRunFlatEnvCfg().commands)
    commands.rel_standing_envs = STAND_FRACTION
    commands.lin_vel_x_final_max = 8.0  # cap lowered from base 12 (user decision); self-paces

    # display prior mirrors the expert prior (5 run display clips + weighted idle display)
    amp_motion_files_display = [
        os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization", "xs_run", n) for n in _XS_RUN_CLIPS
    ] + [
        os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization", "xs_idle_stand",
                     f"idle_stand_xs_15dof_{_IDLE_TAG}.txt")
    ]


@configclass
class Seed012Stand20AgentCfg(DreameXSOmniRunAgentCfg):
    seed = 12
    experiment_name = "xs_run_seed012_stand20"
    neptune_project = "xs_run_seed012_stand20"
    wandb_project = "xs_run_seed012_stand20"
    run_name = ""

    # AMP prior: 5 run clips + weighted idle (standing sampling fraction = 0.2)
    amp_motion_files = [os.path.join(_XS_AMP_MOTION_DIR, n) for n in _XS_RUN_CLIPS] + [
        os.path.join(_DREAME_PKG_DIR, "datasets", "motion_amp_expert", "xs_idle_stand",
                     f"idle_stand_xs_15dof_{_IDLE_TAG}.txt")
    ]
    amp_num_preload_transitions = 200000

    # TienKung-Lab canonical AMP/PPO blend (override base 0.5 / 0.1->0.6 curriculum)
    amp_task_reward_lerp = 0.7   # 70% PPO-task / 30% AMP
    amp_reward_coef = 0.3
    enable_amp_reward_coef_curriculum = False
