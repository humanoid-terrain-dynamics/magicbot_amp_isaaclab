# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Seed006 Z2 high-speed variant: higher vx target, stronger yaw/lateral command-error
penalties, and 20% standing commands.

Inherits from the base Z2 walk config (``z2_walk_cfg``). Targets the weaknesses observed
in the ``z2_walk`` best ckpt (model_30900, reward 88.0): at vx >= 2.0 m/s the policy arcs
(lateral drift up to ~0.5 m/s, yaw drift) and velocity tracking drops to ~80%.

Changes vs base ``DreameZ2WalkFlatEnvCfg``:
  * forward speed ceiling (-1.0, 2.5) -> (-1.0, 3.5),
  * lateral command band narrowed (-0.7, 0.7) -> (-0.5, 0.5),
  * adds lin_vel_x / lin_vel_y / ang_vel_z command-error L2 penalties (the seed005
    pattern) + their reward-weight curriculum targets,
  * standing commands 15% -> 20% (matches seed003 ``idle20``),
  * AMP motion library expanded from 2 clips to 17: 5 walk, 5 run, 2 sprint, 4 turn, 1 idle.
    Walk/run/turn clips retargeted from LAFAN1 BVH via GMR IK (bvh_lafan1_to_z2.json).
    Sprint clips use the SAME explicit LAFAN1 frame slices as Z1 seed003
    (sprint1_subject2 200-260, sprint1_subject4 330-420) retargeted to Z2.
    Idle clip hand-crafted from URDF home pose (120 frames, +-0.5 deg jitter).
"""

from __future__ import annotations

import copy
import math
import os

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.envs.base.base_config import CommandRangesCfg, CommandsCfg
from legged_lab.envs.dreame.z2_walk_cfg import (
    DreameZ2WalkAgentCfg,
    DreameZ2WalkFlatEnvCfg,
    Z2LiteRewardCfg,
)

_DREAME_PKG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_Z2_AMP_MOTION_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_amp_expert", "z2")

# AMP expert clips: 17 total (5 walk + 5 run + 2 sprint + 4 turn + 1 idle).
# walk/run/turn clips retargeted from LAFAN1 BVH via GMR IK (bvh_lafan1_to_z2.json).
# sprint clips use the SAME explicit LAFAN1 frame slices as Z1 seed003
#   (sprint1_subject2 200-260, sprint1_subject4 330-420) retargeted to Z2,
#   so the two robots' AMP priors stay aligned at the fast-gait end.
# idle clip hand-crafted from URDF home pose.
_Z2_SEED6_CLIPS = [
    # walk (curated + LAFAN1 retargeted, MotionWeight 0.7)
    "walk_z2.txt",
    "walk1_subject1_walk_z2.txt",
    "walk2_subject1_walk_z2.txt",
    "walk3_subject1_walk_z2.txt",
    "walk3_subject2_walk_z2.txt",
    # run (curated + LAFAN1 retargeted, MotionWeight 0.3)
    "run_z2.txt",
    "run1_subject2_run_z2.txt",
    "run1_subject5_run_z2.txt",
    "run2_subject1_run_z2.txt",
    "run2_subject4_run_z2.txt",
    # sprint (LAFAN1, seed003-aligned explicit slices, MotionWeight 0.3)
    "sprint1_subject2_slice_0200_0260_z2.txt",
    "sprint1_subject4_slice_0330_0420_z2.txt",
    # turn (LAFAN1 retargeted arc-walk segments, MotionWeight 0.5)
    "walk1_subject2_turn_z2.txt",
    "walk2_subject3_turn_z2.txt",
    "walk3_subject3_turn_z2.txt",
    "walk3_subject4_turn_z2.txt",
    # idle (hand-crafted from URDF home pose, MotionWeight 0.5)
    "idle_stand_z2.txt",
]


@configclass
class Seed006Z2HighspeedYawidleRewardCfg(Z2LiteRewardCfg):
    # ---------------------指令跟踪误差惩罚 (command-error L2)---------------------
    # 直接惩罚前向/侧向/偏航角速度的跟踪误差。针对高速下弧线走/侧向漂移：
    # base Z2 仅有 heading PD（指令侧软约束），仍出现 arc-walk，这里在奖励侧加强。
    lin_vel_x_cmd_error_l2 = RewTerm(
        func=mdp.lin_vel_x_command_error_l2,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 3.0},
    )
    lin_vel_y_cmd_error_l2 = RewTerm(
        func=mdp.lin_vel_y_command_error_l2,
        weight=-2.0,  # 侧向漂移权重更大，专治高速 arc-walk
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 2.0},
    )
    ang_vel_z_cmd_error_l2 = RewTerm(
        func=mdp.ang_vel_z_command_error_l2,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 2.0},
    )


@configclass
class Seed006Z2HighspeedYawidleEnvCfg(DreameZ2WalkFlatEnvCfg):
    commands: CommandsCfg = CommandsCfg(
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.20,            # 15% -> 20% (seed003 idle20)
        rel_turn_in_place_envs=0.12,
        rel_heading_envs=1.0,
        heading_command=True,              # 保留 base Z2 的 heading PD（偏航软约束）
        heading_control_stiffness=0.5,
        debug_vis=False,
        enable_lin_vel_x_curriculum=False, # 直暴露高速区间（同 seed003 哲学）；改 True 可渐进拉到 3.5
        lin_vel_x_final_max=3.5,
        lin_vel_x_curriculum_steps=5_000_000,
        lin_vel_x_curriculum_reward_term="track_lin_vel_xy_exp",
        lin_vel_x_curriculum_threshold_ratio=0.8,
        lin_vel_x_curriculum_increment=0.25,
        ranges=CommandRangesCfg(
            lin_vel_x=(-1.0, 3.5),         # 速度上限 2.5 -> 3.5
            lin_vel_y=(-0.5, 0.5),         # 侧向带 0.7 -> 0.5（约束侧向）
            ang_vel_z=(-1.0, 1.0),
            heading=(-math.pi, math.pi),
        ),
    )
    reward = Seed006Z2HighspeedYawidleRewardCfg()
    # 把新增的三项并入 reward-weight curriculum（与 seed005 同样的写法），
    # curriculum 会在 reward_weight_curriculum_steps 内把它们渐变到 target。
    reward_weight_curriculum_targets = copy.deepcopy(DreameZ2WalkFlatEnvCfg().reward_weight_curriculum_targets)
    reward_weight_curriculum_targets.update(
        {
            "lin_vel_x_cmd_error_l2": -1.5,
            "lin_vel_y_cmd_error_l2": -3.0,
            "ang_vel_z_cmd_error_l2": -2.5,
        }
    )


@configclass
class Seed006Z2HighspeedYawidleAgentCfg(DreameZ2WalkAgentCfg):
    seed = 6
    experiment_name = "z2_walk_seed006_highspeed_yawidle"
    neptune_project = "z2_walk_seed006_highspeed_yawidle"
    wandb_project = "z2_walk_seed006_highspeed_yawidle"
    # 用显式 clip 列表覆盖 base 的 glob，方便后续插入 idle_stand 片段。
    amp_motion_files = [os.path.join(_Z2_AMP_MOTION_DIR, name) for name in _Z2_SEED6_CLIPS]
