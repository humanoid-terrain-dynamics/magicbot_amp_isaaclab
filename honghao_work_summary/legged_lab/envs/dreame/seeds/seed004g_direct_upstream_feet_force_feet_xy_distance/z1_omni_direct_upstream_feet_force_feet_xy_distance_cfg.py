# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 omni-run seed004g: direct-upstream terrain variant with feet XY alignment."""

from __future__ import annotations

import math
import os

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

import legged_lab.mdp as mdp
from legged_lab.assets.dreame_lite import DREAMELITE_CFG
from legged_lab.envs.base.base_config import BaseSceneCfg, CommandRangesCfg, CommandsCfg, HeightScannerCfg
from legged_lab.envs.dreame.walk_cfg import GaitCfg
from legged_lab.envs.dreame.walk_z1_omni_run_cfg import (
    DreameZ1OmniRunAgentCfg,
    DreameZ1OmniRunFlatEnvCfg,
    DreameZ1OmniRunRewardCfg,
)
from legged_lab.terrains import GRAVEL_TERRAINS_CFG

_DREAME_PKG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_Z1_OMNI_RUN_SEED3_AMP_DIR = os.path.join(
    _DREAME_PKG_DIR, "datasets", "motion_amp_expert", "z1_omni_run_seed3_idleboost"
)
_Z1_OMNI_RUN_SEED3_VIZ_DIR = os.path.join(
    _DREAME_PKG_DIR, "datasets", "motion_visualization", "z1_omni_run_seed3_idleboost"
)

_OMNI_RUN_SEED4D_CLIPS = [
    "idle_stand_090.txt",
    "idle_stand_090_boost_a.txt",
    "idle_stand_090_boost_b.txt",
    "run_ahead_high_fast_004.txt",
    "sprint1_subject2_slice_0200_0260.txt",
    "sprint1_subject4_slice_0330_0420.txt",
    "walk_around_left_high_001.txt",
    "walk_around_left_high_001_mirror.txt",
    "walk_around_right_high_002.txt",
    "walk_back_002.txt",
    "walk_back_002_mirror.txt",
]


@configclass
class Seed004gGaitCfg(GaitCfg):
    gait_cycle: float = 0.8
    gait_air_ratio_l: float = 0.5
    gait_air_ratio_r: float = 0.5


@configclass
class Seed004gZ1OmniDirectUpstreamFeetForceFeetXYDistanceRewardCfg(DreameZ1OmniRunRewardCfg):
    lin_vel_x_cmd_error_l2 = RewTerm(
        func=mdp.lin_vel_x_command_error_l2,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 3.0},
    )
    lin_vel_y_cmd_error_l2 = RewTerm(
        func=mdp.lin_vel_y_command_error_l2,
        weight=-2.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 2.0},
    )
    gait_feet_contact_number = RewTerm(
        func=mdp.gait_feet_contact_number,
        weight=2.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "contact_threshold": 5.0,
            "match_reward": 1.0,
            "mismatch_penalty": 0.4,
            "cmd_threshold": 0.05,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"), "threshold": 0.35},
    )
    feet_height_from_ground = RewTerm(
        func=mdp.feet_clearance_swing_reward,
        weight=0.35,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "target_height": 0.20,
            "sigma": 0.05,
            "cmd_threshold": 0.1,
        },
    )
    feet_y_distance = RewTerm(
        func=mdp.feet_y_distance_two_sided,
        weight=-5.0,
        params={"target_y_sep": 0.20, "y_sep_min": 0.20, "y_sep_max": 0.30, "cmd_threshold": 0.1},
    )
    feet_x_distance = RewTerm(
        func=mdp.feet_x_distance,
        weight=-5.0,
        params={"cmd_threshold": 0.1},
    )


@configclass
class Seed004gZ1OmniDirectUpstreamFeetForceFeetXYDistanceEnvCfg(DreameZ1OmniRunFlatEnvCfg):
    gait: GaitCfg = Seed004gGaitCfg()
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
            lin_vel_x=(-1.0, 2.5),
            lin_vel_y=(-0.8, 0.8),
            ang_vel_z=(-1.5, 1.5),
            heading=(-math.pi, math.pi),
        ),
    )
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=20.0,
        num_envs=4096,
        env_spacing=2.5,
        robot=DREAMELITE_CFG,
        terrain_type="generator",
        terrain_generator=GRAVEL_TERRAINS_CFG,
        max_init_terrain_level=5,
        height_scanner=HeightScannerCfg(
            enable_height_scan=True,
            prim_body_name="pelvis",
            resolution=0.1,
            size=(1.6, 1.0),
            debug_vis=False,
            drift_range=(0.3, 0.3),
        ),
    )
    reward = Seed004gZ1OmniDirectUpstreamFeetForceFeetXYDistanceRewardCfg()
    reward_weight_curriculum_targets: dict[str, float] = {
        "lin_vel_z_l2": -0.3,
        "ang_vel_xy_l2": -0.6,
        "feet_force": -0.01,
        "action_rate_l2": -0.005,
        "body_orientation_l2": -2.5,
        "feet_slide": -0.5,
        "lin_vel_x_cmd_error_l2": -1.5,
        "lin_vel_y_cmd_error_l2": -2.5,
        "ang_vel_z_cmd_error_l2": -1.5,
        "gait_feet_contact_number": 2.5,
        "feet_air_time": 1.0,
        "feet_height_from_ground": 0.35,
        "feet_y_distance": -5.0,
        "feet_x_distance": -5.0,
    }
    amp_motion_files_display = [os.path.join(_Z1_OMNI_RUN_SEED3_VIZ_DIR, name) for name in _OMNI_RUN_SEED4D_CLIPS]


@configclass
class Seed004gZ1OmniDirectUpstreamFeetForceFeetXYDistanceAgentCfg(DreameZ1OmniRunAgentCfg):
    seed = 4
    num_steps_per_env = 12
    max_iterations = 15000
    experiment_name = "walk_z1_omni_run_seed004g_direct_upstream_feet_force_feet_xy_distance"
    neptune_project = "walk_z1_omni_run_seed004g_direct_upstream_feet_force_feet_xy_distance"
    wandb_project = "walk_z1_omni_run_seed004g_direct_upstream_feet_force_feet_xy_distance"
    amp_motion_files = [os.path.join(_Z1_OMNI_RUN_SEED3_AMP_DIR, name) for name in _OMNI_RUN_SEED4D_CLIPS]
    amp_motion_mirror = True
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="AMPPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=3,
        num_mini_batches=3,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            data_augmentation_func="legged_lab.envs.dreame.symmetry:get_symmetric_states",
            mirror_loss_coeff=1.0,
        ),
        rnd_cfg=None,
    )
