# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Z1 omni-run seed007_a: fixed long-stride gait + cmd-weighted/Method C xy tracking.

One cell of the 3×2 ablation (see ``AAAtmp/seed007_008_ablation/TODO_ablation_plan.md``).
Same direct-upstream structure and the same seed007 long-stride gait delta as
``seed007_static_long_stride_orig_track``, with ONE additional delta: the flat upstream
``track_lin_vel_xy_exp`` term is replaced by the new composite
``track_lin_vel_xy_yaw_frame_exp_cmd_weighted_rel_err_gated`` (``_a`` row):

    rel_err = ||cmd_xy - vel_xy|| / max(||cmd_xy||, eps)
    r       = exp(-rel_err^2 / std^2) * 1[||cmd_xy|| > gate] * min(||cmd_xy||/ref_cmd_norm, 1)

That is Method C (relative error + hard standing gate) on top of the cmd-weighted soft
scale, so standing still can no longer earn the track reward. Only this cell uses the new
function; the no-suffix cell (seed007) keeps the upstream term as the control.

All reward items other than the tracking term are the inlined seed004d baseline (same as
seed007); commands inherit the inlined seed003 base with lin_vel_y widened to (−1.0, 1.0).
"""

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

_OMNI_RUN_SEED007A_CLIPS = [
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
]


@configclass
class Seed007AStaticLongStrideCmdweightedGaitCfg(GaitCfg):
    """Same fixed long-stride gait as seed007 (0.7 s / 0.6 air)."""

    gait_cycle: float = 0.7
    gait_air_ratio_l: float = 0.6
    gait_air_ratio_r: float = 0.6


@configclass
class Seed007AZ1OmniStaticLongStrideCmdweightedRewardCfg(DreameZ1OmniRunRewardCfg):
    # The _a delta: replace the flat exp term with cmd-weighted + Method C.
    # (weight 4.0, ref_cmd_norm 1.0, sigma 0.5, gate 0.1 per the ablation plan §2.)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp_cmd_weighted_rel_err_gated,
        weight=4.0,
        params={"std": 0.5, "ref_cmd_norm": 1.0, "gate": 0.1},
    )
    # --- Inlined seed004d reward baseline (identical to seed007). ---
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
    # stance_phase_threshold aligned with air_ratio 0.6 (TODO-2).
    gait_feet_contact_number = RewTerm(
        func=mdp.gait_feet_contact_number,
        weight=2.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "contact_threshold": 5.0,
            "match_reward": 1.0,
            "mismatch_penalty": 0.4,
            "stance_phase_threshold": 0.6,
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
            "target_height": 0.14,
            "sigma": 0.05,
            "cmd_threshold": 0.1,
        },
    )


@configclass
class Seed007AZ1OmniStaticLongStrideCmdweightedEnvCfg(DreameZ1OmniRunFlatEnvCfg):
    gait: GaitCfg = Seed007AStaticLongStrideCmdweightedGaitCfg()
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
            lin_vel_x=(-1.0, 3.0),
            lin_vel_y=(-1.0, 1.0),  # overridden: seed003 was (-0.5, 0.5)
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
    reward = Seed007AZ1OmniStaticLongStrideCmdweightedRewardCfg()
    reward_weight_curriculum_targets: dict[str, float] = {
        "lin_vel_z_l2": -0.3,
        "ang_vel_xy_l2": -0.6,
        "feet_force": -0.003,
        "action_rate_l2": -0.005,
        "body_orientation_l2": -2.5,
        "feet_slide": -0.5,
        "lin_vel_x_cmd_error_l2": -1.5,
        "lin_vel_y_cmd_error_l2": -2.5,
        "ang_vel_z_cmd_error_l2": -1.5,
        "gait_feet_contact_number": 2.5,
        "feet_air_time": 1.0,
        "feet_height_from_ground": 0.35,
    }
    amp_motion_files_display = [os.path.join(_Z1_OMNI_RUN_SEED3_VIZ_DIR, name) for name in _OMNI_RUN_SEED007A_CLIPS]


@configclass
class Seed007AZ1OmniStaticLongStrideCmdweightedAgentCfg(DreameZ1OmniRunAgentCfg):
    seed = 7
    num_steps_per_env = 12
    max_iterations = 15000
    experiment_name = "walk_z1_omni_run_seed007_a_cmdweighted"
    neptune_project = "walk_z1_omni_run_seed007_a_cmdweighted"
    wandb_project = "walk_z1_omni_run_seed007_a_cmdweighted"
    amp_motion_files = [os.path.join(_Z1_OMNI_RUN_SEED3_AMP_DIR, name) for name in _OMNI_RUN_SEED007A_CLIPS]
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
