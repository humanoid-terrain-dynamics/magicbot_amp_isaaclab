# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Walk task configuration for MagicBot Z2 (31 DoF). Standalone copy of walk_cfg (no inheritance)."""

import math
import os
import glob

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (  # noqa:F401
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRndCfg,
    RslRlSymmetryCfg,
)

import legged_lab.mdp as mdp
from legged_lab.assets.dreame_lite.z2 import Z2_CFG, Z2_URDF_JOINT_NAMES
from legged_lab.envs.base.base_config import (
    ActionDelayCfg,
    BaseSceneCfg,
    CommandRangesCfg,
    CommandsCfg,
    DomainRandCfg,
    EventCfg,
    HeightScannerCfg,
    ImuOffsetRandCfg,
    JointObsDelayCfg,
    NoiseCfg,
    NoiseScalesCfg,
    NormalizationCfg,
    ObsScalesCfg,
    PhysxCfg,
    RobotCfg,
    SimCfg,
)
from legged_lab.terrains import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG  # noqa:F401

_DREAME_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_Z2_AMP_MOTION_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_amp_expert", "z2")
_Z2_AMP_WALK_FILE = os.path.join(_Z2_AMP_MOTION_DIR, "walk_z2.txt")
_Z2_AMP_RUN_FILE = os.path.join(_Z2_AMP_MOTION_DIR, "run_z2.txt")
_Z2_VIZ_MOTION_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization")
_Z2_VIZ_MOTION_FILES = [
    # os.path.join(_Z2_VIZ_MOTION_DIR, "run_z2.txt"),
    os.path.join(_Z2_VIZ_MOTION_DIR, "walk_z2.txt"),
]

Z2_LEFT_ARM_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

Z2_RIGHT_ARM_JOINT_NAMES = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


@configclass
class Z2GaitCfg:
    gait_air_ratio_l: float = 0.5
    gait_air_ratio_r: float = 0.5
    gait_phase_offset_l: float = 0.38
    gait_phase_offset_r: float = 0.88
    gait_cycle: float = 0.8
    low_speed_threshold: float = 0.1


@configclass
class Z2LiteRewardCfg:
    # ---------------------速度跟踪-------------------------
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=2.0, params={"std": 0.5})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=1.5, params={"std": 0.5})

    # ---------------------机身姿态---------------------------
    lin_vel_z_l2 = RewTerm(
        func=mdp.lin_vel_z_l2,
        weight=-0.03,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="waist_pitch_link"), "max_abs_vel": 2.5},
    )
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.03, params={"asset_cfg": SceneEntityCfg("robot", body_names="waist_pitch_link")})
    flat_orientation_l2 = RewTerm(
        func=mdp.flat_orientation_l2, weight=-0.03, params={"asset_cfg": SceneEntityCfg("robot", body_names="waist_pitch_link")}
    )
    joint_default_when_still = RewTerm(func=mdp.joint_default_when_still, weight=-0.01)
    head_joint_zero = RewTerm(
        func=mdp.head_joint_default_l2,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["head_pitch_joint", "head_yaw_joint"],
            ),
        },
    )

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_sensor",
                body_names=[".*_knee_link", ".*_shoulder_roll_link", ".*_elbow_link", "pelvis", ".*_wrist_yaw_link"],
            ),
            "threshold": 1.0,
        },
    )

    # ---------------------脚姿态---------------------------
    feet_y_distance = RewTerm(func=mdp.feet_y_distance, weight=-0.5)
    stride_length_symmetry = RewTerm(func=mdp.stride_length_symmetry, weight=-0.8, params={"cmd_threshold": 0.1})
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    feet_force = RewTerm(
        func=mdp.body_force,
        weight=-0.003,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "threshold": 450,
            "max_reward": 600,
        },
    )
    feet_height_from_ground = RewTerm(
        func=mdp.feet_clearance_swing_reward,
        weight=0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "target_height": 0.10,
            "cmd_threshold": 0.1,
        },
    )

    # ---------------------正则化--------------------------
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    energy = RewTerm(func=mdp.energy, weight=-1e-4)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)

    gait_feet_frc_perio = RewTerm(func=mdp.gait_feet_frc_perio, weight=0.5, params={"delta_t": 0.02, "cmd_threshold": 0.1})
    gait_feet_spd_perio = RewTerm(func=mdp.gait_feet_spd_perio, weight=0.5, params={"delta_t": 0.02, "cmd_threshold": 0.1})
    gait_feet_frc_support_perio = RewTerm(
        func=mdp.gait_feet_frc_support_perio, weight=0.3, params={"delta_t": 0.02, "cmd_threshold": 0.1}
    )

    torque_limit_excess = RewTerm(
        func=mdp.joint_torque_limit_excess_l2,
        weight=-0.02,
        params={
            "torque_limit": 120.0,
            "torque_limits": {
                ".*_hip_pitch_joint": 100.0,
                ".*_hip_roll_joint": 100.0,
                ".*_hip_yaw_joint": 100.0,
                ".*_knee_joint": 120.0,
                ".*_ankle_pitch_joint": 80.0,
                ".*_ankle_roll_joint": 40.0,
                "waist_yaw_joint": 100.0,
                "waist_roll_joint": 50.0,
                "waist_pitch_joint": 50.0,
                "head_pitch_joint": 17.5,
                "head_yaw_joint": 17.5,
                ".*_shoulder_pitch_joint": 50.0,
                ".*_shoulder_roll_joint": 50.0,
                ".*_shoulder_yaw_joint": 50.0,
                ".*_elbow_joint": 50.0,
                ".*_wrist_roll_joint": 17.5,
                ".*_wrist_pitch_joint": 17.5,
                ".*_wrist_yaw_joint": 17.5,
            },
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        },
    )


@configclass
class DreameZ2WalkFlatEnvCfg:
    amp_motion_files_display: list[str] = _Z2_VIZ_MOTION_FILES or [
        os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization", "walk1_subject1.txt")
    ]
    device: str = "cuda:0"
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=20.0,
        num_envs=4096,
        env_spacing=2.5,
        robot=Z2_CFG,
        terrain_type="plane",
        height_scanner=HeightScannerCfg(
            enable_height_scan=True,
            prim_body_name="pelvis",
            resolution=0.1,
            size=(0.2, 0.2),
            debug_vis=False,
            drift_range=(0.0, 0.0),
        ),
    )
    robot: RobotCfg = RobotCfg(
        actor_obs_history_length=10,
        critic_obs_history_length=10,
        action_scale=0.25,
        terminate_contacts_body_names=[
            ".*_knee_link",
            ".*_shoulder_roll_link",
            ".*_elbow_link",
            "pelvis",
            "waist_pitch_link",
        ],
        feet_body_names=[".*_ankle_roll_link"],
        urdf_joint_names=Z2_URDF_JOINT_NAMES,
        waist_joint_names=["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
        left_arm_joint_names=Z2_LEFT_ARM_JOINT_NAMES,
        right_arm_joint_names=Z2_RIGHT_ARM_JOINT_NAMES,
    )
    reward = Z2LiteRewardCfg()
    gait = Z2GaitCfg()
    enable_reward_weight_curriculum: bool = True
    enable_cmd_tracking_termination: bool = True
    cmd_tracking_fail_time_s: float = 4.0
    cmd_tracking_min_lin_cmd: float = 0.2
    cmd_tracking_min_yaw_cmd: float = 0.2
    cmd_tracking_lin_err_threshold: float = 0.3
    cmd_tracking_yaw_err_threshold: float = 0.2
    reward_weight_curriculum_steps: int = 200000
    reward_weight_curriculum_targets: dict[str, float] = {
        "lin_vel_z_l2": -0.3,
        "ang_vel_xy_l2": -0.3,
        "flat_orientation_l2": -0.3,
        "feet_force": -0.003,
        "action_rate_l2": -0.01,
    }
    normalization: NormalizationCfg = NormalizationCfg(
        obs_scales=ObsScalesCfg(
            lin_vel=1.0,
            ang_vel=1.0,
            projected_gravity=1.0,
            commands=1.0,
            joint_pos=1.0,
            joint_vel=1.0,
            actions=1.0,
            height_scan=1.0,
        ),
        clip_observations=100.0,
        clip_actions=100.0,
        height_scan_offset=0.5,
    )
    commands: CommandsCfg = CommandsCfg(
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.15,
        rel_turn_in_place_envs=0.12,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        enable_lin_vel_x_curriculum=False,
        lin_vel_x_final_max=2.0,
        lin_vel_x_curriculum_reward_term="track_lin_vel_xy_exp",
        lin_vel_x_curriculum_threshold_ratio=0.8,
        lin_vel_x_curriculum_increment=0.5,
        ranges=CommandRangesCfg(
            lin_vel_x=(-1.0, 2.5),
            lin_vel_y=(-0.7, 0.7),
            ang_vel_z=(-1.0, 1.0),
            heading=(-math.pi, math.pi),
        ),
    )
    noise: NoiseCfg = NoiseCfg(
        add_noise=True,
        noise_scales=NoiseScalesCfg(
            lin_vel=0.2,
            ang_vel=0.2,
            projected_gravity=0.05,
            joint_pos=0.02,
            joint_vel=1.0,
            height_scan=0.1,
        ),
    )
    domain_rand: DomainRandCfg = DomainRandCfg(
        events=EventCfg(
            physics_material=EventTerm(
                func=mdp.randomize_rigid_body_material,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                    "static_friction_range": (0.3, 1.5),
                    "dynamic_friction_range": (0.3, 1.3),
                    "restitution_range": (0.0, 0.5),
                    "num_buckets": 64,
                },
            ),
            add_base_mass=EventTerm(
                func=mdp.randomize_rigid_body_mass,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="waist_pitch_link"),
                    "mass_distribution_params": (-5.0, 5.0),
                    "operation": "add",
                },
            ),
            randomize_pd_gains=EventTerm(
                func=mdp.randomize_actuator_gains,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                    "stiffness_distribution_params": (0.7, 1.5),
                    "damping_distribution_params": (0.7, 1.5),
                    "operation": "scale",
                    "distribution": "uniform",
                },
            ),
            inertias=EventTerm(
                func=mdp.randomize_rigid_body_inertia,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
                    "inertias_range": (0.8, 1.2),
                },
            ),
            reset_base=EventTerm(
                func=mdp.reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
                    "velocity_range": {
                        "x": (-0.5, 0.5),
                        "y": (-0.5, 0.5),
                        "z": (-0.5, 0.5),
                        "roll": (-0.5, 0.5),
                        "pitch": (-0.5, 0.5),
                        "yaw": (-0.5, 0.5),
                    },
                },
            ),
            reset_robot_joints=EventTerm(
                func=mdp.reset_joints_by_offset,
                mode="reset",
                params={
                    "position_range": (0.05, 0.05),
                    "velocity_range": (0.5, 0.5),
                },
            ),
            joint_default=EventTerm(
                func=mdp.randomize_joint_default_pos,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                    "position_offset_range": (-0.01, 0.01),
                },
            ),
            push_robot=EventTerm(
                func=mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(10.0, 15.0),
                params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
            ),
        ),
        imu_offset=ImuOffsetRandCfg(
            enable=False,
            ang_vel_bias_range=(-0.08, 0.08),
            gravity_bias_range=(-0.05, 0.05),
        ),
        joint_obs_delay=JointObsDelayCfg(enable=False, delay_ms_range=(4.0, 10.0)),
    )
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))


@configclass
class DreameZ2WalkAgentCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 50000
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic",
        init_noise_std=1.0,
        noise_std_type="scalar",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="AMPPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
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
    clip_actions = None
    save_interval = 100
    runner_class_name = "AmpOnPolicyRunner"
    experiment_name = "z2_walk"
    run_name = ""
    logger = "tensorboard"
    neptune_project = "z2_walk"
    wandb_project = "z2_walk"
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    amp_reward_coef = 0.3
    enable_amp_reward_coef_curriculum = False
    amp_reward_coef_initial = 0.6
    amp_reward_coef_target = 0.6
    amp_reward_coef_curriculum_iters = 8000
    # For walk task, only use the walking expert to avoid mixing run style.
    MOTION_DIR = "legged_lab/envs/dreame/datasets/motion_amp_expert/z2/"
    amp_motion_files = sorted(glob.glob(f"{MOTION_DIR}/*.txt"))
    # amp_motion_files = [_Z2_AMP_WALK_FILE]
    amp_num_preload_transitions = 200000
    amp_task_reward_lerp = 0.8
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * len(Z2_URDF_JOINT_NAMES)
