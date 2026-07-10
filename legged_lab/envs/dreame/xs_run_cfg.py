# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""XS high-speed running task config (15 DoF, AMP + PPO).

Standalone config for MagicBot XS targeting 12 m/s forward running.
Modeled after z2_walk_cfg.py (standalone) + walk_z1_omni_run_cfg.py (high-speed shaping).
"""

import math
import os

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
from legged_lab.assets.dreame_lite.xs import XS_CFG, XS_URDF_JOINT_NAMES
from legged_lab.envs.base.base_config import (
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

_DREAME_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_XS_AMP_MOTION_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_amp_expert", "xs_run")

# Explicit AMP expert clip list (must match the PKL converter output names).
_XS_RUN_CLIPS = [
    "GO_FOWARD_FULLRUN_240HZ_001_YU_trim_4000_6500.txt",
    "TEST01_FULL_001_YU_trim_2270_5770.txt",
    "TEST01_FULL_004_YU_trim_3500_6500.txt",
    "SIT_RUN_CICLE_240HZ_006_YU_trim_2930_7430.txt",
    "GO_BACK_240HZ_001_YU_trim_2000_5000.txt",
]

# XS gear ratios for the TN torque-speed constraint reward.
XS_GEAR_RATIOS = {
    ".*_hip_pitch_joint": 10.0,
    ".*_hip_roll_joint": 10.0,
    ".*_hip_yaw_joint": 10.0,
    ".*_knee_pitch_joint": 12.0,
    ".*_ankle_pitch_joint": 8.0,
    "waist_yaw_joint": 10.0,
    ".*_shoulder_pitch_joint": 6.0,
    ".*_elbow_pitch_joint": 6.0,
}

XS_LEFT_LEG_JOINT_NAMES = [
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
]

XS_RIGHT_LEG_JOINT_NAMES = [
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
]


@configclass
class XSGaitCfg:
    gait_air_ratio_l: float = 0.5
    gait_air_ratio_r: float = 0.5
    gait_phase_offset_l: float = 0.38
    gait_phase_offset_r: float = 0.88
    gait_cycle: float = 0.7  # shorter stride cycle for high-speed running
    low_speed_threshold: float = 0.1


@configclass
class XSRewardCfg:
    # --------------------- speed tracking (high weight for 12 m/s) ---------
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=4.0, params={"std": 0.35})
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=3.0, params={"std": 0.30})
    lin_vel_x_cmd_error_l2 = RewTerm(
        func=mdp.lin_vel_x_command_error_l2,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "max_abs_error": 5.0},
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

    # --------------------- posture (tighter at high speed) -----------------
    lin_vel_z_l2 = RewTerm(
        func=mdp.lin_vel_z_l2,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="waist_yaw_link"), "max_abs_vel": 2.5},
    )
    ang_vel_xy_l2 = RewTerm(
        func=mdp.ang_vel_xy_l2,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="waist_yaw_link")},
    )
    flat_orientation_l2 = RewTerm(
        func=mdp.flat_orientation_l2,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="waist_yaw_link")},
    )
    joint_default_when_still = RewTerm(func=mdp.joint_default_when_still, weight=-0.01)

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_sensor",
                body_names=[".*_knee_pitch_link", ".*_elbow_pitch_link", "pelvis", "waist_yaw_link"],
            ),
            "threshold": 1.0,
        },
    )

    # --------------------- feet / gait (XS: ankle_pitch_link = foot) -------
    feet_y_distance = RewTerm(func=mdp.feet_y_distance, weight=-0.5)
    stride_length_symmetry = RewTerm(func=mdp.stride_length_symmetry, weight=-0.8, params={"cmd_threshold": 0.1})
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.3,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_pitch_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_pitch_link"),
        },
    )
    feet_force = RewTerm(
        func=mdp.body_force,
        weight=-0.003,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_pitch_link"),
            "threshold": 600,
            "max_reward": 600,
        },
    )
    feet_height_from_ground = RewTerm(
        func=mdp.feet_clearance_swing_reward,
        weight=0.4,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_pitch_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_pitch_link"),
            "target_height": 0.10,
            "cmd_threshold": 0.1,
        },
    )

    # --------------------- regularization ----------------------------------
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    energy = RewTerm(func=mdp.energy, weight=-1e-4)
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.001)  # curriculum target: -0.02
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)

    # --------------------- gait periodicity --------------------------------
    gait_feet_frc_perio = RewTerm(func=mdp.gait_feet_frc_perio, weight=0.5, params={"delta_t": 0.02, "cmd_threshold": 0.1})
    gait_feet_spd_perio = RewTerm(func=mdp.gait_feet_spd_perio, weight=0.5, params={"delta_t": 0.02, "cmd_threshold": 0.1})

    # --------------------- TN torque-speed constraint ----------------------
    torque_speed_constraint = RewTerm(
        func=mdp.torque_speed_constraint,
        weight=-0.1,
        params={
            "gear_ratios": XS_GEAR_RATIOS,
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        },
    )

    # --------------------- torque excess (joint-side safety net) -----------
    torque_limit_excess = RewTerm(
        func=mdp.joint_torque_limit_excess_l2,
        weight=-0.02,
        params={
            "torque_limit": 120.0,
            "torque_limits": {
                ".*_hip_pitch_joint": 120.0,
                ".*_hip_roll_joint": 120.0,
                ".*_hip_yaw_joint": 120.0,
                ".*_knee_pitch_joint": 140.0,
                ".*_ankle_pitch_joint": 60.0,
                "waist_yaw_joint": 100.0,
                ".*_shoulder_pitch_joint": 40.0,
                ".*_elbow_pitch_joint": 40.0,
            },
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        },
    )


@configclass
class DreameXSOmniRunFlatEnvCfg:
    amp_motion_files_display: list[str] = [
        os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization", "xs_run", name)
        for name in _XS_RUN_CLIPS
    ]
    device: str = "cuda:0"
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=20.0,
        num_envs=4096,
        env_spacing=2.5,
        robot=XS_CFG,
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
            "pelvis",
            ".*_knee_pitch_link",
            ".*_elbow_pitch_link",
            "waist_yaw_link",
        ],
        feet_body_names=["left_ankle_pitch_link", "right_ankle_pitch_link"],
        urdf_joint_names=XS_URDF_JOINT_NAMES,
        waist_joint_names=["waist_yaw_joint"],
        left_arm_joint_names=["left_shoulder_pitch_joint", "left_elbow_pitch_joint"],
        right_arm_joint_names=["right_shoulder_pitch_joint", "right_elbow_pitch_joint"],
        # XS body/joint overrides (differ from Z1/Z2 defaults).
        hand_body_names=["left_elbow_pitch_link", "right_elbow_pitch_link"],
        elbow_body_names=["left_elbow_pitch_link", "right_elbow_pitch_link"],
        knee_body_names=["left_knee_pitch_link", "right_knee_pitch_link"],
        head_body_names=[],  # no head on XS
        left_leg_joint_names=XS_LEFT_LEG_JOINT_NAMES,
        right_leg_joint_names=XS_RIGHT_LEG_JOINT_NAMES,
        ankle_joint_names=["left_ankle_pitch_joint", "right_ankle_pitch_joint"],
        amp_end_effector_body_names=[
            "left_elbow_pitch_link",
            "right_elbow_pitch_link",
            "left_ankle_pitch_link",
            "right_ankle_pitch_link",
            "left_knee_pitch_link",
            "right_knee_pitch_link",
        ],
    )
    reward = XSRewardCfg()
    gait = XSGaitCfg()

    # --- termination ---
    enable_reward_weight_curriculum: bool = True
    enable_cmd_tracking_termination: bool = True
    cmd_tracking_fail_time_s: float = 2.5
    cmd_tracking_min_lin_cmd: float = 0.2
    cmd_tracking_min_yaw_cmd: float = 0.2
    cmd_tracking_lin_err_threshold: float = 0.5
    cmd_tracking_yaw_err_threshold: float = 0.4
    enable_base_height_termination: bool = True
    base_height_threshold: float = 0.3
    tilt_threshold_rad: float = 0.25 * math.pi  # 45 degrees (tighter than Z1's 54 degrees)

    # --- reward weight curriculum ---
    reward_weight_curriculum_steps: int = 250000
    reward_weight_curriculum_targets: dict[str, float] = {
        "action_rate_l2": -0.02,
        "ang_vel_xy_l2": -0.5,
        "lin_vel_z_l2": -0.3,
        "flat_orientation_l2": -2.0,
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
        resampling_time_range=(8.0, 12.0),
        rel_standing_envs=0.05,
        rel_turn_in_place_envs=0.05,
        rel_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.5,
        debug_vis=False,
        enable_lin_vel_x_curriculum=True,
        lin_vel_x_final_max=12.0,
        lin_vel_x_curriculum_steps=10_000_000,
        lin_vel_x_curriculum_reward_term="track_lin_vel_xy_exp",
        lin_vel_x_curriculum_threshold_ratio=0.8,
        lin_vel_x_curriculum_increment=0.5,
        ranges=CommandRangesCfg(
            lin_vel_x=(-1.0, 3.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-2.0, 2.0),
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
            joint_vel=1.5,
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
                    "static_friction_range": (0.4, 1.2),
                    "dynamic_friction_range": (0.3, 1.0),
                    "restitution_range": (0.0, 0.3),
                    "num_buckets": 64,
                },
            ),
            add_base_mass=EventTerm(
                func=mdp.randomize_rigid_body_mass,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="waist_yaw_link"),
                    "mass_distribution_params": (-3.0, 3.0),
                    "operation": "add",
                },
            ),
            randomize_pd_gains=EventTerm(
                func=mdp.randomize_actuator_gains,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                    "stiffness_distribution_params": (0.8, 1.3),
                    "damping_distribution_params": (0.8, 1.3),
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
                        "roll": (-0.1, 0.1),
                        "pitch": (-0.1, 0.1),
                        "yaw": (-0.2, 0.2),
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
                    "position_offset_range": (-0.02, 0.02),
                },
            ),
            push_robot=EventTerm(
                func=mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(8.0, 12.0),
                params={"velocity_range": {"x": (-1.5, 1.5), "y": (-1.5, 1.5)}},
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
class DreameXSOmniRunAgentCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 16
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
        num_learning_epochs=3,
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
    experiment_name = "xs_run"
    run_name = ""
    logger = "tensorboard"
    neptune_project = "xs_run"
    wandb_project = "xs_run"
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    # AMP parameters
    amp_reward_coef = 0.1
    enable_amp_reward_coef_curriculum = True
    amp_reward_coef_initial = 0.1
    amp_reward_coef_target = 0.6
    amp_reward_coef_curriculum_iters = 8000
    amp_motion_files = [os.path.join(_XS_AMP_MOTION_DIR, name) for name in _XS_RUN_CLIPS]
    amp_num_preload_transitions = 200000
    amp_task_reward_lerp = 0.5
    amp_discr_hidden_dims = [1024, 512, 256]
    min_normalized_std = [0.05] * len(XS_URDF_JOINT_NAMES)
