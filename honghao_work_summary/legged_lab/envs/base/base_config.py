# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

import math
from dataclasses import MISSING

from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.sensors.camera import TiledCameraCfg
from legged_lab.sensors.lidar import LidarCfg


@configclass
class RewardCfg:
    pass


@configclass
class HeightScannerCfg:
    enable_height_scan: bool = False
    prim_body_name: str = MISSING
    resolution: float = 0.1
    size: tuple = (1.6, 1.0)
    debug_vis: bool = False
    drift_range: tuple = (0.0, 0.0)


@configclass
class BaseSceneCfg:
    max_episode_length_s: float = 20.0
    num_envs: int = 4096
    env_spacing: float = 2.5
    robot: ArticulationCfg = MISSING
    terrain_type: str = MISSING
    terrain_generator: TerrainGeneratorCfg = None
    max_init_terrain_level: int = 5
    height_scanner: HeightScannerCfg = HeightScannerCfg()
    lidar: LidarCfg = LidarCfg()
    depth_camera: TiledCameraCfg = TiledCameraCfg()


@configclass
class RobotCfg:
    actor_obs_history_length: int = 10
    critic_obs_history_length: int = 10
    action_scale: float = 0.25
    terminate_contacts_body_names: list = []
    feet_body_names: list = []
    # Optional: override Z1 defaults in DreameEnv (empty list = use built-in Z1 names).
    urdf_joint_names: list = []
    waist_joint_names: list = []
    left_arm_joint_names: list = []
    right_arm_joint_names: list = []
    # AMP: legs-only layout (12 leg joints + torso_rp, feet/knees end-effectors).
    amp_leg_only: bool = False
    # Ignore PhysX self-collisions between upper body (torso/arms/head) and legs.
    filter_upper_lower_self_collision: bool = False
    # --- Optional body/joint overrides for Z1 seed experiments.
    # When non-empty, DreameEnv uses these instead of the default Z1 names.
    hand_body_names: list = []
    elbow_body_names: list = []
    knee_body_names: list = []
    head_body_names: list | None = None  # None = auto-detect; [] = no head.
    left_leg_joint_names: list = []
    right_leg_joint_names: list = []
    ankle_joint_names: list = []
    amp_end_effector_body_names: list = []


@configclass
class ObsScalesCfg:
    lin_vel: float = 1.0
    ang_vel: float = 1.0
    projected_gravity: float = 1.0
    commands: float = 1.0
    joint_pos: float = 1.0
    joint_vel: float = 1.0
    actions: float = 1.0
    height_scan: float = 1.0


@configclass
class NormalizationCfg:
    obs_scales: ObsScalesCfg = ObsScalesCfg()
    clip_observations: float = 100.0
    clip_actions: float = 100.0
    height_scan_offset: float = 0.5


@configclass
class CommandRangesCfg:
    lin_vel_x: tuple = (-0.6, 1.0)
    lin_vel_y: tuple = (-0.5, 0.5)
    ang_vel_z: tuple = (-1.0, 1.0)
    heading: tuple = (-math.pi, math.pi)


@configclass
class CommandsCfg:
    resampling_time_range: tuple = (10.0, 10.0)
    rel_standing_envs: float = 0.2
    rel_heading_envs: float = 1.0
    # 固定比例环境专练「原地转向」：每步将线速度指令置 0，角速度仍由 ranges.ang_vel_z 采样
    rel_turn_in_place_envs: float = 0.0
    # Fixed-ratio lateral specialization: force vx and yaw-rate commands to zero.
    # When non-zero, DreameEnv partitions standing / turning / lateral / general
    # commands into mutually exclusive environment groups.
    rel_lateral_envs: float = 0.0
    heading_command: bool = True
    heading_control_stiffness: float = 0.5
    debug_vis: bool = True
    enable_lin_vel_x_curriculum: bool = False
    lin_vel_x_final_max: float | None = None
    lin_vel_x_curriculum_steps: int = 5_000_000
    lin_vel_x_curriculum_reward_term: str = "track_lin_vel_xy_exp"
    lin_vel_x_curriculum_threshold_ratio: float = 0.8
    lin_vel_x_curriculum_increment: float = 0.1
    ranges: CommandRangesCfg = CommandRangesCfg()


@configclass
class NoiseScalesCfg:
    lin_vel: float = 0.2
    ang_vel: float = 0.2
    projected_gravity: float = 0.05
    joint_pos: float = 0.01
    joint_vel: float = 1.5
    height_scan: float = 0.1


@configclass
class NoiseCfg:
    add_noise: bool = True
    noise_scales: NoiseScalesCfg = NoiseScalesCfg()


@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.6, 1.0),
            "dynamic_friction_range": (0.4, 0.8),
            "restitution_range": (0.0, 0.005),
            "num_buckets": 64,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "mass_distribution_params": (-2.5, 2.5),
            "operation": "add",
        },
    )
    randomize_pd_gains: EventTerm | None = None
    inertias: EventTerm | None = None
    reset_base = EventTerm(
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
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )
    joint_default: EventTerm | None = None
    arm_payload_mass: EventTerm | None = None
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
    )


@configclass
class ActionDelayCfg:
    enable: bool = False
    params: dict = {"max_delay": 5, "min_delay": 0}


@configclass
class JointObsDelayCfg:
    """Policy 观测 joint_pos/joint_vel 延迟，语义见 docs/JOINT_OBS_DELAY.md（RL step_dt 环缓冲）。"""

    enable: bool = False  # 对应 TextOp joint_obs_delay_randomize
    delay_ms_range: tuple = (4.0, 10.0)


@configclass
class ImuOffsetRandCfg:
    enable: bool = False
    # Per-axis additive bias ranges for simulated IMU channels.
    ang_vel_bias_range: tuple = (-0.0, 0.0)
    gravity_bias_range: tuple = (-0.0, 0.0)


@configclass
class UpperBodyDisturbanceCfg:
    """Simulate passive upper-body load + swinging (for leg-only policies).

    Applies sinusoidal position targets on non-policy joints (waist/arms) each step.
    When ``use_extended_pose_targets`` is enabled, ``arm_openness_range`` interpolates
    from the nominal default pose toward ``extended_pose_joint_offsets`` (1.0 = full reach).
    """

    enable: bool = False
    # Empty list → all joints not controlled by the policy.
    joint_names: list = []
    # Legacy uniform sampling (used when use_extended_pose_targets=False).
    swing_amplitude_range: tuple = (0.05, 0.35)
    swing_frequency_range: tuple = (0.4, 1.2)
    mean_offset_range: tuple = (-0.15, 0.15)
    in_episode_resample_interval_s: tuple = (3.0, 8.0)
    # Extended-pose mode: openness in [lo, hi] scales per-joint offsets below.
    use_extended_pose_targets: bool = False
    arm_openness_range: tuple = (0.0, 1.0)
    # Linearly interpolate arm_openness_range from start → arm_openness_range over sim steps.
    enable_arm_openness_curriculum: bool = False
    arm_openness_range_start: tuple = (0.0, 0.2)
    arm_openness_curriculum_steps: int = 500_000
    # Sample openness as: lo + (hi-lo) * u**power (0<power<1 biases toward full extension).
    arm_openness_bias_power: float = 1.0
    extended_pose_joint_offsets: dict = {}
    # Oscillation around the sampled mean pose (small jitter / 开合).
    extended_swing_amplitude_range: tuple = (0.03, 0.18)


@configclass
class DomainRandCfg:
    events: EventCfg = EventCfg()
    action_delay: ActionDelayCfg = ActionDelayCfg()
    joint_obs_delay: JointObsDelayCfg = JointObsDelayCfg()
    imu_offset: ImuOffsetRandCfg = ImuOffsetRandCfg()
    upper_body_disturbance: UpperBodyDisturbanceCfg = UpperBodyDisturbanceCfg()


@configclass
class PhysxCfg:
    gpu_max_rigid_patch_count: int = 10 * 2**15
    # GPU dynamics memory buffers. Bumped from IsaacLab defaults because the stock
    # values overflow and DROP CONTACTS at >=8192 envs on generated terrain (GRAVEL):
    #   PhysX error: PxGpuDynamicsMemoryConfig::collisionStackSize buffer overflow ...
    #   Contacts have been dropped.   (collisionStackSize == gpu_collision_stack_size)
    gpu_max_rigid_contact_count: int = 2**24           # IsaacLab default 2**23
    gpu_collision_stack_size: int = 2**28              # IsaacLab default 2**26 (pinned host mem)
    gpu_total_aggregate_pairs_capacity: int = 2**23    # IsaacLab default 2**21
    gpu_temp_buffer_capacity: int = 2**25              # IsaacLab default 2**24
    gpu_heap_capacity: int = 2**27                     # IsaacLab default 2**26


@configclass
class SimCfg:
    dt: float = 0.005
    decimation: int = 4
    physx: PhysxCfg = PhysxCfg()
