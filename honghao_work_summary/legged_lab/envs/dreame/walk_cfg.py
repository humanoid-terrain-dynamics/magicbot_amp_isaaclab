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
# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the Dreame-Lab Project,
# and is distributed under the BSD-3-Clause license.
import glob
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
from legged_lab.assets.dreame_lite import DREAMELITE_CFG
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
_Z1_VIZ_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_visualization")
_Z1_AMP_DIR = os.path.join(_DREAME_PKG_DIR, "datasets", "motion_amp_expert", "z1")


@configclass
class GaitCfg:
    gait_air_ratio_l: float = 0.5
    gait_air_ratio_r: float = 0.5
    gait_phase_offset_l: float = 0.38
    gait_phase_offset_r: float = 0.88
    gait_cycle: float = 1.0
    low_speed_threshold: float = 0.1


@configclass
class RobustnessScaleCfg:
    """鲁棒性统一缩放配置。

    使用方式:
        cfg = DreameWalkFlatEnvCfg()
        cfg.robustness.scale = 1.2  # 整体增强20%

        # 或单独控制
        cfg.robustness.mass_scale = 1.3

    ``scale=1.0``（默认）为数学恒等 → 不影响任何现有 seed。
    """

    scale: float = 1.0
    friction_scale: float | None = None
    mass_scale: float | None = None
    pd_gain_scale: float | None = None
    inertia_scale: float | None = None
    init_state_scale: float | None = None
    joint_scale: float | None = None
    imu_scale: float | None = None

    def __post_init__(self):
        """自动填充未设置的独立缩放。"""
        if self.friction_scale is None:
            self.friction_scale = self.scale
        if self.mass_scale is None:
            self.mass_scale = self.scale
        if self.pd_gain_scale is None:
            self.pd_gain_scale = self.scale
        if self.inertia_scale is None:
            self.inertia_scale = self.scale
        if self.init_state_scale is None:
            self.init_state_scale = self.scale
        if self.joint_scale is None:
            self.joint_scale = self.scale
        if self.imu_scale is None:
            self.imu_scale = self.scale


def scale_symmetric_range(r: tuple[float, float], s: float) -> tuple[float, float]:
    """缩放对称范围 (a, b) -> (a*s, b*s)"""
    return (r[0] * s, r[1] * s)


def scale_positive_range(r: tuple[float, float], s: float) -> tuple[float, float]:
    """缩放正数范围，保持中心点不变。"""
    center = (r[0] + r[1]) / 2.0
    half = (r[1] - r[0]) / 2.0
    return (max(center - half * s, 0.0), center + half * s)


@configclass
class LiteRewardCfg:
    # ---------------------速度跟踪-------------------------
    track_lin_vel_xy_exp = RewTerm(func=mdp.track_lin_vel_xy_yaw_frame_exp, weight=2.5, params={"std": 0.5})    #0.35
    track_ang_vel_z_exp = RewTerm(func=mdp.track_ang_vel_z_world_exp, weight=2.0, params={"std": 0.5})  #0.6,0.35
    # 低速段 (0.1~0.5 m/s / rad/s) 额外线速度 + yaw 跟踪
    # track_lin_vel_xy_low_speed = RewTerm(
    #     func=mdp.track_lin_vel_xy_yaw_frame_exp_low_speed,
    #     weight=3.0,
    #     params={"std": 0.2, "std_yaw": 0.2, "min_speed": -0.5, "max_speed": 0.5, "min_yaw": -0.3, "max_yaw": 0.3},
    # )

    # ---------------------机身姿态---------------------------
    # 惩罚竖直方向速度（对极端冲击速度做限幅，减少训练尖峰）
    lin_vel_z_l2 = RewTerm(
        func=mdp.lin_vel_z_l2,
        weight=-0.03,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link"), "max_abs_vel": 2.5},
    )  #-1.0
    # 惩罚 roll / pitch 角速度
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.3, params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")})   #-0.05
    #  通过重力方向保持 base竖直
    # flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.03, params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")})    #-1.0
    #  低速时额外约束机身 pitch 更竖直
    # pitch_upright_when_slow = RewTerm(
    #     func=mdp.pitch_upright_l2_when_slow,
    #     weight=-0.2,
    #     params={"cmd_threshold": 0.1, "asset_cfg": SceneEntityCfg("robot", body_names="torso_link")},
    # )
    #  机身高度下限约束（低于阈值时惩罚）
    # root_height_min_l2 = RewTerm(func=mdp.root_height_below_threshold_l2, weight=-10.0, params={"min_height": 0.7})
    ##  在静止时让关节 别乱动
    joint_default_when_still = RewTerm(func=mdp.joint_default_when_still, weight=-0.5)    #-0.2
    # 行走时鼓励腿部 hip/knee/ankle 保持适度弯曲（相对 default 略加深）
    # leg_bend_pose = RewTerm(
    #     func=mdp.leg_bend_pose_exp,
    #     weight=0.3,
    #     params={
    #         "std": 0.18,
    #         "cmd_threshold": 0.1,
    #         "hip_pitch_offset": 0.1,
    #         "knee_offset": -0.2,
    #         "ankle_pitch_offset":0.1,
    #     },
    # )

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-3.0,    #-1.0
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_sensor", body_names=[".*_knee_link", ".*_shoulder_roll_link", ".*_elbow_link","pelvis", ".*_wrist_yaw_link"]
            ),
            "threshold": 1.0,
        },
    )

    # ---------------------脚姿态---------------------------
    #  脚roll不平
    # feet_roll_anytime = RewTerm(
    #     func=mdp.joint_default_anytime,
    #     weight=-0.25,#-0.25,
    #     params={
    #         "asset_cfg": SceneEntityCfg(
    #             "robot",
    #             joint_names=[
    #                 ".*_ankle_roll_joint",
    #             ],
    #         )
    #     },
    # )
    #  约束双脚横向距离
    feet_y_distance = RewTerm(func=mdp.feet_y_distance, weight=-1.0)
    #  约束左右步长（前向摆幅）对称，重点改善中低速偏步
    # stride_length_symmetry = RewTerm(func=mdp.stride_length_symmetry, weight=-0.8, params={"cmd_threshold": 0.1})
    #  惩罚 脚在地面滑动
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.3,   # -0.25
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
        },
    )
    # 支撑期脚绕竖直轴扭转（拧脚）
    feet_contact_yaw_twist = RewTerm(
        func=mdp.feet_contact_yaw_twist_l2,
        weight=-0.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
            "contact_threshold": 5.0,
            "cmd_threshold": 0.0,
        },
    )
    #  惩罚 feet承受过大冲击力
    feet_force = RewTerm(
        func=mdp.body_force,
        weight=-0.0001,   #-3e-3
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "threshold": 300,
            "max_reward": 600,
        },
    )
    #  脚落地缓冲：摆动下落段减速（触地瞬间见 touchdown_vz）
    # soft_landing = RewTerm(
    #     func=mdp.soft_landing_reward,
    #     weight=5.0,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    #         "sigma": 0.12,
    #         "min_descent_speed": 0.02,
    #     },
    # )
    # 摆动期脚垂直速度有界：抬脚/下落都不要太猛
    # swing_foot_vel_smooth = RewTerm(
    #     func=mdp.swing_foot_vel_smooth_exp,
    #     weight=1.0,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    #         "sigma": 0.06,
    #         "max_upward_vel": 0.15,s
    #         "max_downward_vel": 0.15,
    #         "cmd_threshold": 0.1,
    #     },
    # )
    #  触地：swing 下落 + 触地窗口 toe/heel 分点速度 + peak +  partial contact
    # touchdown_vz = RewTerm(
    #     func=mdp.touchdown_vertical_speed_reward,
    #     weight=-1.0,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    #         "toe_asset_cfg": SceneEntityCfg(
    #             "robot", body_names=["left_foot_toe_link", "right_foot_toe_link"]
    #         ),
    #         "heel_asset_cfg": SceneEntityCfg(
    #             "robot", body_names=["left_foot_heel_link", "right_foot_heel_link"]
    #         ),
    #         "sigma": 0.15,
    #         "post_touchdown_time": 0.10,
    #         "use_peak_downward_speed": True,
    #         "min_contact_force": 0.0,
    #         "penalize_swing_descent": True,
    #         "swing_descent_min_speed": 0.015,
    #         "swing_penalty_scale": 0.6,
    #         "partial_contact_margin": 0.012,
    #         "partial_contact_scale": 1.5,
    #     },
    # )
    # 触地瞬间脚应接近全掌平放，抑制脚尖先点地再跟脚砸地
    # touchdown_foot_flat = RewTerm(
    #     func=mdp.touchdown_foot_flat_l2,
    #     weight=-30.0,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    #         "ankle_pitch_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint"]),
    #         "ankle_pitch_scale": 0.5,
    #     },
    # )
    #  feet离地高度
    # feet_height_from_ground = RewTerm(
    #     func=mdp.feet_clearance_swing_reward,
    #     weight=0.5,#0.25,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    #         "target_height": 0.14,  #0.3
    #         "cmd_threshold": 0.1,
    #     },
    # )
    # 惩罚脚部 Z 向加速度过大（落地/抬腿更柔和）
    # feet_acc_z = RewTerm(
    #     func=mdp.feet_lin_acc_z_l2,
    #     weight=-0.0001,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    #         "cmd_threshold": 0.1,
    #     },
    # )
    # 有速度/转向命令时必须单脚支撑（惩罚双足离地或双足同时着地）
    # feet_single_stance = RewTerm(
    #     func=mdp.feet_single_stance_penalty,
    #     weight=-0.5,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
    #         "cmd_threshold": 0.1,
    #     },
    # )
    # 惩罚脚部 Z 向加速度过大（落地/抬腿更柔和）
    # feet_acc_z = RewTerm(
    #     func=mdp.feet_lin_acc_z_l2,
    #     weight=-3e-3,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    #         "cmd_threshold": 0.1,
    #     },
    # )
    #  swing早期  抬腿速度+离地高度
    # feet_Z_vel_early = RewTerm(
    #     func=mdp.feet_early_lift_reward,
    #     weight=1.0,#0.25,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_ankle_roll_link"),
    #         "early_ratio": 0.3,
    #         "extract_height":0.2,   #0.25
    #         "target_upward_vel":0.2,
    #     },
    # )
    # ---------------------正则化--------------------------
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)    #-2.0
    # 惩罚 所有关节能量消耗
    # energy = RewTerm(func=mdp.energy, weight=-1e-4) #-1e-3
    # 惩罚 关节加速度
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.0003) #-0.01
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)




    # joint_deviation_arms = RewTerm(
    #     func=mdp.joint_deviation_l1,
    #     weight=-0.2,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_roll_joint", ".*_shoulder_yaw_joint", ".*_wrist_yaw_joint",".*_elbow_joint",".*_shoulder_pitch_joint"])},
    # )
    # joint_deviation_legs = RewTerm(
    #     func=mdp.joint_deviation_l1,
    #     weight=-0.02,
    #     params={
    #         "asset_cfg": SceneEntityCfg(
    #             "robot",
    #             joint_names=[
    #                 ".*_hip_pitch_joint",
    #                 ".*_knee_joint",
    #                 ".*_ankle_pitch_joint",
    #                 ".*_ankle_roll_joint",
    #             ],
    #         )
    #     },
    # )

    # ##  摆动期：脚不能有力（不能踩地）
    # gait_feet_frc_perio = RewTerm(func=mdp.gait_feet_frc_perio, weight=0.7, params={"delta_t": 0.02, "cmd_threshold": 0.1})
    # ##  支撑期：脚速度要小
    # gait_feet_spd_perio = RewTerm(func=mdp.gait_feet_spd_perio, weight=0.5, params={"delta_t": 0.02, "cmd_threshold": 0.1})
    # ##  支撑期：脚要有力
    # gait_feet_frc_support_perio = RewTerm(
    #     func=mdp.gait_feet_frc_support_perio, weight=0.3, params={"delta_t": 0.02, "cmd_threshold": 0.1}
    # )
    # 触地状态与 gait phase 对齐：支撑期应触地，摆动期应离地
    gait_feet_contact_number = RewTerm(
        func=mdp.gait_feet_contact_number,
        weight=2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*_ankle_roll_link"),
            "contact_threshold": 5.0,
            "match_reward": 1.0,
            "mismatch_penalty": 0.3,
            "cmd_threshold": 0.0,
        },
    )
    # 腿部 pitch 关节（hip/knee/ankle）跟踪 gait_phase sin/cos 开环摆腿目标
    # leg_pitch_gait_tracking = RewTerm(
    #     func=mdp.leg_pitch_gait_phase_tracking_exp,
    #     weight=1.0,
    #     params={
    #         "std": 0.25,
    #         "delta_t": 0.02,
    #         "cmd_threshold": 0.1,
    #         "hip_pitch_amp": 0.18,
    #         "knee_amp": 0.20,
    #         "ankle_pitch_amp": 0.10,
    #         "leg_phase_offset": 0.5,
    #     },
    # )

    # ankle_torque = RewTerm(func=mdp.ankle_torque, weight=-0.0005)
    # ankle_action = RewTerm(func=mdp.ankle_action, weight=-0.001)
    # hip_roll_action = RewTerm(func=mdp.hip_roll_action, weight=-1.0)
    # hip_yaw_action = RewTerm(fugnc=mdp.hip_yaw_action, weight=-1.0)
    
    
    # dof_acc_l2 = RewTerm(
    #     func=mdp.joint_acc_l2,
    #     weight=-1e-7,
    #     params={
    #         "asset_cfg": SceneEntityCfg(
    #             "robot",
    #             joint_names=[
    #                 ".*_ankle_pitch_joint",
    #                 ".*_ankle_roll_joint",
    #             ],
    #         )
    #     },
    # )
    # 超过扭矩阈值才惩罚（reward 形式的软限制）
    torque_limit_excess = RewTerm(
        func=mdp.joint_torque_limit_excess_l2,
        weight=-0.02,
        params={
            # Fallback default; per-joint limits below follow URDF effort limits.
            "torque_limit": 120.0,
            "torque_limits": {
                ".*_hip_pitch_joint": 120.0,
                ".*_hip_roll_joint": 120.0,
                ".*_hip_yaw_joint": 120.0,
                ".*_knee_joint": 120.0,
                ".*_ankle_pitch_joint": 80.0,
                ".*_ankle_roll_joint": 40.0,
                "waist_yaw_joint": 120.0,
                ".*_shoulder_pitch_joint": 50.0,
                ".*_shoulder_roll_joint": 50.0,
                ".*_shoulder_yaw_joint": 50.0,
                ".*_elbow_joint": 50.0,
                ".*_wrist_yaw_joint": 50.0,
            },
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        },
    )
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2, params={"asset_cfg": SceneEntityCfg("robot", body_names="torso_link")}, weight=-1.5
    )


@configclass
class DreameWalkFlatEnvCfg:#要转换的文件名称
    amp_motion_files_display: list[str] = [
        os.path.join(_Z1_VIZ_DIR, name)
        for name in (
            "walk_ahead.txt",
            "walk_back.txt",
            "walk_left.txt",
            "walk_right.txt",
            "run_ahead.txt",
            "run_left.txt",
            "run_right.txt",
            "turn_left.txt",
            "turn_right.txt",
        )
    ]
    device: str = "cuda:0"
    scene: BaseSceneCfg = BaseSceneCfg(
        max_episode_length_s=20.0,# 40.0,
        num_envs=4096,
        env_spacing=2.5,
        robot=DREAMELITE_CFG,
        terrain_type="plane",
        # terrain_type="generator",
        # terrain_generator=GRAVEL_TERRAINS_CFG,
        # max_init_terrain_level=0,
        height_scanner=HeightScannerCfg(
            enable_height_scan=True,
            prim_body_name="pelvis",
            resolution=0.1,
            size=(0.2, 0.2),    #(1.6, 1.0)
            debug_vis=False,
            drift_range=(0.0, 0.0),  # (0.3, 0.3)
        ),
    )
    robot: RobotCfg = RobotCfg(
        actor_obs_history_length=10,
        critic_obs_history_length=10,
        action_scale=0.25,
        terminate_contacts_body_names=[".*_knee_link", ".*_shoulder_roll_link",".*_elbow_link", "pelvis"],
        feet_body_names=[".*_ankle_roll_link"],
    )
    reward = LiteRewardCfg()
    gait = GaitCfg()
    robustness: RobustnessScaleCfg = RobustnessScaleCfg()
    enable_reward_weight_curriculum: bool = True
    enable_push_curriculum: bool = False
    push_curriculum_steps: int = 1
    push_curriculum_velocity_max_start: float = 1.0
    push_curriculum_velocity_max_end: float = 1.0
    push_curriculum_interval_start: tuple[float, float] = (10.0, 15.0)
    push_curriculum_interval_end: tuple[float, float] = (10.0, 15.0)
    enable_cmd_tracking_termination: bool = False
    cmd_tracking_fail_time_s: float = 4.0
    cmd_tracking_min_lin_cmd: float = 0.2
    cmd_tracking_min_yaw_cmd: float = 0.2
    cmd_tracking_lin_err_threshold: float = 0.3
    cmd_tracking_yaw_err_threshold: float = 0.2
    reward_weight_curriculum_steps: int = 250000
    reward_weight_curriculum_targets: dict[str, float] = {
        "lin_vel_z_l2": -0.3,
        "ang_vel_xy_l2": -0.6,
        "feet_force": -0.003,
        "action_rate_l2": -0.005,
        # "soft_landing": 0.0,
        # "feet_acc_z": -0.001,
        # "dof_acc_l2": -1e-6,
        "body_orientation_l2": -3.0,
        # "touchdown_vz": -2.5,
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
        debug_vis=False,
        enable_lin_vel_x_curriculum=False,
        lin_vel_x_final_max=2.5,
        lin_vel_x_curriculum_steps=5_000_000,
        lin_vel_x_curriculum_reward_term="track_lin_vel_xy_exp",
        lin_vel_x_curriculum_threshold_ratio=0.8,
        lin_vel_x_curriculum_increment=0.5,
        ranges=CommandRangesCfg(
            lin_vel_x=(-0.7, 2.0), lin_vel_y=(-0.7, 0.7), ang_vel_z=(-2.0, 2.0), heading=(-math.pi, math.pi)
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
                    "static_friction_range": (0.2, 1.0),#(0.6, 1.0),
                    "dynamic_friction_range": (0.2, 0.7),#(0.4, 0.8),
                    "restitution_range": (0.0, 0.5),
                    "num_buckets": 64,
                },
            ),
            add_base_mass=EventTerm(
                func=mdp.randomize_rigid_body_mass,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                    "mass_distribution_params": (-5.0, 5.0),    #(-2.5, 2.5)
                    "operation": "add",
                },
            ),
            randomize_pd_gains=EventTerm(
                func=mdp.randomize_actuator_gains,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                    "stiffness_distribution_params": (0.8, 1.3),
                    "damping_distribution_params": (0.8, 1.4),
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
                    "velocity_range": (0.0, 0.0),
                },
            ),
            joint_default=EventTerm(
                func=mdp.randomize_joint_default_pos,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                    "position_offset_range": (-0.03, 0.03),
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
            enable=True,
            ang_vel_bias_range=(-0.05, 0.05),
            gravity_bias_range=(-0.03, 0.03),
        ),
        joint_obs_delay=JointObsDelayCfg(enable=False, delay_ms_range=(4.0, 10.0)),
        # action_delay=ActionDelayCfg(enable=True, params={"max_delay": 1, "min_delay": 0}),
    )
    sim: SimCfg = SimCfg(dt=0.005, decimation=4, physx=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15))

    def __post_init__(self):
        """应用鲁棒性统一缩放（scale=1.0 时为零操作，不影响现有 seed）。

        基于 ds_recommend.md: 整体 scale 或独立 *_scale 对 domain_rand 的
        physics_material / add_base_mass / randomize_pd_gains / inertias /
        reset_base / reset_robot_joints / imu_offset 进行缩放。
        缩放以 1.0 为基准（scale_positive_range(1.0) == 原区间）。
        """
        r = self.robustness
        events = self.domain_rand.events
        if r.friction_scale != 1.0:
            events.physics_material.params["static_friction_range"] = scale_symmetric_range(
                events.physics_material.params["static_friction_range"], r.friction_scale
            )
            events.physics_material.params["dynamic_friction_range"] = scale_symmetric_range(
                events.physics_material.params["dynamic_friction_range"], r.friction_scale
            )
        if r.mass_scale != 1.0:
            events.add_base_mass.params["mass_distribution_params"] = scale_symmetric_range(
                events.add_base_mass.params["mass_distribution_params"], r.mass_scale
            )
        if r.pd_gain_scale != 1.0 and events.randomize_pd_gains is not None:
            events.randomize_pd_gains.params["stiffness_distribution_params"] = scale_symmetric_range(
                events.randomize_pd_gains.params["stiffness_distribution_params"], r.pd_gain_scale
            )
            events.randomize_pd_gains.params["damping_distribution_params"] = scale_symmetric_range(
                events.randomize_pd_gains.params["damping_distribution_params"], r.pd_gain_scale
            )
        if r.inertia_scale != 1.0 and events.inertias is not None:
            events.inertias.params["inertias_range"] = scale_symmetric_range(
                events.inertias.params["inertias_range"], r.inertia_scale
            )
        if r.init_state_scale != 1.0:
            for k in ("x", "y", "yaw"):
                events.reset_base.params["pose_range"][k] = scale_symmetric_range(
                    events.reset_base.params["pose_range"][k], r.init_state_scale
                )
            for k in ("x", "y", "z", "roll", "pitch", "yaw"):
                events.reset_base.params["velocity_range"][k] = scale_symmetric_range(
                    events.reset_base.params["velocity_range"][k], r.init_state_scale
                )
        if r.joint_scale != 1.0:
            events.reset_robot_joints.params["position_range"] = scale_positive_range(
                events.reset_robot_joints.params["position_range"], r.joint_scale
            )
            if events.joint_default is not None:
                events.joint_default.params["position_offset_range"] = scale_symmetric_range(
                    events.joint_default.params["position_offset_range"], r.joint_scale
                )
        if r.imu_scale != 1.0:
            self.domain_rand.imu_offset.ang_vel_bias_range = scale_symmetric_range(
                self.domain_rand.imu_offset.ang_vel_bias_range, r.imu_scale
            )
            self.domain_rand.imu_offset.gravity_bias_range = scale_symmetric_range(
                self.domain_rand.imu_offset.gravity_bias_range, r.imu_scale
            )
@configclass
class DreameWalkAgentCfg(RslRlOnPolicyRunnerCfg):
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
        rnd_cfg=None,  # RslRlRndCfg()
    )
    clip_actions = None
    save_interval = 100
    runner_class_name = "AmpOnPolicyRunner"
    experiment_name = "walk"
    run_name = ""
    logger = "tensorboard"
    neptune_project = "walk"
    wandb_project = "walk"
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    # amp parameter
    amp_reward_coef = 0.6 #0.15
    enable_amp_reward_coef_curriculum = True
    amp_reward_coef_initial = 0.1
    amp_reward_coef_target = 0.6
    amp_reward_coef_curriculum_iters = 8000
    MOTION_DIR = _Z1_AMP_DIR
    amp_motion_files = sorted(glob.glob(f"{MOTION_DIR}/*.txt"))
    # amp_motion_files = ["legged_lab/envs/dreame/datasets/motion_amp_expert/walk_ahead.txt"]
    amp_num_preload_transitions = 200000
    amp_task_reward_lerp = 0.5
    amp_discr_hidden_dims = [1024, 512, 256]
    #TODO
    min_normalized_std = [0.05] * 23
