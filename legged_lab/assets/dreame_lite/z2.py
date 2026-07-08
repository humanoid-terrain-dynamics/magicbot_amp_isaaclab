# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""MagicBot Z2 articulation and action-scale definitions for Legged Lab."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from legged_lab.assets import ISAAC_ASSET_DIR
from legged_lab.assets.dreame_lite.dreame import MagiclabUrdfFileCfg

ARMATURE_90 = 0.028637594
ARMATURE_70 = 0.025392
ARMATURE_60 = 0.01503
ARMATURE_50 = 0.0063075

P70_2_MAX_TORQUE = 100.0
P70_2_RATED_SPEED = 20.0

P50_MAX_TORQUE = 17.5
P50_RATED_SPEED = 27.0

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

STIFFNESS_90 = ARMATURE_90 * NATURAL_FREQ**2
STIFFNESS_70 = ARMATURE_70 * NATURAL_FREQ**2
STIFFNESS_60 = ARMATURE_60 * NATURAL_FREQ**2
STIFFNESS_50 = ARMATURE_50 * NATURAL_FREQ**2

DAMPING_90 = 2.0 * DAMPING_RATIO * ARMATURE_90 * NATURAL_FREQ
DAMPING_70 = 2.0 * DAMPING_RATIO * ARMATURE_70 * NATURAL_FREQ
DAMPING_60 = 2.0 * DAMPING_RATIO * ARMATURE_60 * NATURAL_FREQ
DAMPING_50 = 2.0 * DAMPING_RATIO * ARMATURE_50 * NATURAL_FREQ

# Policy / AMP joint order (31 DoF), must match RobotCfg.urdf_joint_names in z2_walk_cfg.
Z2_URDF_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "head_pitch_joint",
    "head_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

_Z2_USD_DIR = f"{ISAAC_ASSET_DIR}/dreame_lite/z2/usd_cache"

Z2_CFG = ArticulationCfg(
    spawn=MagiclabUrdfFileCfg(
        asset_path=f"{ISAAC_ASSET_DIR}/dreame_lite/z2/urdf/MagicBotZ2.urdf",
        replace_cylinders_with_capsules=True,
        # Fixed USD cache; delete usd_cache/ after URDF edits. Head filters applied at runtime (pre-sim).
        usd_dir=_Z2_USD_DIR,
        force_usd_conversion=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.706206),
        joint_pos={
            "left_hip_pitch_joint": -0.3,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": 0.65,
            "left_ankle_pitch_joint": -0.3,
            "left_ankle_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.3,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": 0.65,
            "right_ankle_pitch_joint": -0.3,
            "right_ankle_roll_joint": 0.0,
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.0,
            "head_pitch_joint": 0.0,
            "head_yaw_joint": 0.0,
            "left_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.15,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 1.0,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
            "right_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.15,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 1.0,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.0,
            "right_wrist_yaw_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hips": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_yaw_joint",
                ".*_hip_roll_joint",
                ".*_hip_pitch_joint",
            ],
            effort_limit_sim={
                ".*_hip_pitch_joint": P70_2_MAX_TORQUE,
                ".*_hip_roll_joint": P70_2_MAX_TORQUE,
                ".*_hip_yaw_joint": P70_2_MAX_TORQUE,
            },
            velocity_limit_sim={
                ".*_hip_pitch_joint": P70_2_RATED_SPEED,
                ".*_hip_roll_joint": P70_2_RATED_SPEED,
                ".*_hip_yaw_joint": P70_2_RATED_SPEED,
            },
            stiffness={
                ".*_hip_pitch_joint": STIFFNESS_70,
                ".*_hip_roll_joint": STIFFNESS_70,
                ".*_hip_yaw_joint": STIFFNESS_70,
            },
            damping={
                ".*_hip_pitch_joint": DAMPING_70,
                ".*_hip_roll_joint": DAMPING_70,
                ".*_hip_yaw_joint": DAMPING_70,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_70 * 2,
                ".*_hip_roll_joint": ARMATURE_70 * 2,
                ".*_hip_yaw_joint": ARMATURE_70 * 2,
            },
        ),
        "knees": ImplicitActuatorCfg(
            joint_names_expr=[".*_knee_joint"],
            effort_limit_sim={".*_knee_joint": 120.0},
            velocity_limit_sim={".*_knee_joint": 35.0},
            stiffness={".*_knee_joint": STIFFNESS_90},
            damping={".*_knee_joint": DAMPING_90},
            armature={".*_knee_joint": ARMATURE_90},
        ),
        "ankle_pitch": ImplicitActuatorCfg(
            effort_limit_sim=80.0,
            velocity_limit_sim=18.0,
            joint_names_expr=[".*_ankle_pitch_joint"],
            stiffness=2.0 * STIFFNESS_60,
            damping=2.0 * DAMPING_60,
            armature=2.0 * ARMATURE_60,
        ),
        "ankle_roll": ImplicitActuatorCfg(
            effort_limit_sim=20.0,
            velocity_limit_sim=18.0,
            joint_names_expr=[".*_ankle_roll_joint"],
            stiffness=2.0 * STIFFNESS_60,
            damping=2.0 * DAMPING_60,
            armature=2.0 * ARMATURE_60,
        ),
        "waist_yaw": ImplicitActuatorCfg(
            effort_limit_sim=P70_2_MAX_TORQUE,
            velocity_limit_sim=P70_2_RATED_SPEED,
            joint_names_expr=["waist_yaw_joint"],
            stiffness=STIFFNESS_70,
            damping=DAMPING_70,
            armature=ARMATURE_70,
        ),
        "waist_roll_pitch": ImplicitActuatorCfg(
            effort_limit_sim=50.0,
            velocity_limit_sim=20.0,
            joint_names_expr=["waist_roll_joint", "waist_pitch_joint"],
            stiffness=2.0 * STIFFNESS_60,
            damping=2.0 * DAMPING_60,
            armature=2.0 * ARMATURE_60,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 50.0,
                ".*_shoulder_roll_joint": 50.0,
                ".*_shoulder_yaw_joint": 50.0,
                ".*_elbow_joint": 50.0,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 18.0,
                ".*_shoulder_roll_joint": 18.0,
                ".*_shoulder_yaw_joint": 18.0,
                ".*_elbow_joint": 18.0,
            },
            stiffness={
                ".*_shoulder_pitch_joint": STIFFNESS_60,
                ".*_shoulder_roll_joint": STIFFNESS_60,
                ".*_shoulder_yaw_joint": STIFFNESS_60,
                ".*_elbow_joint": STIFFNESS_60,
            },
            damping={
                ".*_shoulder_pitch_joint": DAMPING_60,
                ".*_shoulder_roll_joint": DAMPING_60,
                ".*_shoulder_yaw_joint": DAMPING_60,
                ".*_elbow_joint": DAMPING_60,
            },
            armature={
                ".*_shoulder_pitch_joint": ARMATURE_60 * 1.5,
                ".*_shoulder_roll_joint": ARMATURE_60 * 1.5,
                ".*_shoulder_yaw_joint": ARMATURE_60 * 1.5,
                ".*_elbow_joint": ARMATURE_60 * 1.5,
            },
        ),
        "wrists": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_wrist_roll_joint": P50_MAX_TORQUE,
                ".*_wrist_pitch_joint": P50_MAX_TORQUE,
                ".*_wrist_yaw_joint": P50_MAX_TORQUE,
            },
            velocity_limit_sim={
                ".*_wrist_roll_joint": P50_RATED_SPEED,
                ".*_wrist_pitch_joint": P50_RATED_SPEED,
                ".*_wrist_yaw_joint": P50_RATED_SPEED,
            },
            stiffness={
                ".*_wrist_roll_joint": STIFFNESS_50,
                ".*_wrist_pitch_joint": STIFFNESS_50,
                ".*_wrist_yaw_joint": STIFFNESS_50,
            },
            damping={
                ".*_wrist_roll_joint": DAMPING_50,
                ".*_wrist_pitch_joint": DAMPING_50,
                ".*_wrist_yaw_joint": DAMPING_50,
            },
            armature={
                ".*_wrist_roll_joint": ARMATURE_50,
                ".*_wrist_pitch_joint": ARMATURE_50,
                ".*_wrist_yaw_joint": ARMATURE_50,
            },
        ),
        "head": ImplicitActuatorCfg(
            joint_names_expr=["head_pitch_joint", "head_yaw_joint"],
            effort_limit_sim=P50_MAX_TORQUE,
            velocity_limit_sim=P50_RATED_SPEED,
            stiffness=STIFFNESS_50,
            damping=DAMPING_50,
            armature=ARMATURE_50,
        ),
    },
)

Z2_ACTION_SCALE = {}
for actuator in Z2_CFG.actuators.values():
    effort = actuator.effort_limit_sim
    stiffness = actuator.stiffness
    names = actuator.joint_names_expr
    if not isinstance(effort, dict):
        effort = {name: effort for name in names}
    if not isinstance(stiffness, dict):
        stiffness = {name: stiffness for name in names}
    for name in names:
        if name in effort and name in stiffness and stiffness[name]:
            Z2_ACTION_SCALE[name] = 0.25 * effort[name] / stiffness[name]

# Backward-compatible alias
Z2_CYLINDER_CFG = Z2_CFG
