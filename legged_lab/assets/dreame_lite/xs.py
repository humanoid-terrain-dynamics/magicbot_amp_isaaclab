# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""MagicBot XS articulation and action-scale definitions for Legged Lab.

XS is a 15-DoF humanoid: 5 joints per leg (hip yaw/roll/pitch, knee pitch, ankle
pitch), waist yaw, and 2 joints per arm (shoulder pitch, elbow pitch). All
effort/velocity/stiffness/damping are injected via ImplicitActuatorCfg at runtime
because the source URDF declares effort=0, velocity=0 for every joint.

NOTE: effort/velocity/PD values are initial estimates for a ~40 kg humanoid and
must be verified against actual XS actuator specs before long training runs.
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from legged_lab.assets import ISAAC_ASSET_DIR
from legged_lab.assets.dreame_lite.dreame import MagiclabUrdfFileCfg

# --- Armature / PD gain constants (same formulas as Z2) ---
ARMATURE_90 = 0.028637594
ARMATURE_70 = 0.025392
ARMATURE_60 = 0.01503
ARMATURE_50 = 0.0063075

# Effort / velocity limits (initial estimates; verify against XS specs).
XS_HIP_MAX_TORQUE = 120.0
XS_HIP_RATED_SPEED = 30.0
XS_KNEE_MAX_TORQUE = 140.0
XS_KNEE_RATED_SPEED = 30.0
XS_ANKLE_MAX_TORQUE = 60.0
XS_ANKLE_RATED_SPEED = 20.0
XS_WAIST_MAX_TORQUE = 100.0
XS_WAIST_RATED_SPEED = 25.0
XS_ARM_MAX_TORQUE = 40.0
XS_ARM_RATED_SPEED = 25.0

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0

STIFFNESS_90 = ARMATURE_90 * NATURAL_FREQ**2
STIFFNESS_70 = ARMATURE_70 * NATURAL_FREQ**2
STIFFNESS_60 = ARMATURE_60 * NATURAL_FREQ**2
STIFFNESS_50 = ARMATURE_50 * NATURAL_FREQ**2

DAMPING_90 = 2.0 * DAMPING_RATIO * ARMATURE_90 * NATURAL_FREQ
DAMPING_70 = 2.0 * DAMPING_RATIO * ARMATURE_70 * NATURAL_FREQ
DAMPING_60 = 2.0 * DAMPING_RATIO * ARMATURE_60 * NATURAL_FREQ
DAMPING_50 = 2.0 * DAMPING_RATIO * ARMATURE_50 * NATURAL_FREQ

# Policy / AMP joint order (15 DoF), must match RobotCfg.urdf_joint_names in xs_run_cfg.
# This is the URDF joint declaration order.
XS_URDF_JOINT_NAMES = [
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_elbow_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_elbow_pitch_joint",
]

_XS_USD_DIR = f"{ISAAC_ASSET_DIR}/dreame_lite/xs/usd_cache"

XS_CFG = ArticulationCfg(
    spawn=MagiclabUrdfFileCfg(
        asset_path=f"{ISAAC_ASSET_DIR}/dreame_lite/xs/urdf/MagicBot_XS_202605-V02.urdf",
        replace_cylinders_with_capsules=True,
        # Fixed USD cache; delete usd_cache/ after URDF edits.
        usd_dir=_XS_USD_DIR,
        force_usd_conversion=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Pelvis-to-ankle vertical ~1.02 m for a straight leg; ~1.0 m with slight knee bend.
        pos=(0.0, 0.0, 1.0),
        joint_pos={
            "left_hip_yaw_joint": 0.0,
            "left_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -0.3,
            "left_knee_pitch_joint": 0.6,
            "left_ankle_pitch_joint": -0.3,
            "right_hip_yaw_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.3,
            "right_knee_pitch_joint": 0.6,
            "right_ankle_pitch_joint": -0.3,
            "waist_yaw_joint": 0.0,
            "left_shoulder_pitch_joint": 0.2,
            "left_elbow_pitch_joint": 0.3,
            "right_shoulder_pitch_joint": 0.2,
            "right_elbow_pitch_joint": 0.3,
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
                ".*_hip_pitch_joint": XS_HIP_MAX_TORQUE,
                ".*_hip_roll_joint": XS_HIP_MAX_TORQUE,
                ".*_hip_yaw_joint": XS_HIP_MAX_TORQUE,
            },
            velocity_limit_sim={
                ".*_hip_pitch_joint": XS_HIP_RATED_SPEED,
                ".*_hip_roll_joint": XS_HIP_RATED_SPEED,
                ".*_hip_yaw_joint": XS_HIP_RATED_SPEED,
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
            joint_names_expr=[".*_knee_pitch_joint"],
            effort_limit_sim=XS_KNEE_MAX_TORQUE,
            velocity_limit_sim=XS_KNEE_RATED_SPEED,
            stiffness=STIFFNESS_90,
            damping=DAMPING_90,
            armature=ARMATURE_90,
        ),
        "ankles": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_pitch_joint"],
            effort_limit_sim=XS_ANKLE_MAX_TORQUE,
            velocity_limit_sim=XS_ANKLE_RATED_SPEED,
            stiffness=2.0 * STIFFNESS_60,
            damping=2.0 * DAMPING_60,
            armature=2.0 * ARMATURE_60,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist_yaw_joint"],
            effort_limit_sim=XS_WAIST_MAX_TORQUE,
            velocity_limit_sim=XS_WAIST_RATED_SPEED,
            stiffness=STIFFNESS_90,
            damping=DAMPING_90,
            armature=ARMATURE_90,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_elbow_pitch_joint",
            ],
            effort_limit_sim=XS_ARM_MAX_TORQUE,
            velocity_limit_sim=XS_ARM_RATED_SPEED,
            stiffness=STIFFNESS_50,
            damping=DAMPING_50,
            armature=ARMATURE_50,
        ),
    },
)

# Per-joint action scale = 0.25 * effort / stiffness (same convention as Z2).
XS_ACTION_SCALE = {}
for _actuator in XS_CFG.actuators.values():
    _effort = _actuator.effort_limit_sim
    _stiffness = _actuator.stiffness
    _names = _actuator.joint_names_expr
    if not isinstance(_effort, dict):
        _effort = {name: _effort for name in _names}
    if not isinstance(_stiffness, dict):
        _stiffness = {name: _stiffness for name in _names}
    for _name in _names:
        if _name in _effort and _name in _stiffness and _stiffness[_name]:
            XS_ACTION_SCALE[_name] = 0.25 * _effort[_name] / _stiffness[_name]
