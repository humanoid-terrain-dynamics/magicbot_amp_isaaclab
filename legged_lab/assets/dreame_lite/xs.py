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

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from legged_lab.assets import ISAAC_ASSET_DIR
from legged_lab.assets.dreame_lite.dreame import MagiclabUrdfFileCfg

# --- Armature (URDF-derived, mass-consistent for the ~40 kg XS) ---
# armature[j] = child link inertia about the joint axis. Replaces the Z1/Z2-inherited
# ARMATURE_90/70/60/50, which were wrong for XS mass. Regenerate via
# `python magicbot-XS/compute_xs_armature.py`.
DAMPING_RATIO = 2.0
XS_ARMATURE = {
    ".*_hip_yaw_joint": 0.020788,
    ".*_hip_roll_joint": 0.011343,
    ".*_hip_pitch_joint": 0.150248,
    ".*_knee_pitch_joint": 0.088096,
    ".*_ankle_pitch_joint": 0.004407,
    "waist_yaw_joint": 0.274026,
    ".*_shoulder_pitch_joint": 0.048218,
    ".*_elbow_pitch_joint": 0.003446,
}
# Per-joint natural frequency (Hz), back-computed from the torque limit so the stiffness
# term saturates at dTh=0.3 rad. Heavy joints (waist / hip_pitch / shoulder) drop below
# 10 Hz to stay torque-feasible; clamped to [4, 10] Hz.
XS_OMEGA_HZ = {
    ".*_hip_yaw_joint": 10.0000,
    ".*_hip_roll_joint": 10.0000,
    ".*_hip_pitch_joint": 8.2119,
    ".*_knee_pitch_joint": 10.0000,
    ".*_ankle_pitch_joint": 10.0000,
    "waist_yaw_joint": 5.5509,
    ".*_shoulder_pitch_joint": 8.3692,
    ".*_elbow_pitch_joint": 10.0000,
}
XS_STIFFNESS = {n: XS_ARMATURE[n] * (XS_OMEGA_HZ[n] * 2.0 * math.pi) ** 2 for n in XS_ARMATURE}
XS_DAMPING = {n: 2.0 * DAMPING_RATIO * XS_ARMATURE[n] * (XS_OMEGA_HZ[n] * 2.0 * math.pi) for n in XS_ARMATURE}

_HIP_ACTUATOR_KEYS = (".*_hip_yaw_joint", ".*_hip_roll_joint", ".*_hip_pitch_joint")
_KNEE_ACTUATOR_KEYS = (".*_knee_pitch_joint",)
_ANKLE_ACTUATOR_KEYS = (".*_ankle_pitch_joint",)
_WAIST_ACTUATOR_KEYS = ("waist_yaw_joint",)
_ARM_ACTUATOR_KEYS = (".*_shoulder_pitch_joint", ".*_elbow_pitch_joint")


def _select_actuator_values(values: dict[str, float], keys: tuple[str, ...]) -> dict[str, float]:
    return {key: values[key] for key in keys}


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

# Per-joint PD (KP/KD) is derived above from XS_ARMATURE + XS_OMEGA_HZ; there is no
# single global NATURAL_FREQ (heavy joints use a lower one to stay torque-feasible).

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

_XS_URDF = f"{ISAAC_ASSET_DIR}/dreame_lite/xs/urdf/MagicBot_XS_202605-V02.urdf"
_XS_USD_DIR = f"{ISAAC_ASSET_DIR}/dreame_lite/xs/usd_cache"

XS_CFG = ArticulationCfg(
    spawn=MagiclabUrdfFileCfg(
        asset_path=_XS_URDF,
        replace_cylinders_with_capsules=True,
        # Keep collision geometry on every link so the URDF importer preserves all 15 joints.
        # Non-contact terrain pairs are filtered in DreameEnv before sim.reset().
        usd_dir=_XS_USD_DIR,
        force_usd_conversion=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # z=1.08: the foot sole just touches the floor and the knee clears it. The raw
        # URDF stance has the whole-body CoM projecting behind the foot (upper body CoM
        # ~6 cm behind the hip), so the leg is re-posed with a flat foot (hip+knee+ankle=0)
        # and hip_pitch slightly back so the CoM sits over the sole. This only buys a
        # quasi-stable spawn (~1.3 s zero-action hold); the policy must still learn active
        # balance via the stand_upright reward. See magicbot-XS/sanity_stance.py.
        pos=(0.0, 0.0, 1.08),
        joint_pos={
            "left_hip_yaw_joint": 0.0,
            "left_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -0.04,
            "left_knee_pitch_joint": 0.30,
            "left_ankle_pitch_joint": -0.26,
            "right_hip_yaw_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.04,
            "right_knee_pitch_joint": 0.30,
            "right_ankle_pitch_joint": -0.26,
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
            joint_names_expr=list(_HIP_ACTUATOR_KEYS),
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
            stiffness=_select_actuator_values(XS_STIFFNESS, _HIP_ACTUATOR_KEYS),
            damping=_select_actuator_values(XS_DAMPING, _HIP_ACTUATOR_KEYS),
            armature=_select_actuator_values(XS_ARMATURE, _HIP_ACTUATOR_KEYS),
        ),
        "knees": ImplicitActuatorCfg(
            joint_names_expr=list(_KNEE_ACTUATOR_KEYS),
            effort_limit_sim=XS_KNEE_MAX_TORQUE,
            velocity_limit_sim=XS_KNEE_RATED_SPEED,
            stiffness=_select_actuator_values(XS_STIFFNESS, _KNEE_ACTUATOR_KEYS),
            damping=_select_actuator_values(XS_DAMPING, _KNEE_ACTUATOR_KEYS),
            armature=_select_actuator_values(XS_ARMATURE, _KNEE_ACTUATOR_KEYS),
        ),
        "ankles": ImplicitActuatorCfg(
            joint_names_expr=list(_ANKLE_ACTUATOR_KEYS),
            effort_limit_sim=XS_ANKLE_MAX_TORQUE,
            velocity_limit_sim=XS_ANKLE_RATED_SPEED,
            stiffness=_select_actuator_values(XS_STIFFNESS, _ANKLE_ACTUATOR_KEYS),
            damping=_select_actuator_values(XS_DAMPING, _ANKLE_ACTUATOR_KEYS),
            armature=_select_actuator_values(XS_ARMATURE, _ANKLE_ACTUATOR_KEYS),
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=list(_WAIST_ACTUATOR_KEYS),
            effort_limit_sim=XS_WAIST_MAX_TORQUE,
            velocity_limit_sim=XS_WAIST_RATED_SPEED,
            stiffness=_select_actuator_values(XS_STIFFNESS, _WAIST_ACTUATOR_KEYS),
            damping=_select_actuator_values(XS_DAMPING, _WAIST_ACTUATOR_KEYS),
            armature=_select_actuator_values(XS_ARMATURE, _WAIST_ACTUATOR_KEYS),
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=list(_ARM_ACTUATOR_KEYS),
            effort_limit_sim=XS_ARM_MAX_TORQUE,
            velocity_limit_sim=XS_ARM_RATED_SPEED,
            stiffness=_select_actuator_values(XS_STIFFNESS, _ARM_ACTUATOR_KEYS),
            damping=_select_actuator_values(XS_DAMPING, _ARM_ACTUATOR_KEYS),
            armature=_select_actuator_values(XS_ARMATURE, _ARM_ACTUATOR_KEYS),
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
