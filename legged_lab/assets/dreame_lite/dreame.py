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

"""Configuration for Unitree robots.

The following configurations are available:

* :obj:`G1_MINIMAL_CFG`: G1 humanoid robot with minimal collision bodies

Reference: https://github.com/unitreerobotics/unitree_ros
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

from legged_lab.assets import ISAAC_ASSET_DIR

ARMATURE_90 = 0.028637594
ARMATURE_60 = 0.01503

_Z1_USD_DIR = f"{ISAAC_ASSET_DIR}/dreame_lite/dreame_z1/usd_cache"

@configclass
class MagiclabUrdfFileCfg(sim_utils.UrdfFileCfg):
    """URDF import defaults tuned for MagicLab humanoids."""

    fix_base: bool = False
    activate_contact_sensors: bool = True
    replace_cylinders_with_capsules: bool = True    #??
    merge_fixed_joints: bool = False #True
    self_collision: bool = False  # was True (perf)
    collision_from_visuals: bool = False
    collider_type: str = "convex_hull"
    joint_drive = sim_utils.UrdfConverterCfg.JointDriveCfg(
        drive_type="force",
        target_type="none",
        gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
    )
    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        retain_accelerations=False,
        linear_damping=0.0,
        angular_damping=0.0,
        max_linear_velocity=1000.0,
        max_angular_velocity=1000.0,
        max_depenetration_velocity=1.0,
    )
    articulation_props = sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=False,  # was True (perf)
        solver_position_iteration_count=8,
        solver_velocity_iteration_count=4,
    )


DREAMELITE_CFG = ArticulationCfg(
    spawn=MagiclabUrdfFileCfg(
        asset_path=f"{ISAAC_ASSET_DIR}/dreame_lite/dreame_z1/urdf/MagicBotZ1_23dof.urdf",
        # Fixed USD cache; delete usd_cache/ after URDF edits.
        usd_dir=_Z1_USD_DIR,
        force_usd_conversion=False,
    ),
    #TODO
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.75),
        joint_pos={
            "left_hip_pitch_joint": -0.35,
            "left_hip_roll_joint": 0.0,
            "left_hip_yaw_joint": 0.0,
            "left_knee_joint": 0.7,
            "left_ankle_pitch_joint": -0.35,
            "left_ankle_roll_joint": -0.0,

            "right_hip_pitch_joint": -0.35,
            "right_hip_roll_joint": 0.0,
            "right_hip_yaw_joint": 0.0,
            "right_knee_joint": 0.7,
            "right_ankle_pitch_joint": -0.35,
            "right_ankle_roll_joint": 0.0,

            "waist_yaw_joint":0.0,

            "left_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.15,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 1.0,
            "left_wrist_yaw_joint":0.0,

            "right_shoulder_pitch_joint": 0.2,
            "right_shoulder_roll_joint": -0.15,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 1.0,
            "right_wrist_yaw_joint":0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    #TODO
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                ".*_hip_yaw_joint",
                ".*_knee_joint",
            ],
            effort_limit_sim={
                ".*_hip_pitch_joint": 120,
                ".*_hip_roll_joint": 120,
                ".*_hip_yaw_joint": 120,
                ".*_knee_joint": 120,
            },
            velocity_limit_sim={
                ".*_hip_pitch_joint": 35,
                ".*_hip_roll_joint": 35,
                ".*_hip_yaw_joint": 35,
                ".*_knee_joint": 35,
            },
            stiffness={
                ".*_hip_pitch_joint": 100,
                ".*_hip_roll_joint": 100,
                ".*_hip_yaw_joint": 100,
                ".*_knee_joint": 100,
            },
            damping={
                ".*_hip_pitch_joint": 5.0,
                ".*_hip_roll_joint": 5.0,
                ".*_hip_yaw_joint": 5.0,
                ".*_knee_joint": 5.0,
            },
            armature={
                ".*_hip_pitch_joint": ARMATURE_90,
                ".*_hip_roll_joint": ARMATURE_90,
                ".*_hip_yaw_joint": ARMATURE_90,
                ".*_knee_joint": ARMATURE_90,
            },
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_ankle_pitch_joint",
                ".*_ankle_roll_joint",
            ],
            effort_limit_sim={
                ".*_ankle_pitch_joint": 80,
                ".*_ankle_roll_joint": 40,
            },
            velocity_limit_sim={
                ".*_ankle_pitch_joint": 18,
                ".*_ankle_roll_joint": 18,
            },
            stiffness={
                ".*_ankle_pitch_joint": 60,
                ".*_ankle_roll_joint": 60,
            },
            damping={
                ".*_ankle_pitch_joint": 3.0,
                ".*_ankle_roll_joint": 3.0,
            },
            armature=2.0 * ARMATURE_60,
        ),
        "waist": ImplicitActuatorCfg(
            joint_names_expr=[
                "waist_yaw_joint",
            ],
            effort_limit_sim={
                "waist_yaw_joint": 120,
            },
            velocity_limit_sim={
                "waist_yaw_joint": 35,
            },
            stiffness={
                "waist_yaw_joint": 80,
            },
            damping={
                "waist_yaw_joint": 4.0,
            },
            armature=ARMATURE_90,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_yaw_joint",
            ],
            effort_limit_sim={
                ".*_shoulder_pitch_joint": 50,
                ".*_shoulder_roll_joint": 50,
                ".*_shoulder_yaw_joint": 50,
                ".*_elbow_joint": 50,
                ".*_wrist_yaw_joint": 50,
            },
            velocity_limit_sim={
                ".*_shoulder_pitch_joint": 18,
                ".*_shoulder_roll_joint": 18,
                ".*_shoulder_yaw_joint": 18,
                ".*_elbow_joint": 18,
                ".*_wrist_yaw_joint": 18,
            },
            stiffness={
                ".*_shoulder_pitch_joint": 40,
                ".*_shoulder_roll_joint": 40,
                ".*_shoulder_yaw_joint": 40,
                ".*_elbow_joint": 40,
                ".*_wrist_yaw_joint": 40,
            },
            damping={
                ".*_shoulder_pitch_joint": 4.0,
                ".*_shoulder_roll_joint": 4.0,
                ".*_shoulder_yaw_joint": 4.0,
                ".*_elbow_joint": 4.0,
                ".*_wrist_yaw_joint": 4.0,
            },
            armature={
                ".*_shoulder_pitch_joint": ARMATURE_60,
                ".*_shoulder_roll_joint": ARMATURE_60,
                ".*_shoulder_yaw_joint": ARMATURE_60,
                ".*_elbow_joint": ARMATURE_60,
                ".*_wrist_yaw_joint": ARMATURE_60,
            },
        ),
    },
)

# Policy / AMP joint order for Z1 leg-only (12 DoF).
Z1_12DOF_URDF_JOINT_NAMES = [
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
]

# Indices of leg joints within full Z1 23-DoF policy order (DreameEnv.URDF_JOINT_NAMES).
Z1_23DOF_LEG_JOINT_INDICES = list(range(12))
