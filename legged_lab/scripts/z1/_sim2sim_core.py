# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Generic CPU MuJoCo sim2sim runner for the AMP/legged_lab policies.

Loads a trained actor — either a **JIT TorchScript** export (``torch.jit.load``) or a
**raw rsl_rl checkpoint** (``model_state_dict`` + ``amp_normalizer``) produced by
``legged_lab/scripts/play.py`` / ``train.py`` — and rolls it out closed-loop in MuJoCo.

The obs/action contract is **inferred from the policy weights**, not hardcoded:
  * ``num_action``      = actor last-linear out_features
  * ``actor_in_dim``    = actor first-linear in_features
  * ``frame_dim``       = ``actor_in_dim / history``  (history is a cfg constant, default 10)
  * ``N`` (joint count) = ``(frame_dim - 15) / 3``     (15 = 3 ang_vel + 3 grav + 3 cmd + 2 sin + 2 cos + 2 phase_ratio)
and we assert ``N == num_action``.

Per-frame obs (must match ``DreameEnv.compute_current_observations``):
  [root_ang_vel_b(3), projected_gravity_b(3), command(3),
   joint_pos - default(N), joint_vel(N), prev_action(N),
   sin(2*pi*phase)(2), cos(2*pi*phase)(2), phase_ratio(2)]
All obs scales are 1.0; the history buffer is clipped to ``clip_observations`` (no empirical
normalization — ``amp_normalizer`` in the checkpoint is for the AMP discriminator, not the actor).

Joint mapping is **name-driven**: policy-order arrays (kp/kd/tau/default) are paired with the
canonical policy joint-name list, and mapped at init to MuJoCo actuator / qpos / qvel addresses
by joint name — so XML joint ordering does not have to match the policy order.

Usage from a thin entry script (``sim2sim.py`` / ``sim2sim_z2.py``)::

    from legged_lab.scripts._sim2sim_core import ROBOTS, run
    run(robot="z1", policy_path="...", model_path="...", duration=..., headless=..., smoke=...)

CLI flags (when invoked directly): ``--robot``, ``--policy``, ``--model``, ``--duration``,
``--headless``, ``--smoke N``, ``--command vx vy wz``, ``--zero-command-after S``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from legged_lab.scripts.play_video_recorder import _save_with_cv2, _save_with_imageio
from legged_lab.scripts.z1._mjlab_terrain_assets import generate_mjlab_terrain_assets

try:
    import mujoco_viewer
except ImportError:  # optional in headless mode
    mujoco_viewer = None
try:
    from pynput import keyboard
except ImportError:  # optional in headless mode
    keyboard = None


def _patch_mujoco_viewer_markers() -> None:
    """Make ``mujoco_viewer.add_marker`` work on mujoco >= 3.8.

    The upstream ``_add_marker_to_scene`` sets ``MjvGeom.texid`` / ``texuniform`` / ``texrepeat``,
    which mujoco 3.8 removed (replaced by ``segid``/``matid``/``texcoord``) — so every
    ``add_marker()`` raises ``AttributeError``. This replaces it with a guarded copy so on-screen
    marker labels (e.g. the command-velocity readout) render correctly. No-op on older mujoco.
    """
    if mujoco_viewer is None:
        return
    try:
        if hasattr(mujoco.MjvGeom(), "texid"):
            return  # old mujoco: upstream code already works
    except Exception:
        return

    def _add_marker_to_scene(self, marker):
        if self.scn.ngeom >= self.scn.maxgeom:
            raise RuntimeError("Ran out of geoms. maxgeom: %d" % self.scn.maxgeom)
        g = self.scn.geoms[self.scn.ngeom]
        g.dataid = -1
        g.objtype = mujoco.mjtObj.mjOBJ_UNKNOWN
        g.objid = -1
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        if hasattr(g, "texid"):
            g.texid = -1
        if hasattr(g, "texuniform"):
            g.texuniform = 0
        if hasattr(g, "texrepeat"):
            g.texrepeat[0] = 1
            g.texrepeat[1] = 1
        g.emission = 0
        g.specular = 0.5
        g.shininess = 0.5
        g.reflectance = 0
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size[:] = np.ones(3) * 0.1
        g.mat[:] = np.eye(3)
        g.rgba[:] = np.ones(4)
        for key, value in marker.items():
            if isinstance(value, (int, float)) or isinstance(value, mujoco.mjtGeom):
                setattr(g, key, value)
            elif isinstance(value, (tuple, list, np.ndarray)):
                attr = getattr(g, key)
                attr[:] = np.asarray(value).reshape(attr.shape)
            elif isinstance(value, str):
                assert key == "label", "Only label is a string in mjtGeom."
                if value is None:
                    g.label[0] = 0
                else:
                    g.label = value
            elif hasattr(g, key):
                raise ValueError("mjtGeom has attr {} but type {} is invalid".format(key, type(value)))
            else:
                raise ValueError("mjtGeom doesn't have field %s" % key)
        self.scn.ngeom += 1

    mujoco_viewer.MujocoViewer._add_marker_to_scene = _add_marker_to_scene


_patch_mujoco_viewer_markers()


# --------------------------------------------------------------------------- #
# Canonical policy joint orders (must match DreameEnv.URDF_JOINT_NAMES / Z2_URDF_JOINT_NAMES)
# --------------------------------------------------------------------------- #
Z1_23DOF_POLICY_JOINTS: List[str] = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_yaw_joint",
]

Z2_31DOF_POLICY_JOINTS: List[str] = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "head_pitch_joint", "head_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

DEFAULT_Z1_XML = REPO_ROOT / "legged_lab" / "assets" / "dreame_lite" / "dreame_z1" / "mjcf" / "MagicBotZ1_23dof_20260325.xml"
DEFAULT_Z2_XML = REPO_ROOT / "legged_lab" / "assets" / "dreame_lite" / "z2" / "mjcf" / "MagicBotZ2_hosted.xml"
DEFAULT_GENERATED_TERRAIN_DIR = REPO_ROOT / "outputs" / "sim2sim_terrain" / "mjlab_gravel"


# --------------------------------------------------------------------------- #
# Per-robot config
# --------------------------------------------------------------------------- #
@dataclass
class RobotConfig:
    name: str
    model_path: Path
    policy_joints: List[str]
    default_dof_pos: np.ndarray   # policy order, len = num_action
    kp: np.ndarray                # policy order
    kd: np.ndarray                # policy order
    tau_limit: np.ndarray         # policy order
    base_z: float
    # gait
    gait_air_ratio: Tuple[float, float] = (0.38, 0.38)
    gait_phase_offset: Tuple[float, float] = (0.38, 0.88)
    gait_cycle: float = 0.85
    # sim
    dt: float = 0.005
    decimation: int = 4
    action_scale: float = 0.25
    clip_obs: float = 100.0
    clip_action: float = 100.0
    history: int = 10
    command_init: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    command_ranges: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = None
    # IMU sensor names (gyro is body-frame by MuJoCo convention); None => derive from qvel
    gyro_sensor: Optional[str] = "angular-velocity"
    # Sim-only passive heading anchor: a torsional spring on the free-joint yaw pulling it toward
    # the initial world heading. NOT an IMU feedback controller (it does not measure yaw to steer
    # wz); MuJoCo's solver applies the restraint from internal joint state. 0 = disabled.
    heading_k: float = 0.0   # yaw spring stiffness (N*m/rad)
    heading_d: float = 0.0   # yaw damper (N*m*s/rad)
    # Local terrain generation used when exported IsaacLab assets are not present.
    generate_terrain: bool = False
    regenerate_terrain: bool = False
    generated_terrain_dir: Optional[Path] = None
    generated_terrain_num_cols: int = 4
    generated_terrain_resolution: float = 0.1
    generated_terrain_seed: int = 0


def _z1_config() -> RobotConfig:
    # kp/kd/tau/default in DreameEnv.URDF_JOINT_NAMES order (L-leg, R-leg, waist, L-arm, R-arm).
    default_dof_pos = np.array([
        -0.35, 0.0, 0.0, 0.7, -0.35, 0.0,   # left leg
        -0.35, 0.0, 0.0, 0.7, -0.35, 0.0,   # right leg
        0.0,                                 # waist_yaw
        0.2, 0.15, 0.0, 1.0, 0.0,           # left arm
        0.2, -0.15, 0.0, 1.0, 0.0,          # right arm
    ], dtype=np.float64)
    kp = np.array([
        100, 100, 100, 150, 60, 60,
        100, 100, 100, 150, 60, 60,
        120,
        40, 40, 40, 40, 40,
        40, 40, 40, 40, 40,
    ], dtype=np.float64)
    kd = np.array([
        4.0, 4.0, 4.0, 5.0, 3.0, 3.0,
        4.0, 4.0, 4.0, 5.0, 3.0, 3.0,
        4.0,
        4.0, 4.0, 4.0, 4.0, 4.0,
        4.0, 4.0, 4.0, 4.0, 4.0,
    ], dtype=np.float64)
    tau_limit = np.array([
        120, 120, 120, 120, 50, 50,
        120, 120, 120, 120, 50, 50,
        120,
        50, 50, 50, 50, 50,
        50, 50, 50, 50, 50,
    ], dtype=np.float64)
    return RobotConfig(
        name="z1", model_path=DEFAULT_Z1_XML, policy_joints=Z1_23DOF_POLICY_JOINTS,
        default_dof_pos=default_dof_pos, kp=kp, kd=kd, tau_limit=tau_limit,
        base_z=0.72, gyro_sensor="angular-velocity",
    )


def _z2_config() -> RobotConfig:
    # PD/default keyed by joint name (from host_z2_mujoco.py HOME_JOINT_POS / KP / KD / TAU_LIMIT),
    # expanded into Z2_URDF_JOINT_NAMES (policy) order.
    home = {
        "left_hip_pitch_joint": -0.3, "left_hip_roll_joint": 0.0, "left_hip_yaw_joint": 0.0,
        "left_knee_joint": 0.65, "left_ankle_pitch_joint": -0.3, "left_ankle_roll_joint": 0.0,
        "right_hip_pitch_joint": -0.3, "right_hip_roll_joint": 0.0, "right_hip_yaw_joint": 0.0,
        "right_knee_joint": 0.65, "right_ankle_pitch_joint": -0.3, "right_ankle_roll_joint": 0.0,
        "waist_yaw_joint": 0.0, "waist_roll_joint": 0.0, "waist_pitch_joint": 0.0,
        "head_pitch_joint": 0.0, "head_yaw_joint": 0.0,
        "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.15, "left_shoulder_yaw_joint": 0.0,
        "left_elbow_joint": 1.0, "left_wrist_roll_joint": 0.0, "left_wrist_pitch_joint": 0.0, "left_wrist_yaw_joint": 0.0,
        "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.15, "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": 1.0, "right_wrist_roll_joint": 0.0, "right_wrist_pitch_joint": 0.0, "right_wrist_yaw_joint": 0.0,
    }
    kp_map = {**{n: 120.0 for n in (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint")},
        "left_knee_joint": 160.0, "right_knee_joint": 160.0,
        "left_ankle_pitch_joint": 80.0, "right_ankle_pitch_joint": 80.0,
        "left_ankle_roll_joint": 50.0, "right_ankle_roll_joint": 50.0,
        "waist_yaw_joint": 100.0, "waist_roll_joint": 70.0, "waist_pitch_joint": 70.0,
        "head_pitch_joint": 20.0, "head_yaw_joint": 20.0}
    kd_map = {**{n: 8.0 for n in (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint")},
        "left_knee_joint": 10.0, "right_knee_joint": 10.0,
        "left_ankle_pitch_joint": 6.0, "right_ankle_pitch_joint": 6.0,
        "left_ankle_roll_joint": 4.0, "right_ankle_roll_joint": 4.0,
        "waist_yaw_joint": 6.0, "waist_roll_joint": 5.0, "waist_pitch_joint": 5.0,
        "head_pitch_joint": 1.5, "head_yaw_joint": 1.5}
    tau_map = {**{n: 100.0 for n in (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint")},
        "left_knee_joint": 120.0, "right_knee_joint": 120.0,
        "left_ankle_pitch_joint": 80.0, "right_ankle_pitch_joint": 80.0,
        "left_ankle_roll_joint": 20.0, "right_ankle_roll_joint": 20.0,
        "waist_yaw_joint": 100.0, "waist_roll_joint": 50.0, "waist_pitch_joint": 50.0,
        "head_pitch_joint": 17.5, "head_yaw_joint": 17.5}
    arm_kp, arm_kd, arm_tau = 45.0, 4.0, 50.0
    wrist_kp, wrist_kd, wrist_tau = 18.0, 1.0, 17.5
    for n in ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
              "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"):
        kp_map[n] = arm_kp; kd_map[n] = arm_kd; tau_map[n] = arm_tau
    for n in ("left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
              "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"):
        kp_map[n] = wrist_kp; kd_map[n] = wrist_kd; tau_map[n] = wrist_tau

    J = Z2_31DOF_POLICY_JOINTS
    return RobotConfig(
        name="z2", model_path=DEFAULT_Z2_XML, policy_joints=J,
        default_dof_pos=np.array([home[n] for n in J], dtype=np.float64),
        kp=np.array([kp_map[n] for n in J], dtype=np.float64),
        kd=np.array([kd_map[n] for n in J], dtype=np.float64),
        tau_limit=np.array([tau_map[n] for n in J], dtype=np.float64),
        base_z=0.706206, gyro_sensor="pelvis_gyro",
        action_scale=0.25, gait_cycle=0.85,
    )


ROBOTS = {"z1": _z1_config, "z2": _z2_config}


# --------------------------------------------------------------------------- #
# Policy loading (JIT or raw rsl_rl checkpoint)
# --------------------------------------------------------------------------- #
def load_policy(path: str) -> Tuple[nn.Module, int, int, str]:
    """Load actor from a JIT export or a raw rsl_rl checkpoint.

    Returns (module, in_dim, out_dim, kind). For raw checkpoints the actor MLP is rebuilt from
    ``model_state_dict["actor.*"]`` (Linear/ELU/.../Linear) and weights are loaded. The vendored
    in-tree ``rsl_rl/`` is put on sys.path so the pickled ``amp_normalizer`` unpickles.
    """
    # 1) try JIT TorchScript first
    try:
        pol = torch.jit.load(path, map_location="cpu")
        pol.eval()
        in_dim, out_dim = _jit_linear_dims(pol)
        if in_dim and out_dim:
            return pol, in_dim, out_dim, "jit"
    except Exception:
        pass  # fall through to raw checkpoint

    # 2) raw rsl_rl checkpoint — needs vendored rsl_rl importable for amp_normalizer unpickle
    for p in (str(REPO_ROOT), str(REPO_ROOT / "rsl_rl")):
        if p not in sys.path:
            sys.path.insert(0, p)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    msd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    pol = _build_actor_mlp(msd)
    pol.eval()
    weight_keys = sorted({int(k.split(".")[1]) for k in msd if k.startswith("actor.") and k.endswith(".weight")})
    in_dim = int(msd[f"actor.{weight_keys[0]}.weight"].shape[1])
    out_dim = int(msd[f"actor.{weight_keys[-1]}.weight"].shape[0])
    return pol, in_dim, out_dim, "raw_rsl_rl"


def _jit_linear_dims(pol: nn.Module) -> Tuple[Optional[int], Optional[int]]:
    in_dim = out_dim = None
    for _, m in pol.named_modules():
        if isinstance(m, nn.Linear):
            if in_dim is None:
                in_dim = int(m.in_features)
            out_dim = int(m.out_features)
    return in_dim, out_dim


def _build_actor_mlp(msd: dict) -> nn.Module:
    """Rebuild Sequential(Linear, ELU, Linear, ELU, ..., Linear) from actor.* weights."""
    idxs = sorted({int(k.split(".")[1]) for k in msd if k.startswith("actor.") and k.endswith(".weight")})
    if len(idxs) < 2:
        raise ValueError("actor state_dict has too few layers to reconstruct")
    layers: List[nn.Module] = []
    for i, idx in enumerate(idxs):
        w = msd[f"actor.{idx}.weight"]
        b = msd[f"actor.{idx}.bias"]
        lin = nn.Linear(int(w.shape[1]), int(w.shape[0]))
        with torch.no_grad():
            lin.weight.copy_(w)
            lin.bias.copy_(b)
        layers.append(lin)
        if i < len(idxs) - 1:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def infer_contract(in_dim: int, out_dim: int, history: int) -> Tuple[int, int]:
    """Return (num_action, frame_dim) from the actor dims + history length."""
    if in_dim % history != 0:
        raise ValueError(f"actor input {in_dim} not divisible by history {history}")
    frame_dim = in_dim // history
    # frame = ang_vel(3)+grav(3)+cmd(3)+jp(N)+jv(N)+act(N)+sin(2)+cos(2)+phase_ratio(2) = 15 + 3N
    if (frame_dim - 15) % 3 != 0:
        raise ValueError(f"frame_dim {frame_dim} inconsistent with [3+3+3+N+N+N+2+2+2] layout")
    n_inferred = (frame_dim - 15) // 3
    if n_inferred != out_dim:
        raise ValueError(f"joint count from obs ({n_inferred}) != actor output ({out_dim})")
    return out_dim, frame_dim


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
class MujocoAmpRunner:
    def __init__(self, cfg: RobotConfig, policy_path: str, model_path: Optional[str] = None,
                 terrain: str = "plane", terrain_level: int = 5,
                 terrain_mesh: Optional[str] = None, terrain_assets: Optional[str] = None):
        self.cfg = cfg
        self.policy_path = policy_path
        self.model_path = str(model_path or cfg.model_path)
        self.terrain = terrain
        self.terrain_level = terrain_level
        self.terrain_mesh = terrain_mesh
        self.terrain_assets = terrain_assets
        self._terrain_data = None
        self._terrain_hfd_path = None
        self._last_clearance_report_step = None

        self.policy, in_dim, out_dim, self.policy_kind = load_policy(policy_path)
        self.num_action, self.frame_dim = infer_contract(in_dim, out_dim, cfg.history)
        self.actor_in_dim = in_dim
        self._validate_robot_config()

        self.model, self.spawn_pos = self._load_model_with_terrain()
        self.model.opt.timestep = self.cfg.dt
        self.data = mujoco.MjData(self.model)
        self._build_joint_maps()

        self.dt_control = self.cfg.decimation * self.cfg.dt  # policy Hz period
        self.action = np.zeros(self.num_action, dtype=np.float64)
        self.command_vel = np.array(self.cfg.command_init, dtype=np.float64)
        self.paused = False
        self.episode_step = 0
        self.gait_phase = np.zeros(2)
        self.phase_ratio = np.array(self.cfg.gait_air_ratio, dtype=np.float64)
        self.phase_offset = np.array(self.cfg.gait_phase_offset, dtype=np.float64)
        self.obs_history = np.zeros(self.actor_in_dim, dtype=np.float32)

        # reset to default pose
        self.data.qvel[:] = 0.0
        self.data.qpos[7:] = 0.0
        self.data.qpos[self._qpos_addr_policy] = self.cfg.default_dof_pos
        # base position (xy + z) from terrain spawn + upright orientation (wxyz); explicit so init == reset
        self.data.qpos[0:3] = self.spawn_pos
        self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(self.model, self.data)
        self._report_terrain_clearance()
        self._heading_yaw0 = self._base_yaw()

    # ----- terrain loading ----- #
    def _gravel_assets_dir(self) -> Path:
        if self.terrain_assets:
            return Path(self.terrain_assets)
        if self.cfg.generate_terrain:
            return Path(self.cfg.generated_terrain_dir or DEFAULT_GENERATED_TERRAIN_DIR)
        cands = [
            REPO_ROOT / "checkpoints" / "walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err" / "terrain",
            REPO_ROOT / "legged_lab" / "assets" / "terrains" / "gravel",
        ]
        for c in cands:
            if c.is_dir():
                return c
        return cands[0]

    @staticmethod
    def _sample_hfield_height(hfd_path: Path, data: dict, x: float, y: float) -> float:
        """Return MuJoCo-world hfield surface z at (x, y) for assets from export_terrain.py."""
        with hfd_path.open("rb") as f:
            nrow_file, ncol_file = struct.unpack("<ii", f.read(8))
            height = np.frombuffer(f.read(), dtype=np.float32)

        nrow = int(data["hfield_nrow"])
        ncol = int(data["hfield_ncol"])
        if (nrow_file, ncol_file) != (nrow, ncol):
            raise ValueError(
                f"hfield shape mismatch: file has {(nrow_file, ncol_file)}, metadata has {(nrow, ncol)}"
            )
        if height.size != nrow * ncol:
            raise ValueError(f"hfield data size mismatch: got {height.size}, expected {nrow * ncol}")
        height = height.reshape(nrow, ncol)

        hx, hy, hmax, _ = [float(v) for v in data["hfield_size"]]
        gx, gy, gz = [float(v) for v in data.get("hfield_geom_pos", [0.0, 0.0, 0.0])]

        col = (x - (gx - hx)) / (2.0 * hx) * (ncol - 1)
        row = (y - (gy - hy)) / (2.0 * hy) * (nrow - 1)
        col = float(np.clip(col, 0.0, ncol - 1))
        row = float(np.clip(row, 0.0, nrow - 1))

        c0 = int(np.floor(col))
        r0 = int(np.floor(row))
        c1 = min(c0 + 1, ncol - 1)
        r1 = min(r0 + 1, nrow - 1)
        dc = col - c0
        dr = row - r0
        h00 = float(height[r0, c0])
        h01 = float(height[r0, c1])
        h10 = float(height[r1, c0])
        h11 = float(height[r1, c1])
        h0 = (1.0 - dc) * h00 + dc * h01
        h1 = (1.0 - dc) * h10 + dc * h11
        return gz + ((1.0 - dr) * h0 + dr * h1) * hmax

    def _load_gravel_terrain(self) -> Tuple[Path, np.ndarray]:
        """Inject the gravel heightfield (``.hfd``) as a MuJoCo ``<geom type="hfield">``, remove
        the flat floor, and return ``(temp_xml_path, spawn_pos)`` for ``self.terrain_level``.

        A heightfield is used (rather than the trimesh) because MuJoCo's box-vs-hfield contact is a
        stable patch (like a plane), whereas box-vs-mesh yields wobbly single-point contacts that
        the policy cannot balance on. The temp XML is written next to the robot MJCF so
        ``<compiler meshdir=...>`` still resolves the robot's own meshes; the .hfd is referenced by
        absolute path.
        """
        d = self._gravel_assets_dir()
        if self.cfg.generate_terrain:
            generate_mjlab_terrain_assets(
                d,
                num_cols=int(self.cfg.generated_terrain_num_cols),
                resolution=float(self.cfg.generated_terrain_resolution),
                seed=int(self.cfg.generated_terrain_seed),
                overwrite=bool(self.cfg.regenerate_terrain),
            )
        j = d / "gravel_origins.json"
        if not j.is_file():
            raise FileNotFoundError(
                f"gravel_origins.json not found in {d}. Generate assets with:\n"
                "  python legged_lab/scripts/export_terrain.py --headless --device cuda:4 "
                "--out-dir <dir> --cfg gravel\nor pass --generate-terrain to create local MJLab-style assets.")
        data = json.loads(j.read_text())
        levels = data.get("levels", {})
        key = str(self.terrain_level)
        synthetic_note = ""
        if key not in levels:
            level_ids = sorted(int(k) for k in levels)
            max_level = max(level_ids)
            if self.terrain_level <= max_level or max_level <= 0:
                raise ValueError(f"--terrain-level {self.terrain_level} not in {level_ids}")

            # Test-only extrapolation: align synthetic levels with the known-good level 5 view/spawn,
            # and only scale the heightfield vertically. This keeps interactive camera controls sane.
            scale = float(self.terrain_level) / float(max_level)
            data = dict(data)
            data["hfield_size"] = list(data["hfield_size"])
            data["hfield_size"][2] = float(data["hfield_size"][2]) * scale
            key = "5" if "5" in levels else str(max_level)
            synthetic_note = f" | synthetic_level={self.terrain_level} aligned_to={key} height_scale={scale:.3f}"

        hfd_path = (Path(self.terrain_mesh) if (self.terrain_mesh and Path(self.terrain_mesh).is_file())
                    else d / data["hfield_hfd"])
        if not hfd_path.is_file():
            raise FileNotFoundError(f"gravel heightfield .hfd not found: {hfd_path}")
        self._terrain_data = data
        self._terrain_hfd_path = hfd_path
        nrow = int(data["hfield_nrow"])
        ncol = int(data["hfield_ncol"])
        sz = data["hfield_size"]  # [hx, hy, hmax, res]
        gpos = data.get("hfield_geom_pos", [0.0, 0.0, 0.0])
        abs_hfd = str(hfd_path.resolve()).replace("\\", "/")

        xml_text = Path(self.model_path).read_text(encoding="utf-8")

        # 1) inject the <hfield> asset
        hfield_asset = (
            f'    <hfield name="gravel" nrow="{nrow}" ncol="{ncol}" '
            f'size="{sz[0]:.4f} {sz[1]:.4f} {sz[2]:.4f} {sz[3]:.4f}" file="{abs_hfd}"/>')
        if "<asset>" not in xml_text:
            raise RuntimeError("robot MJCF has no <asset> block to inject the hfield into")
        xml_text = xml_text.replace("<asset>", "<asset>\n" + hfield_asset, 1)

        # 2) remove the flat floor + add the heightfield geom at the recorded center
        xml_text, n = re.subn(r'<geom\s+name="floor"[^>]*/>', "", xml_text)
        if n == 0:
            print('[sim2sim] WARNING: no <geom name="floor"> to remove.')
        geom = (f'    <geom name="gravel_floor" type="hfield" hfield="gravel" '
                f'pos="{gpos[0]:.4f} {gpos[1]:.4f} {gpos[2]:.4f}" '
                f'friction="1.2 0.02 0.001" rgba="0.55 0.5 0.45 1"/>')
        if "<worldbody>" not in xml_text:
            raise RuntimeError("robot MJCF has no <worldbody>")
        xml_text = xml_text.replace("<worldbody>", "<worldbody>\n" + geom, 1)

        o = levels[key]
        tmp_xml = Path(self.model_path).with_name("_sim2sim_gravel.xml")
        tmp_xml.write_text(xml_text, encoding="utf-8")
        terrain_z = self._sample_hfield_height(hfd_path, data, float(o["x"]), float(o["y"]))
        spawn = np.array([o["x"], o["y"], terrain_z + self.cfg.base_z], dtype=np.float64)
        print(f"[sim2sim] terrain=gravel level={self.terrain_level} | hfield {nrow}x{ncol} "
              f"| spawn=({o['x']:.2f}, {o['y']:.2f}, {terrain_z:.3f}) "
              f"| origin_z={o['z']:.3f}{synthetic_note}")
        return tmp_xml, spawn

    def _terrain_height_at(self, x: float, y: float) -> float:
        if self._terrain_data is None or self._terrain_hfd_path is None:
            return 0.0
        return self._sample_hfield_height(self._terrain_hfd_path, self._terrain_data, x, y)

    def _load_model_with_terrain(self) -> Tuple["mujoco.MjModel", np.ndarray]:
        """Load the robot MJCF; for gravel, swap the flat floor for the exported gravel mesh set.

        Returns ``(model, spawn_pos)``: ``[0, 0, base_z]`` for a flat plane, or the terrain-origin
        xy with ``z = origin_z + base_z`` for the chosen gravel level.
        """
        if self.terrain == "plane":
            model = mujoco.MjModel.from_xml_path(self.model_path)
            return model, np.array([0.0, 0.0, self.cfg.base_z], dtype=np.float64)
        if self.terrain != "gravel":
            raise ValueError(f"unknown terrain '{self.terrain}'; use 'plane' or 'gravel'")
        tmp_xml, spawn = self._load_gravel_terrain()
        try:
            model = mujoco.MjModel.from_xml_path(str(tmp_xml))
        except Exception:
            tmp_xml.unlink(missing_ok=True)
            raise
        return model, spawn

    def _reset_sim_state(self, clear_command: bool = True, reset_step: bool = True) -> None:
        """Reset to the **initial standing pose** + zero velocity, and clear policy buffers.

        Always restores: upright base orientation (identity quaternion), base at the
        origin at ``base_z``, policy joints at ``default_dof_pos``, zero ``qvel`` -- so a
        reset (manual ``R`` or auto-fall-reset) returns the robot to a clean stand even
        after a fall. ``clear_command`` zeros the velocity command (default -> stand at
        0 0 0). ``reset_step=False`` keeps the run's step counter so the overall
        ``--duration`` still progresses (used by auto-fall-reset).
        """
        if clear_command:
            self.command_vel[:] = 0.0
        self.paused = False
        self.action[:] = 0.0
        if reset_step:
            self.episode_step = 0
        self.gait_phase[:] = 0.0
        self.phase_ratio = np.array(self.cfg.gait_air_ratio, dtype=np.float64)
        self.phase_offset = np.array(self.cfg.gait_phase_offset, dtype=np.float64)
        self.obs_history[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[7:] = 0.0
        self.data.qpos[self._qpos_addr_policy] = self.cfg.default_dof_pos
        self.data.qpos[0:3] = self.spawn_pos
        self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)  # upright orientation (wxyz)
        mujoco.mj_forward(self.model, self.data)
        self._report_terrain_clearance()

    def _is_fallen(self) -> bool:
        """Fall detection: pelvis below 60% of base height, or non-finite state."""
        if not np.isfinite(self.data.qpos).all():
            return True
        return self._pelvis_z() < self.cfg.base_z * 0.6

    # ----- setup helpers ----- #
    def _validate_robot_config(self) -> None:
        n = self.num_action
        for arr_name in ("default_dof_pos", "kp", "kd", "tau_limit"):
            arr = getattr(self.cfg, arr_name)
            if len(arr) != n:
                raise ValueError(f"RobotConfig.{arr_name} len {len(arr)} != num_action {n}")
        if len(self.cfg.policy_joints) != n:
            raise ValueError(f"policy_joints len {len(self.cfg.policy_joints)} != num_action {n}")

    def _build_joint_maps(self) -> None:
        """Name-driven mapping: policy-order index -> (actuator_id, qpos_addr, dof_addr)."""
        # actuator -> joint name (transmission type enum is mjtTrn, NOT mjtObj)
        actuator_joint_names: List[Optional[str]] = []
        for i in range(self.model.nu):
            trnid = int(self.model.actuator_trnid[i, 0])
            trntype = int(self.model.actuator_trntype[i])
            jname = None
            if trntype == int(mujoco.mjtTrn.mjTRN_JOINT) and trnid >= 0:
                jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, trnid)
            actuator_joint_names.append(jname)
        joint_to_actuator = {jn: i for i, jn in enumerate(actuator_joint_names) if jn is not None}
        # joint name -> qpos/dof addr
        joint_to_qpos, joint_to_dof = {}, {}
        for jid in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if self.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            joint_to_qpos[name] = int(self.model.jnt_qposadr[jid])
            joint_to_dof[name] = int(self.model.jnt_dofadr[jid])

        missing = [j for j in self.cfg.policy_joints if j not in joint_to_qpos]
        if missing:
            raise ValueError(f"MuJoCo model missing joints: {missing}")
        missing_act = [j for j in self.cfg.policy_joints if j not in joint_to_actuator]
        if missing_act:
            raise ValueError(f"MuJoCo model has no actuator for joints: {missing_act}")

        self._qpos_addr_policy = np.array([joint_to_qpos[j] for j in self.cfg.policy_joints], dtype=np.int32)
        self._dof_addr_policy = np.array([joint_to_dof[j] for j in self.cfg.policy_joints], dtype=np.int32)
        self._actuator_id_policy = np.array([joint_to_actuator[j] for j in self.cfg.policy_joints], dtype=np.int32)

        # IMU: gyro sensor (body-frame). Fallback to None (derive from qvel).
        self._gyro_sid = None
        if self.cfg.gyro_sensor:
            try:
                self._gyro_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, self.cfg.gyro_sensor)
            except Exception:
                self._gyro_sid = None
        # pelvis free-joint dof base (first 6 qvel of the free joint)
        self._free_dof_base = None
        for jid in range(self.model.njnt):
            if self.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                self._free_dof_base = int(self.model.jnt_dofadr[jid])
                break

    # ----- observation ----- #
    def _read_imu(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (ang_vel_body(3), projected_gravity_body(3))."""
        quat_wxyz = np.array(self.data.qpos[3:7], dtype=np.float64)
        # normalize
        q = quat_wxyz / (np.linalg.norm(quat_wxyz) + 1e-12)
        R = _quat_to_rotmat(q)  # world<-body
        grav_world = np.array([0.0, 0.0, -1.0])
        projected_gravity_b = R.T @ grav_world
        if self._gyro_sid is not None and self._gyro_sid >= 0:
            adr = int(self.model.sensor_adr[self._gyro_sid])
            ang_vel_b = np.array(self.data.sensordata[adr:adr + 3], dtype=np.float64)
        elif self._free_dof_base is not None:
            # qvel[3:6] of the free joint is angular velocity in world frame -> rotate to body
            w_world = np.array(self.data.qvel[self._free_dof_base + 3:self._free_dof_base + 6], dtype=np.float64)
            ang_vel_b = R.T @ w_world
        else:
            ang_vel_b = np.zeros(3)
        return ang_vel_b, projected_gravity_b

    def get_obs(self) -> np.ndarray:
        ang_vel_b, projected_gravity_b = self._read_imu()
        q_policy = self.data.qpos[self._qpos_addr_policy]
        qd_policy = self.data.qvel[self._dof_addr_policy]
        joint_pos_rel = q_policy - self.cfg.default_dof_pos
        joint_vel = qd_policy
        frame = np.concatenate([
            ang_vel_b,                                   # 3
            projected_gravity_b,                         # 3
            self.command_vel,                            # 3
            joint_pos_rel,                               # N
            joint_vel,                                   # N
            np.clip(self.action, -self.cfg.clip_action, self.cfg.clip_action),  # N
            np.sin(2 * np.pi * self.gait_phase),         # 2
            np.cos(2 * np.pi * self.gait_phase),         # 2
            self.phase_ratio,                            # 2
        ]).astype(np.float32)
        if frame.shape[0] != self.frame_dim:
            raise ValueError(f"frame {frame.shape[0]} != expected {self.frame_dim}")
        # roll history (newest at the end)
        self.obs_history = np.roll(self.obs_history, shift=-self.frame_dim)
        self.obs_history[-self.frame_dim:] = frame
        return np.clip(self.obs_history, -self.cfg.clip_obs, self.cfg.clip_obs)

    # ----- control ----- #
    def _step_control(self) -> None:
        q_des = self.action * self.cfg.action_scale + self.cfg.default_dof_pos  # policy order
        q_policy = self.data.qpos[self._qpos_addr_policy]
        qd_policy = self.data.qvel[self._dof_addr_policy]
        tau = self.cfg.kp * (q_des - q_policy) - self.cfg.kd * qd_policy
        tau = np.clip(tau, -self.cfg.tau_limit, self.cfg.tau_limit)
        self.data.ctrl[self._actuator_id_policy] = tau

    def _update_gait(self) -> None:
        t = self.episode_step * self.dt_control / self.cfg.gait_cycle
        self.gait_phase[0] = (t + self.phase_offset[0]) % 1.0
        self.gait_phase[1] = (t + self.phase_offset[1]) % 1.0

    def _pelvis_z(self) -> float:
        # pelvis free-joint qpos z
        for jid in range(self.model.njnt):
            if self.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                return float(self.data.qpos[int(self.model.jnt_qposadr[jid]) + 2])
        return float(self.data.qpos[2])

    def _base_position(self) -> np.ndarray:
        if self.model.nq >= 3:
            return np.array(self.data.qpos[0:3], dtype=np.float64)
        return np.array([0.0, 0.0, self._pelvis_z()], dtype=np.float64)

    def _measured_velocity(self) -> np.ndarray:
        if self._free_dof_base is None:
            return np.zeros(3, dtype=np.float64)
        vx_vy = np.array(self.data.qvel[self._free_dof_base:self._free_dof_base + 2], dtype=np.float64)
        wz = float(self.data.qvel[self._free_dof_base + 5])
        return np.array([vx_vy[0], vx_vy[1], wz], dtype=np.float64)

    def _base_yaw(self) -> float:
        if self.model.nq < 7:
            return 0.0
        return _quat_yaw(np.array(self.data.qpos[3:7], dtype=np.float64))

    def _foot_box_clearances(self) -> list[tuple[str, float]]:
        """Return min foot collision-box corner clearance over the gravel heightfield."""
        if self.terrain != "gravel":
            return []
        foot_bodies = {"left_ankle_roll_link", "right_ankle_roll_link"}
        clearances: list[tuple[str, float]] = []
        for gid in range(self.model.ngeom):
            if self.model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            body_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])
            )
            if body_name not in foot_bodies:
                continue
            if int(self.model.geom_contype[gid]) == 0 and int(self.model.geom_conaffinity[gid]) == 0:
                continue
            center = np.array(self.data.geom_xpos[gid], dtype=np.float64)
            mat = np.array(self.data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
            size = np.array(self.model.geom_size[gid], dtype=np.float64)
            min_clearance = float("inf")
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        corner = center + mat @ (size * np.array([sx, sy, sz], dtype=np.float64))
                        terrain_z = self._terrain_height_at(float(corner[0]), float(corner[1]))
                        min_clearance = min(min_clearance, float(corner[2] - terrain_z))
            clearances.append((body_name, min_clearance))
        return clearances

    def _report_terrain_clearance(self) -> None:
        if self.terrain != "gravel":
            return
        if self._last_clearance_report_step == self.episode_step:
            return
        self._last_clearance_report_step = self.episode_step
        clearances = self._foot_box_clearances()
        if not clearances:
            print("[sim2sim] terrain clearance: no foot collision boxes found")
            return
        min_clearance = min(value for _, value in clearances)
        status = "OK" if min_clearance >= -1e-3 else "SINKING"
        msg = ", ".join(f"{name}={value:+.3f}m" for name, value in clearances)
        print(f"[sim2sim] terrain clearance {status}: {msg}")

    def _heading_error(self) -> float:
        return _wrap_pi(self._base_yaw() - self._heading_yaw0)

    def _apply_heading_anchor(self) -> None:
        if self._free_dof_base is None or (self.cfg.heading_k == 0.0 and self.cfg.heading_d == 0.0):
            return
        yaw_err = self._heading_error()
        yaw_rate = float(self.data.qvel[self._free_dof_base + 5])
        self.data.qfrc_applied[self._free_dof_base + 5] = -self.cfg.heading_k * yaw_err - self.cfg.heading_d * yaw_rate

    def _make_follow_camera(self) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, cam)
        cam.distance = 3.8
        cam.elevation = -18.0
        cam.azimuth = 120.0
        self._update_follow_camera(cam)
        return cam

    def _update_follow_camera(self, cam: mujoco.MjvCamera) -> None:
        base = self._base_position()
        cam.lookat[:] = np.array([base[0], base[1], base[2] + 0.15], dtype=np.float64)

    def _save_headless_video(self, frames: list[np.ndarray], path: str, fps: float) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if _save_with_imageio(frames, path, fps) or _save_with_cv2(frames, path, fps):
            return
        raise RuntimeError("failed to write MP4; install imageio[ffmpeg] or opencv-python")

    # ----- main loop ----- #
    def run(self, duration: float, headless: bool, smoke_steps: int = 0,
            command: Optional[Sequence[float]] = None, headless_video: Optional[str] = None,
            video_fps: float = 50.0, video_width: int = 640, video_height: int = 368,
            auto_reset: bool = False, keep_cmd_on_fall: bool = False,
            zero_command_after: Optional[float] = None) -> dict:
        self.auto_reset = auto_reset
        self.keep_cmd_on_fall = keep_cmd_on_fall
        self._resets = 0
        zero_command_triggered = False
        if command is not None:
            self.command_vel = np.array(command, dtype=np.float64)
            self._clamp_command()
        viewer = None
        renderer = None
        render_camera = None
        video_frames: list[np.ndarray] = []
        if headless_video:
            headless = True
            renderer = mujoco.Renderer(self.model, height=int(video_height), width=int(video_width))
            render_camera = self._make_follow_camera()
        if not headless:
            viewer = self._launch_interactive_viewer()  # official mujoco.viewer (focused-window keys)

        max_steps = smoke_steps if smoke_steps > 0 else max(1, int(duration / self.dt_control))
        t0 = time.perf_counter()
        min_z = float("inf")
        start_pos = self._base_position()
        while self.episode_step < max_steps:
            sim_t = self.episode_step * self.dt_control
            if (
                zero_command_after is not None
                and not zero_command_triggered
                and sim_t >= float(zero_command_after)
            ):
                self.command_vel[:] = 0.0
                self._clamp_command()
                zero_command_triggered = True
                print(f"\n[sim2sim] zero-command-after triggered at t={sim_t:.3f}s; cmd set to 0 0 0")
            if viewer is not None and self.paused:
                if not viewer.is_running():
                    print("\n[sim2sim] viewer window closed - exiting.")
                    break
                viewer.set_texts(self._overlay_texts())
                viewer.sync()
                time.sleep(self.dt_control)
                continue
            self.obs_history = self.get_obs()
            with torch.no_grad():
                act = self.policy(torch.tensor(self.obs_history, dtype=torch.float32).unsqueeze(0))
            self.action = act.detach().numpy().ravel()[:self.num_action]
            self.action = np.clip(self.action, -self.cfg.clip_action, self.cfg.clip_action)
            for _ in range(self.cfg.decimation):
                self.data.qfrc_applied[:] = 0.0
                self._step_control()
                self._apply_heading_anchor()
                mujoco.mj_step(self.model, self.data)
            if viewer is not None:
                if not viewer.is_running():
                    print("\n[sim2sim] viewer window closed — exiting.")
                    break
                viewer.set_texts(self._overlay_texts())
                viewer.sync()
            if renderer is not None and render_camera is not None:
                self._update_follow_camera(render_camera)
                renderer.update_scene(self.data, camera=render_camera)
                video_frames.append(np.ascontiguousarray(renderer.render()))
            self.episode_step += 1
            self._update_gait()
            min_z = min(min_z, self._pelvis_z())
            if self.auto_reset and self._is_fallen():
                self._resets += 1
                self._reset_sim_state(clear_command=not self.keep_cmd_on_fall, reset_step=False)
                continue
            if not np.isfinite(self.data.qpos).all():
                break
        elapsed = time.perf_counter() - t0
        if viewer is not None:
            viewer.close()
        if renderer is not None:
            renderer.close()
        if headless_video and video_frames:
            self._save_headless_video(video_frames, headless_video, float(video_fps))

        finite = bool(np.isfinite(self.data.qpos).all())
        final_z = self._pelvis_z()
        final_pos = self._base_position()
        sim_time = max(self.episode_step * self.dt_control, 1e-9)
        displacement = final_pos - start_pos
        avg_vel = displacement / sim_time
        fell = (self._resets > 0) or (final_z < (self.cfg.base_z * 0.6))
        result = {
            "robot": self.cfg.name, "policy_kind": self.policy_kind, "steps": self.episode_step,
            "resets": self._resets,
            "actor_in_dim": self.actor_in_dim, "num_action": self.num_action, "frame_dim": self.frame_dim,
            "elapsed_s": round(elapsed, 3), "final_pelvis_z": round(final_z, 4),
            "min_pelvis_z": round(min_z, 4), "finite_qpos": finite, "fell": fell,
            "sim_time_s": round(sim_time, 3),
            "base_start_xyz": [round(float(v), 4) for v in start_pos],
            "base_final_xyz": [round(float(v), 4) for v in final_pos],
            "base_displacement_xyz": [round(float(v), 4) for v in displacement],
            "avg_base_velocity_xyz": [round(float(v), 4) for v in avg_vel],
            "command": list(self.command_vel),
            "heading_k": float(self.cfg.heading_k),
            "heading_d": float(self.cfg.heading_d),
            "heading_error_rad": round(float(self._heading_error()), 4),
        }
        if headless_video:
            result["headless_video"] = headless_video
            result["video_frames"] = len(video_frames)
            result["video_fps"] = float(video_fps)
        if zero_command_after is not None:
            result["zero_command_after_s"] = float(zero_command_after)
            result["zero_command_triggered"] = bool(zero_command_triggered)
        if smoke_steps > 0:
            result["pass"] = bool(finite)
        return result

    def _fmt_cmd(self) -> str:
        return f"cmd: vx={self.command_vel[0]:+.2f} vy={self.command_vel[1]:+.2f} wz={self.command_vel[2]:+.2f}"

    def _fmt_measured_velocity(self) -> str:
        vel = self._measured_velocity()
        status = "PAUSED" if self.paused else "RUN"
        lock = f" yaw={self._heading_error():+.2f}" if self.cfg.heading_k != 0.0 or self.cfg.heading_d != 0.0 else ""
        return f"meas: vx={vel[0]:+.2f} vy={vel[1]:+.2f} wz={vel[2]:+.2f}{lock} [{status}]"

    def _clamp_command(self) -> None:
        if self.cfg.command_ranges is None:
            return
        for i, (lo, hi) in enumerate(self.cfg.command_ranges):
            self.command_vel[i] = float(np.clip(self.command_vel[i], float(lo), float(hi)))

    def set_command_ranges(
        self,
        ranges: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]],
    ) -> None:
        self.cfg.command_ranges = ranges
        self._clamp_command()

    def _overlay_texts(self) -> list:
        # On-screen overlay via the official viewer's set_texts: (font, gridpos, text1, text2)
        return [
            (0, mujoco.mjtGridPos.mjGRID_TOPLEFT, self._fmt_cmd(), self._fmt_measured_velocity()),
            (0, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "I/K vx  J/L vy  U/O wz", "X stop  R restart  Space pause"),
        ]

    def _build_keymap(self) -> dict:
        import glfw  # mujoco.viewer already depends on glfw
        D = 0.2
        km: dict = {}
        km.update({glfw.KEY_I: (0, +D)})
        km.update({glfw.KEY_K: (0, -D)})
        km.update({glfw.KEY_J: (1, -D)})
        km.update({glfw.KEY_L: (1, +D)})
        km.update({glfw.KEY_U: (2, -D)})
        km.update({glfw.KEY_O: (2, +D)})
        km.update({glfw.KEY_X: (-1, 0.0)})
        km.update({glfw.KEY_R: (-2, 0.0)})
        km.update({glfw.KEY_SPACE: (-3, 0.0)})
        return km

    def _launch_interactive_viewer(self):
        """Official mujoco.viewer passive handle. Keys arrive via key_callback (GLFW codes,
        captured when the window has focus — no global hook, no NumLock dependence)."""
        import mujoco.viewer as mjviewer
        keymap = self._build_keymap()

        def _on_key(key: int) -> None:
            action = keymap.get(int(key))
            if action is None:
                return
            axis, delta = action
            if axis == -1:  # stop
                self.command_vel[:] = 0.0
            elif axis == -2:  # restart
                self._reset_sim_state(clear_command=True)
            elif axis == -3:  # pause/resume
                self.paused = not self.paused
            else:
                self.command_vel[axis] = self.command_vel[axis] + delta
                self._clamp_command()
            print(f"\r[sim2sim] {self._fmt_cmd()} | {self._fmt_measured_velocity()}                    ",
                  end="", flush=True)

        viewer = mjviewer.launch_passive(
            self.model, self.data, key_callback=_on_key, show_left_ui=False, show_right_ui=False)
        print("[sim2sim] viewer ready - click the window, then keys:")
        print("[sim2sim]   I/K=vx   J/L=vy   U/O=wz   X=stop   R=restart   Space=pause/resume")
        return viewer

    def _setup_keyboard(self) -> None:
        if keyboard is None:
            print("[sim2sim] pynput not installed — keyboard velocity control disabled.")
            return
        print("[sim2sim] keyboard: I/K=vx  J/L=vy  U/O=wz  X=stop  R=restart  Space=pause/resume")

        def on_press(key):
            try:
                c = key.char
                if c in ("i", "I"): self.command_vel[0] += 0.2
                elif c in ("k", "K"): self.command_vel[0] -= 0.2
                elif c in ("j", "J"): self.command_vel[1] -= 0.2
                elif c in ("l", "L"): self.command_vel[1] += 0.2
                elif c in ("u", "U"): self.command_vel[2] -= 0.2
                elif c in ("o", "O"): self.command_vel[2] += 0.2
                elif c in ("x", "X"): self.command_vel[:] = 0.0
                elif c in ("r", "R"): self._reset_sim_state(clear_command=True)
                elif c == " ": self.paused = not self.paused
                else: return
                self._clamp_command()
                print(f"\r[sim2sim] {self._fmt_cmd()} | {self._fmt_measured_velocity()}                    ",
                      end="", flush=True)
            except AttributeError:
                pass  # special keys (Esc, etc.) land here

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.daemon = True  # don't keep the process alive after the loop ends
        self._listener.start()


def _quat_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _quat_yaw(q_wxyz: np.ndarray) -> float:
    q = q_wxyz / (np.linalg.norm(q_wxyz) + 1e-12)
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


# --------------------------------------------------------------------------- #
# Entry helpers used by sim2sim.py / sim2sim_z2.py
# --------------------------------------------------------------------------- #
def latest_checkpoint(search_dir: Path, pattern: str = "*.pt") -> Optional[str]:
    """Newest-mtime .pt under ``search_dir`` (goal C: 'most recently updated')."""
    search_dir = Path(search_dir)
    if not search_dir.is_dir():
        return None
    files = sorted(search_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
    return str(files[-1]) if files else None


COMMAND_PROFILES = {
    "unbounded": None,
    "z2_walk": ((-1.0, 2.5), (-0.7, 0.7), (-1.0, 1.0)),
}


def configure_heading_anchor(cfg: RobotConfig, lock_heading: bool, heading_k: float, heading_d: float) -> None:
    if lock_heading and heading_k == 0.0 and heading_d == 0.0:
        heading_k = 50.0
        heading_d = 6.0
    cfg.heading_k = float(heading_k)
    cfg.heading_d = float(heading_d)


def run(robot: str, policy_path: str, model_path: Optional[str] = None, duration: float = 100.0,
        headless: bool = False, smoke: int = 0, command: Optional[Sequence[float]] = None,
        headless_video: Optional[str] = None, video_fps: float = 50.0,
        video_width: int = 640, video_height: int = 368,
        auto_reset: bool = False, keep_cmd_on_fall: bool = False,
        terrain: str = "plane", terrain_level: int = 5,
        terrain_mesh: Optional[str] = None, terrain_assets: Optional[str] = None,
        lock_heading: bool = False, heading_k: float = 0.0, heading_d: float = 0.0,
        zero_command_after: Optional[float] = None) -> dict:
    if robot not in ROBOTS:
        raise ValueError(f"unknown robot '{robot}'; choose from {list(ROBOTS)}")
    cfg = ROBOTS[robot]()
    configure_heading_anchor(cfg, lock_heading=lock_heading, heading_k=heading_k, heading_d=heading_d)
    runner = MujocoAmpRunner(cfg, policy_path=policy_path, model_path=model_path,
                             terrain=terrain, terrain_level=terrain_level,
                             terrain_mesh=terrain_mesh, terrain_assets=terrain_assets)
    print(f"[sim2sim:{robot}] policy={policy_path} ({runner.policy_kind}) | "
          f"actor_in={runner.actor_in_dim} num_action={runner.num_action} frame={runner.frame_dim} | "
          f"model={runner.model_path}")
    return runner.run(
        duration=duration,
        headless=headless,
        smoke_steps=smoke,
        command=command,
        headless_video=headless_video,
        video_fps=video_fps,
        video_width=video_width,
        video_height=video_height,
        auto_reset=auto_reset,
        keep_cmd_on_fall=keep_cmd_on_fall,
        zero_command_after=zero_command_after,
    )


def run_entry(robot: str, default_policy_dir: Path, description: str) -> None:
    """Shared CLI for the thin per-robot entry scripts (consistent flags/naming)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--policy", default=None,
                        help=f"JIT .pt or raw rsl_rl checkpoint. Default: newest *.pt under {default_policy_dir}")
    parser.add_argument("--model", default=None, help="MuJoCo XML (default: per-robot).")
    parser.add_argument("--duration", type=float, default=100.0, help="Sim duration (s), ignored if --smoke.")
    parser.add_argument("--headless", action="store_true", help="No viewer (use for smoke tests / CI).")
    parser.add_argument("--smoke", type=int, default=0, help="Headless N control-steps; prints PASS/FAIL.")
    parser.add_argument("--command", type=float, nargs=3, default=None, metavar=("VX", "VY", "WZ"),
                        help="Initial velocity command [vx, vy, wz]. Default: stand (0,0,0).")
    parser.add_argument(
        "--command-profile",
        choices=list(COMMAND_PROFILES),
        default="unbounded",
        help="Optional command clamp profile. Default: unbounded sim2sim commands.",
    )
    parser.add_argument("--task", choices=["walk", "run"], default="walk",
                        help="Gait preset (walk=slow/air 0.38, run=fast/air 0.6).")
    parser.add_argument("--headless-video", default=None, help="Optional MP4 output path for headless rendering.")
    parser.add_argument("--video-fps", type=float, default=50.0, help="FPS used when writing --headless-video.")
    parser.add_argument("--video-width", type=int, default=640, help="Video width for --headless-video.")
    parser.add_argument("--video-height", type=int, default=368, help="Video height for --headless-video.")
    parser.add_argument("--auto-reset", action="store_true",
                        help="Auto-reset to the initial standing pose when the robot falls (pelvis < 60%% base_z).")
    parser.add_argument("--keep-cmd-on-fall", action="store_true",
                        help="With --auto-reset, keep the velocity command across a fall-reset (default: clear to 0 0 0).")
    parser.add_argument("--zero-command-after", type=float, default=None, metavar="SECONDS",
                        help="After SECONDS of sim time, set command to 0 0 0 without resetting the robot.")
    parser.add_argument("--terrain", choices=["plane", "gravel"], default="plane",
                        help="Ground to sim2sim on. 'plane' = the robot MJCF's flat floor (default); "
                             "'gravel' = swap the floor for the exported gravel mesh (needs --terrain-assets).")
    parser.add_argument("--terrain-level", type=int, default=5,
                        help="Gravel difficulty level (row 0=easy/flat, 9=hardest). Ignored for --terrain plane.")
    parser.add_argument("--terrain-mesh", default=None,
                        help="Explicit gravel STL path (overrides --terrain-assets search).")
    parser.add_argument("--terrain-assets", default=None,
                        help="Dir containing gravel_terrain.stl + gravel_origins.json "
                             "(default: checkpoints/...seed005.../terrain or legged_lab/assets/terrains/gravel).")
    parser.add_argument("--generate-terrain", action="store_true",
                        help="Generate local MJLab-style gravel.hfd + gravel_origins.json if needed.")
    parser.add_argument("--regenerate-terrain", action="store_true",
                        help="With --generate-terrain, overwrite existing generated terrain assets.")
    parser.add_argument("--generated-terrain-dir", default=None,
                        help=f"Output dir for --generate-terrain (default: {DEFAULT_GENERATED_TERRAIN_DIR}).")
    parser.add_argument("--generated-terrain-num-cols", type=int, default=4,
                        help="Number of terrain columns for --generate-terrain. Default 4.")
    parser.add_argument("--generated-terrain-resolution", type=float, default=0.1,
                        help="Heightfield resolution in meters for --generate-terrain. Default 0.1.")
    parser.add_argument("--generated-terrain-seed", type=int, default=0,
                        help="RNG seed for --generate-terrain. Default 0.")
    parser.add_argument("--lock-heading", action="store_true",
                        help="Enable a sim-only passive yaw spring/damper to hold the initial world heading.")
    parser.add_argument("--heading-k", type=float, default=0.0,
                        help="Yaw spring stiffness for --lock-heading (N*m/rad).")
    parser.add_argument("--heading-d", type=float, default=0.0,
                        help="Yaw damping for --lock-heading (N*m*s/rad).")
    args = parser.parse_args()

    policy = args.policy or latest_checkpoint(default_policy_dir)
    if policy is None:
        print(f"[ERROR] no policy found under {default_policy_dir}; pass --policy PATH", file=sys.stderr)
        sys.exit(1)

    cfg = ROBOTS[robot]()
    if args.task == "run":  # faster gait preset
        cfg.gait_air_ratio = (0.6, 0.6)
        cfg.gait_phase_offset = (0.6, 0.1)
        cfg.gait_cycle = 0.5
    cfg.command_ranges = COMMAND_PROFILES[args.command_profile]
    configure_heading_anchor(cfg, lock_heading=args.lock_heading, heading_k=args.heading_k, heading_d=args.heading_d)
    cfg.generate_terrain = bool(args.generate_terrain)
    cfg.regenerate_terrain = bool(args.regenerate_terrain)
    cfg.generated_terrain_dir = Path(args.generated_terrain_dir) if args.generated_terrain_dir else None
    cfg.generated_terrain_num_cols = int(args.generated_terrain_num_cols)
    cfg.generated_terrain_resolution = float(args.generated_terrain_resolution)
    cfg.generated_terrain_seed = int(args.generated_terrain_seed)
    runner = MujocoAmpRunner(cfg, policy_path=policy, model_path=args.model,
                             terrain=args.terrain, terrain_level=args.terrain_level,
                             terrain_mesh=args.terrain_mesh, terrain_assets=args.terrain_assets)
    print(f"[sim2sim:{robot}] task={args.task} | command_profile={args.command_profile} | "
          f"policy={policy} ({runner.policy_kind}) | "
          f"actor_in={runner.actor_in_dim} num_action={runner.num_action} frame={runner.frame_dim} | "
          f"model={runner.model_path}")
    res = runner.run(
        duration=args.duration,
        headless=args.headless or args.headless_video is not None,
        smoke_steps=args.smoke,
        command=args.command,
        headless_video=args.headless_video,
        video_fps=args.video_fps,
        video_width=args.video_width,
        video_height=args.video_height,
        auto_reset=args.auto_reset,
        keep_cmd_on_fall=args.keep_cmd_on_fall,
        zero_command_after=args.zero_command_after,
    )
    if args.smoke > 0:
        ok = "PASS" if res.get("pass") else "FAIL"
        print(f"[smoke] {ok} | {res}")
    else:
        print(f"[done] {res}")


def main() -> None:
    """Direct invocation: ``python _sim2sim_core.py --robot z1 --policy ... --smoke 100 --headless``."""
    parser = argparse.ArgumentParser(description="Generic AMP policy sim2sim runner (MuJoCo, CPU).")
    parser.add_argument("--robot", required=True, choices=list(ROBOTS))
    parser.add_argument("--policy", required=True, help="JIT .pt or raw rsl_rl checkpoint .pt")
    parser.add_argument("--model", default=None)
    parser.add_argument("--duration", type=float, default=100.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--command", type=float, nargs=3, default=None, metavar=("VX", "VY", "WZ"))
    parser.add_argument("--headless-video", default=None)
    parser.add_argument("--video-fps", type=float, default=50.0)
    parser.add_argument("--video-width", type=int, default=640)
    parser.add_argument("--video-height", type=int, default=368)
    parser.add_argument("--auto-reset", action="store_true",
                        help="Auto-reset to the initial standing pose when the robot falls (pelvis < 60%% base_z).")
    parser.add_argument("--keep-cmd-on-fall", action="store_true",
                        help="With --auto-reset, keep the velocity command across a fall-reset (default: clear to 0 0 0).")
    parser.add_argument("--zero-command-after", type=float, default=None)
    parser.add_argument("--terrain", choices=["plane", "gravel"], default="plane",
                        help="Ground to sim2sim on ('plane' default; 'gravel' swaps the floor for the gravel mesh).")
    parser.add_argument("--terrain-level", type=int, default=5)
    parser.add_argument("--terrain-mesh", default=None)
    parser.add_argument("--terrain-assets", default=None)
    parser.add_argument("--lock-heading", action="store_true")
    parser.add_argument("--heading-k", type=float, default=0.0)
    parser.add_argument("--heading-d", type=float, default=0.0)
    args = parser.parse_args()
    res = run(
        args.robot,
        args.policy,
        args.model,
        args.duration,
        args.headless or args.headless_video is not None,
        args.smoke,
        args.command,
        args.headless_video,
        args.video_fps,
        args.video_width,
        args.video_height,
        args.auto_reset,
        args.keep_cmd_on_fall,
        args.terrain,
        args.terrain_level,
        args.terrain_mesh,
        args.terrain_assets,
        args.lock_heading,
        args.heading_k,
        args.heading_d,
        args.zero_command_after,
    )
    print(f"[{'smoke PASS' if args.smoke>0 and res.get('pass') else 'done'}] {res}")


if __name__ == "__main__":
    main()
