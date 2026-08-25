# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Generic CPU MuJoCo sim2sim runner for the Z1 AMP/legged_lab policies.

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

Usage from the thin entry script (``sim2sim.py``)::

    from legged_lab.scripts.z1._sim2sim_core import ROBOTS, run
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
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from legged_lab.scripts.play_video_recorder import _save_with_cv2, _save_with_imageio
except ModuleNotFoundError:
    def _save_with_cv2(frames, path, fps):
        return False

    def _save_with_imageio(frames, path, fps):
        return False
try:
    from legged_lab.scripts.z1.terrain_generator import generate_mjlab_terrain_assets
except ModuleNotFoundError:
    def generate_mjlab_terrain_assets(*args, **kwargs):
        raise ModuleNotFoundError(
            "legged_lab.scripts.z1.terrain_generator is not included in this bundle; "
            "--generate-terrain is unavailable."
        )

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
# Canonical policy joint order (must match DreameEnv.URDF_JOINT_NAMES)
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

DEFAULT_Z1_XML = REPO_ROOT / "legged_lab" / "assets" / "dreame_lite" / "dreame_z1" / "mjcf" / "MagicBotZ1_23dof_20260325.xml"
DEFAULT_GENERATED_TERRAIN_DIR = REPO_ROOT / "checkpoints" / "sim2sim_terrain" / "mjlab_gravel"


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
    # world-xy offset applied to the spawn point — e.g. park the robot beside a
    # center trampoline instead of over its center hole (solid floor vs the hole).
    spawn_offset_xy: Tuple[float, float] = (0.0, 0.0)
    # gait
    gait_air_ratio: Tuple[float, float] = (0.5, 0.5)
    gait_phase_offset: Tuple[float, float] = (0.38, 0.88)
    gait_cycle: float = 1.0
    low_speed_threshold: float = 0.1
    # closed-loop event-reset gait (mirrors legged_lab seed006d event_reset_gait_env.py).
    # When enabled, each foot's gait_phase snaps to (stance_phase_threshold + reset_eps) on its
    # real touchdown (contact force > contact_threshold), so the beat is anchored to actual
    # landings instead of the drifting open-loop clock. Default off => open-loop unchanged.
    gait_event_reset: bool = False
    stance_phase_threshold: float = 0.5
    reset_eps: float = 0.02
    contact_threshold: float = 5.0
    # Command-adaptive stride period (mirrors legged_lab seed006e/006f adaptive_event_gait_env.py).
    # When enabled, gait_cycle follows cmd speed as clamp(step_len/speed, gait_cycle_min,
    # gait_cycle_max) on a continuous per-step phase clock, so the beat speeds up for fast
    # commands and slows for slow ones. Off => fixed gait_cycle open-loop. Note: the obs
    # contract is unchanged — only the phase-clock algorithm changes.
    gait_cycle_adaptive: bool = False
    step_len: float = 0.6
    gait_cycle_min: float = 0.4
    gait_cycle_max: float = 1.0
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
        # Default keeps the classic flat-floor spawn at the origin; the trampoline
        # entry overrides it so the robot stands beside (not above) the center sheet.
        spawn_offset_xy=(0.0, 0.0),
    )


ROBOTS = {"z1": _z1_config}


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
        self._build_foot_geom_side_map()

        self.dt_control = self.cfg.decimation * self.cfg.dt  # policy Hz period
        self.action = np.zeros(self.num_action, dtype=np.float64)
        self.command_vel = np.array(self.cfg.command_init, dtype=np.float64)
        self.paused = False
        self.camera_follow = False        # M toggles: re-center the interactive viewer on the base each frame
        self.reset_requested = False      # set by the viewer key-callback thread; consumed by the main loop
        self._cmd_requests: list[tuple[int, float]] = []  # (axis, delta) or (-1, 0)=stop, queued by key thread
        self.episode_step = 0
        self.gait_phase = np.zeros(2)
        self.phase_ratio = np.array(self.cfg.gait_air_ratio, dtype=np.float64)
        self.phase_offset = np.array(self.cfg.gait_phase_offset, dtype=np.float64)
        self.obs_history = np.zeros(self.actor_in_dim, dtype=np.float32)
        # closed-loop event-reset gait caches (lazy-init so open-loop runs never touch them)
        self._prev_foot_contact = np.zeros(2, dtype=bool)
        self._gait_event_clock = np.zeros(2, dtype=np.float64)
        # foot-contact measured spontaneous gait (independent of the open/event-reset clock)
        self._meas_prev_contact = np.zeros(2, dtype=bool)
        self._meas_last_touchdown = np.array([-1e9, -1e9], dtype=np.float64)  # sim-time of last accepted touchdown
        self._meas_periods = [deque(maxlen=6), deque(maxlen=6)]  # recent per-foot step periods
        self.measured_gait_cycle: Optional[float] = None  # combined estimate (s); None until enough touchdowns
        self.measured_gait_freq: Optional[float] = None   # 1 / cycle (Hz)
        # command-adaptive continuous phase clock (seed006e/006f); only advanced when adaptive
        self._gait_phase_clock = 0.0
        # live gait readout (used by overlays): the effective stride period this step + mode
        self.current_gait_cycle = float(self.cfg.gait_cycle)
        self.gait_mode = "adaptive" if self.cfg.gait_cycle_adaptive else "static"

        # reset to default pose
        self.data.qvel[:] = 0.0
        self.data.qpos[7:] = 0.0
        self.data.qpos[self._qpos_addr_policy] = self.cfg.default_dof_pos
        # base position (xy + z) from terrain spawn + upright orientation (wxyz); explicit so init == reset
        self.data.qpos[0:3] = self.spawn_pos + np.array([*self.cfg.spawn_offset_xy, 0.0])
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

    @staticmethod
    def _inject_floor_reference_lines(xml_text: str) -> str:
        """Add a visual, non-colliding cross centered on the world-frame origin."""
        lines = (
            '    <geom name="origin_line_x" type="box" pos="0 0 0.002" '
            'size="5.0 0.006 0.002" rgba="0.95 0.15 0.05 1" contype="0" conaffinity="0"/>\n'
            '    <geom name="origin_line_y" type="box" pos="0 0 0.002" '
            'size="0.006 5.0 0.002" rgba="0.15 0.45 0.95 1" contype="0" conaffinity="0"/>\n'
        )
        if "name=\"origin_line_x\"" in xml_text:
            return xml_text
        if "<worldbody>" not in xml_text:
            raise RuntimeError("robot MJCF has no <worldbody>")
        return xml_text.replace("<worldbody>", "<worldbody>\n" + lines, 1)

    def _load_model_with_terrain(self) -> Tuple["mujoco.MjModel", np.ndarray]:
        """Load the robot MJCF; for gravel, swap the flat floor for the exported gravel mesh set.

        Returns ``(model, spawn_pos)``: ``[0, 0, base_z]`` for a flat plane, or the terrain-origin
        xy with ``z = origin_z + base_z`` for the chosen gravel level.
        """
        if self.terrain == "plane":
            xml_text = Path(self.model_path).read_text(encoding="utf-8")
            xml_text = self._inject_floor_reference_lines(xml_text)
            tmp_xml = Path(self.model_path).with_name("_sim2sim_plane.xml")
            tmp_xml.write_text(xml_text, encoding="utf-8")
            model = mujoco.MjModel.from_xml_path(str(tmp_xml))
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
        self._prev_foot_contact[:] = False
        self._gait_event_clock[:] = 0.0
        self._gait_phase_clock = 0.0
        self._meas_prev_contact[:] = False
        self._meas_last_touchdown[:] = -1e9
        self._meas_periods[0].clear()
        self._meas_periods[1].clear()
        self.measured_gait_cycle = None
        self.measured_gait_freq = None
        self.obs_history[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[7:] = 0.0
        self.data.qpos[self._qpos_addr_policy] = self.cfg.default_dof_pos
        self.data.qpos[0:3] = self.spawn_pos + np.array([*self.cfg.spawn_offset_xy, 0.0])
        self.data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)  # upright orientation (wxyz)
        mujoco.mj_forward(self.model, self.data)
        self._report_terrain_clearance()

    def _is_fallen(self) -> bool:
        """Fall detection: pelvis below 60% of nominal terrain-relative base height."""
        if not np.isfinite(self.data.qpos).all():
            return True
        return self._pelvis_height_above_terrain() < self.cfg.base_z * 0.6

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
        # ---- stride period: adaptive per command speed, or fixed cfg cycle ----
        command_magnitude = float(np.linalg.norm(self.command_vel[:2]) + abs(self.command_vel[2]))
        if self.cfg.gait_cycle_adaptive:
            speed = max(command_magnitude, 1e-3)
            target_cycle = float(np.clip(self.cfg.step_len / speed,
                                         self.cfg.gait_cycle_min, self.cfg.gait_cycle_max))
            gait_cycle = self.cfg.gait_cycle_max if command_magnitude < self.cfg.low_speed_threshold else target_cycle
        else:
            gait_cycle = self.cfg.gait_cycle

        self.current_gait_cycle = float(gait_cycle)

        # ---- continuous base clock (valid under a time-varying adaptive cycle) ----
        # Mirrors AdaptiveEventGaitDreameEnv: gait_phase_clock += dt_control / gait_cycle.
        # For a constant cycle this matches the upstream absolute-time formula.
        self._gait_phase_clock = (self._gait_phase_clock + self.dt_control / gait_cycle) % 1.0
        phase_base = self._gait_phase_clock
        prev_phase = (phase_base + self.phase_offset) % 1.0  # per-foot pre-correction phase
        self.gait_phase[:] = prev_phase

        if self.cfg.gait_event_reset:
            contact = self._foot_contact_forces() > self.cfg.contact_threshold  # (2,) bool
            rising_edge = contact & ~self._prev_foot_contact
            self._prev_foot_contact = contact.copy()
            if rising_edge.any():
                target = (self.cfg.stance_phase_threshold + self.cfg.reset_eps) % 1.0
                corr = (target - prev_phase) % 1.0
                corr = np.where(rising_edge, corr, 0.0)
                self._gait_event_clock = (self._gait_event_clock + corr) % 1.0
            clock = (phase_base + self._gait_event_clock) % 1.0
            self.gait_phase[:] = (clock + self.phase_offset) % 1.0

        self.phase_ratio[:] = self.cfg.gait_air_ratio
        if command_magnitude < self.cfg.low_speed_threshold:
            self.gait_phase[:] = 0.0
            self.phase_ratio[:] = 0.0

    def _update_measured_gait(self, sim_t: float) -> None:
        """Measure the **actual spontaneous gait cycle** from real foot touchdowns.

        A per-foot touchdown-to-touchdown interval is one full gait cycle (phase offsets
        cancel), so this is the cadence the policy really walks at, independent of the
        prescribed static/adaptive ``gait_cycle`` clock. Rising edge of contact force
        (summed ``mj_contactForce`` normal force on the ankle-roll foot geoms) above
        ``contact_threshold`` is a touchdown. Bounce events and implausible
        intervals are rejected via a per-foot debounce + [0.2, 3.0] s window; per-foot
        medians (robust to outliers) are averaged into ``measured_gait_cycle``.
        """
        forces = self._foot_contact_forces()
        contact = forces > self.cfg.contact_threshold
        rising = contact & ~self._meas_prev_contact
        for i in (0, 1):
            if rising[i]:
                dt = sim_t - self._meas_last_touchdown[i]
                if dt >= 0.15:  # debounce: ignore touchdown bounce
                    if 0.2 <= dt <= 3.0:  # plausible per-foot step period
                        self._meas_periods[i].append(dt)
                    self._meas_last_touchdown[i] = sim_t
        self._meas_prev_contact = contact.copy()
        meds = [float(np.median(q)) for q in self._meas_periods if q]
        if meds:
            self.measured_gait_cycle = float(np.mean(meds))
            self.measured_gait_freq = 1.0 / self.measured_gait_cycle
        else:
            self.measured_gait_cycle = None
            self.measured_gait_freq = None

    def _build_foot_geom_side_map(self) -> None:
        """geom id -> (0=left, 1=right) for collidable foot geoms on the ankle-roll bodies.

        Used by ``_foot_contact_forces`` to attribute MuJoCo contact forces to a foot side.
        Only geoms that can actually collide (``contype != 0``) are mapped.
        """
        self._foot_geom_side: dict[int, int] = {}
        side_names = {0: "left_ankle_roll_link", 1: "right_ankle_roll_link"}
        for gid in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid]))
            for side, name in side_names.items():
                if bname == name and int(self.model.geom_contype[gid]) != 0:
                    self._foot_geom_side[gid] = side

    def _foot_contact_forces(self) -> np.ndarray:
        """Return per-foot world-normal contact force (2,) for left/right ankle-roll feet.

        Sums the normal force (via ``mj_contactForce``, whose first component is normal force)
        over every active contact touching a
        collidable foot geom. This matches the training env's ``contact_sensor.net_forces_w
        [:, feet_ids, 2]`` (rewards.py gait_feet_contact_number). ``cfrc_int`` is the joint
        constraint force and is inert for this contact — use contact-force integration.
        """
        forces = np.zeros(2, dtype=np.float64)
        if self.data is None or self.model is None:
            return forces
        f = np.zeros(6)
        for k in range(self.data.ncon):
            c = self.data.contact[k]
            side = self._foot_geom_side.get(c.geom1)
            if side is None:
                side = self._foot_geom_side.get(c.geom2)
            if side is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, k, f)
            forces[side] += max(0.0, float(f[0]))
        return forces

    def _render_ground_forces(self, viewer, scale: float = 0.002) -> None:
        """Render active foot-ground contact forces in MuJoCo's native user scene.

        Each contact is drawn as an arrow from ``contact.pos`` along the world-space
        contact normal. Arrow length is exactly ``force_magnitude * scale`` meters,
        with no visual clamp, so runs using the same scale are directly comparable.
        This only touches the interactive viewer's ``user_scn`` and is safe to call
        once per frame; headless runs simply never invoke it.
        """
        if viewer is None or not hasattr(viewer, "user_scn"):
            return
        scene = viewer.user_scn
        scene.ngeom = 0
        force = np.zeros(6, dtype=np.float64)
        colors = (np.array([0.1, 0.8, 1.0, 1.0], dtype=np.float32),
                  np.array([1.0, 0.45, 0.1, 1.0], dtype=np.float32))
        min_force = float(self.cfg.contact_threshold)
        for k in range(self.data.ncon):
            contact = self.data.contact[k]
            side = self._foot_geom_side.get(contact.geom1)
            foot_is_geom1 = side is not None
            if side is None:
                side = self._foot_geom_side.get(contact.geom2)
            if side is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, k, force)
            normal_force = max(0.0, float(force[0]))
            if normal_force < min_force or scene.ngeom >= scene.maxgeom:
                continue
            frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)
            world_force = frame.T @ force[:3]
            if foot_is_geom1:
                world_force *= -1.0
            force_magnitude = float(np.linalg.norm(world_force))
            if force_magnitude <= 1e-9:
                continue
            start = np.asarray(contact.pos, dtype=np.float64)
            # Do not clamp: equal force ratios must produce equal arrow-length ratios.
            length = force_magnitude * float(scale)
            if length <= 1e-9:
                continue
            end = start + world_force * (length / force_magnitude)
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_ARROW,
                np.zeros(3, dtype=np.float64), start, np.eye(3).reshape(-1), colors[side],
            )
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW,
                                 0.018, start, end)
            scene.ngeom += 1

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

    def _pelvis_height_above_terrain(self) -> float:
        base = self._base_position()
        return float(base[2] - self._terrain_height_at(float(base[0]), float(base[1])))

    def _measured_velocity(self) -> np.ndarray:
        if self._free_dof_base is None:
            return np.zeros(3, dtype=np.float64)
        vx_vy = np.array(self.data.qvel[self._free_dof_base:self._free_dof_base + 2], dtype=np.float64)
        wz = float(self.data.qvel[self._free_dof_base + 5])
        return np.array([vx_vy[0], vx_vy[1], wz], dtype=np.float64)

    def _apply_planar_velocity_push(self, velocity_xy: Optional[np.ndarray]) -> None:
        if velocity_xy is None or self._free_dof_base is None:
            return
        self.data.qvel[self._free_dof_base:self._free_dof_base + 2] = np.array(velocity_xy, dtype=np.float64)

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

    def _sync_follow_camera(self, cam: mujoco.MjvCamera) -> None:
        """Copy the follow-camera's pose onto the interactive viewer camera (M toggle).

        Only the lookat is re-centered every frame so the user's chosen distance /
        elevation / azimuth (and any manual orbit) are preserved; the angle is kept in
        world frame, so on steep gravel the view does not tumble with the base.
        """
        base = self._base_position()
        cam.lookat[:] = np.array([base[0], base[1], base[2] + 0.15], dtype=np.float64)

    def _save_headless_video(self, frames: list[np.ndarray], path: str, fps: float) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if _save_with_imageio(frames, path, fps) or _save_with_cv2(frames, path, fps):
            return
        raise RuntimeError("failed to write MP4; install imageio[ffmpeg] or opencv-python")

    def _plot_feet_force_and_gait(self, times: Sequence[float], foot_forces: Sequence[Sequence[float]],
                                  gait_phases: Sequence[Sequence[float]]) -> None:
        """Show recorded foot-ground forces and gait phases after the viewer closes.

        ``foot_forces`` and ``gait_phases`` are ordered left/right and sampled once per
        control step. Matplotlib is imported lazily so headless runs do not require it.
        """
        if not times:
            return
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("[sim2sim] Matplotlib is unavailable; skipping feet-force/gait plot.", file=sys.stderr)
            return

        t = np.asarray(times, dtype=np.float64)
        forces = np.asarray(foot_forces, dtype=np.float64)
        phases = np.asarray(gait_phases, dtype=np.float64)
        if forces.ndim != 2 or forces.shape[1] != 2 or phases.ndim != 2 or phases.shape[1] != 2:
            raise ValueError("feet-force and gait histories must have shape (samples, 2)")

        fig, (ax_force, ax_phase) = plt.subplots(2, 1, sharex=True, figsize=(11, 7), constrained_layout=True)
        ax_force.plot(t, forces[:, 0], label="left foot", color="tab:blue")
        ax_force.plot(t, forces[:, 1], label="right foot", color="tab:orange")
        ax_force.axhline(self.cfg.contact_threshold, color="0.35", linestyle="--", linewidth=1,
                         label=f"contact threshold ({self.cfg.contact_threshold:g} N)")
        ax_force.set_ylabel("Normal force (N)")
        ax_force.set_title("Foot-ground force")
        ax_force.grid(True, alpha=0.3)
        ax_force.legend(loc="upper right")

        ax_phase.plot(t, phases[:, 0], label="left foot", color="tab:blue")
        ax_phase.plot(t, phases[:, 1], label="right foot", color="tab:orange")
        ax_phase.axhline(0.5, color="0.35", linestyle="--", linewidth=1, label="phase = 0.5")
        ax_phase.set_xlabel("Simulation time (s)")
        ax_phase.set_ylabel("Gait phase (cycles)")
        ax_phase.set_ylim(0.0, 1.0)
        ax_phase.set_title(f"Gait cycle (configured period: {self.cfg.gait_cycle:.3f} s)")
        ax_phase.grid(True, alpha=0.3)
        ax_phase.legend(loc="upper right")
        plt.show(block=True)

    # ----- main loop ----- #
    def run(self, duration: float, headless: bool, smoke_steps: int = 0,
            command: Optional[Sequence[float]] = None, headless_video: Optional[str] = None,
            video_fps: float = 50.0, video_width: int = 640, video_height: int = 368,
            auto_reset: bool = False, keep_cmd_on_fall: bool = False,
            zero_command_after: Optional[float] = None,
            vx_ramp_start: Optional[float] = None, vx_ramp_end: Optional[float] = None,
            vx_ramp_duration_s: float = 0.0,
            push_interval_s: float = 0.0, push_speed: float = 0.0, push_duration_s: float = 0.2,
            push_direction: Optional[Sequence[float]] = None,
            show_ground_forces: bool = False, ground_force_scale: float = 0.002,
            feet_force_out: Optional[str] = None) -> dict:
        if show_ground_forces and ground_force_scale <= 0.0:
            raise ValueError(f"ground_force_scale must be > 0, got {ground_force_scale}")
        if vx_ramp_duration_s < 0.0:
            raise ValueError(f"vx_ramp_duration_s must be >= 0, got {vx_ramp_duration_s}")
        self.auto_reset = auto_reset
        self.keep_cmd_on_fall = keep_cmd_on_fall
        self._resets = 0
        zero_command_triggered = False
        if command is not None:
            self.command_vel = np.array(command, dtype=np.float64)
            self._clamp_command()
        if vx_ramp_start is not None:
            self.command_vel[0] = float(vx_ramp_start)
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
        push_event_ids: set[int] = set()
        feet_force_history: list[np.ndarray] = []
        gait_phase_history: list[np.ndarray] = []
        gait_time_history: list[float] = []
        while self.episode_step < max_steps:
            if self.reset_requested:
                self.reset_requested = False
                self._reset_sim_state(clear_command=True)
            if self._drain_cmd_requests():
                print(f"\r[sim2sim] {self._fmt_cmd()} | {self._fmt_measured_velocity()}                    ",
                      end="", flush=True)
            sim_t = self.episode_step * self.dt_control
            if vx_ramp_start is not None and vx_ramp_end is not None:
                if vx_ramp_duration_s <= 0.0:
                    self.command_vel[0] = float(vx_ramp_end)
                else:
                    alpha = float(np.clip(sim_t / float(vx_ramp_duration_s), 0.0, 1.0))
                    self.command_vel[0] = float(vx_ramp_start + (vx_ramp_end - vx_ramp_start) * alpha)
                self._clamp_command()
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
                if self.camera_follow:
                    self._sync_follow_camera(viewer.cam)
                viewer.sync()
                time.sleep(self.dt_control)
                continue
            self.obs_history = self.get_obs()
            with torch.no_grad():
                act = self.policy(torch.tensor(self.obs_history, dtype=torch.float32).unsqueeze(0))
            self.action = act.detach().numpy().ravel()[:self.num_action]
            self.action = np.clip(self.action, -self.cfg.clip_action, self.cfg.clip_action)
            for substep in range(self.cfg.decimation):
                substep_t = self.episode_step * self.dt_control + substep * self.cfg.dt
                event_id, push_velocity = periodic_push_velocity(
                    substep_t, push_interval_s, push_speed, push_duration_s, push_direction
                )
                if event_id is not None:
                    push_event_ids.add(event_id)
                self.data.qfrc_applied[:] = 0.0
                self._step_control()
                self._apply_heading_anchor()
                self._apply_planar_velocity_push(push_velocity)
                mujoco.mj_step(self.model, self.data)
            if viewer is not None:
                if not viewer.is_running():
                    print("\n[sim2sim] viewer window closed — exiting.")
                    break
                if show_ground_forces:
                    self._render_ground_forces(viewer, scale=ground_force_scale)
                viewer.set_texts(self._overlay_texts())
                if self.camera_follow:
                    self._sync_follow_camera(viewer.cam)
                viewer.sync()
            if renderer is not None and render_camera is not None:
                self._update_follow_camera(render_camera)
                renderer.update_scene(self.data, camera=render_camera)
                video_frames.append(np.ascontiguousarray(renderer.render()))
            self.episode_step += 1
            self._update_gait()
            self._update_measured_gait(self.episode_step * self.dt_control)
            gait_time_history.append(self.episode_step * self.dt_control)
            feet_force_history.append(self._foot_contact_forces().copy())
            gait_phase_history.append(self.gait_phase.copy())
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
            self._plot_feet_force_and_gait(gait_time_history, feet_force_history, gait_phase_history)
        if renderer is not None:
            renderer.close()
        if headless_video and video_frames:
            self._save_headless_video(video_frames, headless_video, float(video_fps))

        if feet_force_out:
            out_path = Path(feet_force_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            force_arr = np.asarray(feet_force_history, dtype=np.float64)
            phase_arr = np.asarray(gait_phase_history, dtype=np.float64)
            summary = {
                "left_max_n": float(np.max(force_arr[:, 0])) if len(force_arr) else 0.0,
                "right_max_n": float(np.max(force_arr[:, 1])) if len(force_arr) else 0.0,
                "left_mean_n": float(np.mean(force_arr[:, 0])) if len(force_arr) else 0.0,
                "right_mean_n": float(np.mean(force_arr[:, 1])) if len(force_arr) else 0.0,
                "left_std_n": float(np.std(force_arr[:, 0])) if len(force_arr) else 0.0,
                "right_std_n": float(np.std(force_arr[:, 1])) if len(force_arr) else 0.0,
                "left_contact_ratio": float(np.mean(force_arr[:, 0] > self.cfg.contact_threshold)) if len(force_arr) else 0.0,
                "right_contact_ratio": float(np.mean(force_arr[:, 1] > self.cfg.contact_threshold)) if len(force_arr) else 0.0,
            }
            out_path.write_text(json.dumps({
                "times_s": [float(t) for t in gait_time_history],
                "foot_forces_n": [[float(v) for v in row] for row in force_arr],
                "gait_phase": [[float(v) for v in row] for row in phase_arr],
                "contact_threshold_n": float(self.cfg.contact_threshold),
                "summary": summary,
            }, indent=2), encoding="utf-8")

        finite = bool(np.isfinite(self.data.qpos).all())
        final_z = self._pelvis_z()
        final_pos = self._base_position()
        sim_time = max(self.episode_step * self.dt_control, 1e-9)
        displacement = final_pos - start_pos
        avg_vel = displacement / sim_time
        final_rel_z = self._pelvis_height_above_terrain()
        fell = (self._resets > 0) or (final_rel_z < (self.cfg.base_z * 0.6))
        result = {
            "robot": self.cfg.name, "policy_kind": self.policy_kind, "steps": self.episode_step,
            "resets": self._resets,
            "actor_in_dim": self.actor_in_dim, "num_action": self.num_action, "frame_dim": self.frame_dim,
            "elapsed_s": round(elapsed, 3), "final_pelvis_z": round(final_z, 4),
            "final_pelvis_height_above_terrain": round(final_rel_z, 4),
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
        if show_ground_forces:
            result["ground_force_scale_m_per_n"] = float(ground_force_scale)
        if headless_video:
            result["headless_video"] = headless_video
            result["video_frames"] = len(video_frames)
            result["video_fps"] = float(video_fps)
        if zero_command_after is not None:
            result["zero_command_after_s"] = float(zero_command_after)
            result["zero_command_triggered"] = bool(zero_command_triggered)
        if vx_ramp_start is not None and vx_ramp_end is not None:
            result["vx_ramp"] = {
                "start_mps": float(vx_ramp_start),
                "end_mps": float(vx_ramp_end),
                "duration_s": float(vx_ramp_duration_s),
            }
        if push_speed > 0.0 and push_interval_s > 0.0 and push_duration_s > 0.0:
            result["periodic_push"] = {
                "speed_mps": float(push_speed),
                "interval_s": float(push_interval_s),
                "duration_s": float(push_duration_s),
                "direction_xy": None if push_direction is None else [float(v) for v in push_direction],
                "events": len(push_event_ids),
            }
        if smoke_steps > 0:
            result["pass"] = bool(finite)
        if feet_force_out:
            result["feet_force_out"] = feet_force_out
        return result

    def _fmt_cmd(self) -> str:
        return f"cmd: vx={self.command_vel[0]:+.2f} vy={self.command_vel[1]:+.2f} wz={self.command_vel[2]:+.2f}"

    def _fmt_measured_velocity(self) -> str:
        vel = self._measured_velocity()
        status = "PAUSED" if self.paused else "RUN"
        lock = f" yaw={self._heading_error():+.2f}" if self.cfg.heading_k != 0.0 or self.cfg.heading_d != 0.0 else ""
        return f"meas: vx={vel[0]:+.2f} vy={vel[1]:+.2f} wz={vel[2]:+.2f}{lock} [{status}]"

    def _fmt_gait(self) -> str:
        cycle = getattr(self, "current_gait_cycle", self.cfg.gait_cycle)
        mode = getattr(self, "gait_mode", "static")
        freq = 1.0 / cycle if cycle > 0.0 else float("inf")
        return f"gait: {mode} cycle={cycle:.3f}s freq={freq:.2f}Hz"

    def _fmt_spontaneous_gait(self) -> str:
        """Live readout of the foot-contact-measured spontaneous gait (viewer overlay only)."""
        if self.measured_gait_cycle is None:
            return "spont: --"
        med_l = float(np.median(self._meas_periods[0])) if self._meas_periods[0] else float("nan")
        med_r = float(np.median(self._meas_periods[1])) if self._meas_periods[1] else float("nan")
        given = getattr(self, "current_gait_cycle", self.cfg.gait_cycle)
        return (f"spont: T={self.measured_gait_cycle:.3f}s {self.measured_gait_freq:.2f}Hz "
                f"(L {med_l:.3f} R {med_r:.3f}) vs given {given:.3f}s")

    def _clamp_command(self) -> None:
        if self.cfg.command_ranges is None:
            return
        for i, (lo, hi) in enumerate(self.cfg.command_ranges):
            self.command_vel[i] = float(np.clip(self.command_vel[i], float(lo), float(hi)))

    def _drain_cmd_requests(self) -> bool:
        """Apply velocity commands queued by the viewer key thread, on the main loop.

        Returns True if any request was consumed (used by the caller to print the new
        command readout only when the user actually pressed a key).
        """
        if not self._cmd_requests:
            return False
        for axis, delta in self._cmd_requests:
            if axis == -1:  # stop
                self.command_vel[:] = 0.0
            else:
                self.command_vel[axis] = self.command_vel[axis] + delta
                self._clamp_command()
        self._cmd_requests.clear()
        return True

    def set_command_ranges(
        self,
        ranges: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]],
    ) -> None:
        self.cfg.command_ranges = ranges
        self._clamp_command()

    def _overlay_texts(self) -> list:
        # On-screen overlay via the official viewer's set_texts: (font, gridpos, text1, text2)
        return [
            (0, mujoco.mjtGridPos.mjGRID_TOPLEFT,
             f"{self._fmt_cmd()} | {self._fmt_measured_velocity()}",
             f"{self._fmt_gait()} | {self._fmt_spontaneous_gait()}"),
            (0, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
             "I/K vx  J/L vy  U/O wz  X stop  R restart  Space pause  M camera-follow",
             ""),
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
        km.update({glfw.KEY_M: (-4, 0.0)})  # camera follow toggle
        return km

    def _launch_interactive_viewer(self):
        """Official mujoco.viewer passive handle. Keys arrive via key_callback (GLFW codes,
        captured when the window has focus — no global hook, no NumLock dependence)."""
        import mujoco.viewer as mjviewer
        keymap = self._build_keymap()

        def _on_key(key: int) -> None:
            # Runs on the viewer's UI thread; MUST NOT touch self.data / self.model or call
            # mj_forward/mj_step (that is a data race with the main thread's physics loop
            # and segfaults the GLFW render loop). Only flag requests / queue scalar deltas;
            # the main loop applies them under its own control of command_vel.
            action = keymap.get(int(key))
            if action is None:
                return
            axis, delta = action
            if axis == -2:  # restart: flag it, the main loop performs the reset
                self.reset_requested = True
            elif axis == -3:  # pause/resume
                self.paused = not self.paused
            elif axis == -4:  # camera follow toggle
                self.camera_follow = not self.camera_follow
            else:
                self._cmd_requests.append((axis, delta))  # (-1, 0.0) = stop, otherwise velocity delta

        viewer = mjviewer.launch_passive(
            self.model, self.data, key_callback=_on_key, show_left_ui=False, show_right_ui=False)
        print("[sim2sim] viewer ready - click the window, then keys:")
        print("[sim2sim]   I/K=vx   J/L=vy   U/O=wz   X=stop   R=restart   Space=pause/resume   M=camera-follow")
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
# Trampoline scene builder (used by sim2sim_trampoline.py)
# --------------------------------------------------------------------------- #
def build_trampoline_scene(
    z1_xml: Path,
    trampoline_xml: Path,
    out_xml: Path,
    trampoline_center: tuple[float, float] = (0.0, 0.0),
    trampoline_z: float = 0.02,
    half_extent: Optional[float] = None,
    pin_margin: float = 0.06,
    hole_half: Optional[float] = None,
    floor_plane_z: float = 0.0,
) -> Path:
    """Build a Z1 scene with a soft WOBBLE-style trampoline sunk into the center of the floor.

    Merges the trampoline XML's lattice (node bodies, tendons, deformable skin + its ``<default>``
    classes) into the Z1 MJCF, and replaces the single full-floor plane with four planes around a
    square hole so the trampoline sits in a rigid-floor well. ``out_xml`` is written next to the
    robot MJCF so ``<compiler meshdir>`` still resolves the robot's own meshes.

    The merged scene runs on the **CG / Euler** solver (the WOBBLE lattice's native config): MuJoCo's
    PGS solver cannot factor ~250 free slide-jointed lattice bodies (``mj_projectConstraint``
    mismatch), while CG handles them cleanly. The runner only overrides ``timestep`` (``cfg.dt``), so
    solver/integrator choice here is respected. Gravity and the 50 Hz control rate are unchanged.

    Geometry is derived from the lattice itself: ``half_extent`` defaults to the max node
    ``max(|x|,|y|)``. Nodes with ``max(|x|,|y|) >= half_extent - pin_margin`` get their slide
    joints frozen (``range=0 0``) so the sheet edge welds to the floor well. ``hole_half`` defaults
    to ``half_extent - pin_margin + 0.01`` (a hair inside the pinned ring). The sheet is placed at
    world ``z = trampoline_z`` (default 0.02 ≈ Z1 foot height at spawn so the robot stands on it
    instead of spawning through it).

    ``out_xml`` is written next to the robot MJCF so ``<compiler meshdir>`` still resolves the
    robot's own meshes. Returns ``out_xml``.
    """
    cx, cy = trampoline_center
    tr_tree = ET.parse(trampoline_xml)
    tr_root = tr_tree.getroot()
    trampoline_opt = tr_root.find("option")

    # --- pull the trampoline's bodies/sites out of its worldbody ---
    tr_wb = tr_root.find("worldbody")
    if tr_wb is None:
        raise ValueError(f"trampoline XML {trampoline_xml} has no <worldbody>")
    tramp_bodies = [b for b in tr_wb.findall("body") if b.get("name", "").startswith("n_")]
    if not tramp_bodies:
        raise ValueError(f"trampoline XML {trampoline_xml} has no lattice bodies named 'n_*'")

    # --- derive lattice extent ---
    if half_extent is None:
        extent = 0.0
        for b in tramp_bodies:
            p = b.get("pos", "0 0 0").split()
            if len(p) != 3:
                raise ValueError(f"lattice body {b.get('name')} has non-xyz pos")
            extent = max(extent, abs(float(p[0])), abs(float(p[1])))
        half_extent = extent
    pinned_ring = half_extent - pin_margin
    if hole_half is None:
        hole_half = pinned_ring + 0.01

    cx_f, cy_f = float(cx), float(cy)
    z_f = float(trampoline_z)
    for b in tramp_bodies:
        p = b.get("pos", "0 0 0").split()
        if len(p) != 3:
            raise ValueError(f"lattice body {b.get('name')} has non-xyz pos")
        x, y = float(p[0]), float(p[1])
        # Pin the outer ring: freeze the slide joints so the sheet edge welds to the floor well.
        if max(abs(x), abs(y)) >= pinned_ring:
            for jn in b.findall("joint"):
                jn.set("range", "0 0")
        b.set("pos", f"{cx_f + x:.6f} {cy_f + y:.6f} {z_f:.6f}")

    # --- tendon block: validate spatial tendons have exactly 2 sites (names unchanged) ---
    tendon_root = tr_root.find("tendon")
    if tendon_root is None:
        raise ValueError(f"trampoline XML {trampoline_xml} has no <tendon> block")
    for sp in tendon_root.findall("spatial"):
        if len(sp.findall("site")) != 2:
            raise ValueError("spatial tendon with != 2 sites in trampoline XML")

    # --- merge the trampoline <default> classes into the Z1 scene ---
    z1_text = Path(z1_xml).read_text(encoding="utf-8")
    lat_defaults = tr_root.find("default")
    if lat_defaults is None:
        raise ValueError(f"trampoline XML {trampoline_xml} has no <default> block")
    # Merge the trampoline default's *children* (its <default class=...> and bare <geom>/<joint>
    # rules) into Z1's <default>; MuJoCo forbids a class-less nested <default>.
    tramp_default_children = "".join(
        ET.tostring(c, encoding="unicode").strip() for c in list(lat_defaults)
    )
    def_root_z1 = re.search(r"<default>.*?</default>", z1_text, re.DOTALL)
    if def_root_z1:
        inner = def_root_z1.group(0)[len("<default>"):-len("</default>")]
        z1_text = z1_text.replace(
            def_root_z1.group(0),
            "<default>" + inner + "\n" + tramp_default_children + "\n  </default>",
            1,
        )
    else:
        z1_text = z1_text.replace(
            "<worldbody>",
            "<default>\n" + tramp_default_children + "\n</default>\n  <worldbody>",
            1,
        )

    # --- ensure enough static allocation for ~250 bodies + 930 tendons + flex ---
    if "<size " not in z1_text:
        m_root = re.search(r"<mujoco\b[^>]*>", z1_text)
        if m_root:
            z1_text = z1_text.replace(
                m_root.group(0), m_root.group(0) + "\n  <size memory=\"20M\"/>", 1
            )

    z1_text = MujocoAmpRunner._inject_floor_reference_lines(z1_text)
    z1_text = z1_text.replace(
        '<geom name="floor" size="0 0 0.05" type="plane" material="groundplane" friction="1.2 0.02 0.001"/>',
        '<!-- trampoline floor: four planes around a center hole -->\n'
        + "\n".join(
            f'    <geom name="tramp_floor_{name}" size="{sx} {sy} 0.05" type="plane" '
            f'pos="{px} {py} {floor_plane_z}" material="groundplane" friction="1.2 0.02 0.001"/>'
            for name, sx, sy, px, py in _trampoline_floor_quads(cx, cy, hole_half)
        ),
        1,
    )

    # Insert trampoline bodies at the END of <worldbody> (after the robot) so the robot's
    # free joint stays at qpos[0:6] — the runner hardcodes the base at qpos[0:3]/qpos[3:7].
    for b in tramp_bodies:
        z1_text = z1_text.replace(
            "</worldbody>", ET.tostring(b, encoding="unicode").strip() + "\n  </worldbody>", 1
        )

    # --- deformable skin + tendon blocks (MuJoCo only supports one <deformable>) ---
    # Place them immediately before <actuator>: tendon/deformable are top-level elements and
    # MuJoCo's schema requires them to come before <actuator> in document order.
    tendon_block = ET.tostring(tendon_root, encoding="unicode").strip()
    def_root = tr_root.find("deformable")
    def_block = ET.tostring(def_root, encoding="unicode").strip() if def_root is not None else ""
    blocks = tendon_block + "\n" + def_block
    if "<actuator>" in z1_text:
        z1_text = z1_text.replace("<actuator>", blocks + "\n  <actuator>", 1)
    else:
        # No actuator block (unusual): fall back to a tail append (schema may reject, but be safe).
        z1_text = z1_text.rstrip() + "\n" + blocks + "\n"

    # --- switch to the lattice's CG solver (PGS cannot factor ~250 slide-jointed bodies) ---
    # MuJoCo only honors the *last* <option> element in the file, and a <mujoco> root may have
    # several of them; the Z1 MJCF carries its own <option gravity=... solver='PGS'/> plus a
    # standalone <option timestep="0.002"/> and <option integrator="implicit"/>. If any of those
    # survive they silently override the trampoline's solver/integrator/timestep (verified:
    # solver fell back to Newton, timestep to 0.002). Drop every other <option> element and make
    # the trampoline option block (solver + integrator) the single governing option.
    if trampoline_opt is not None:
        z1_text = re.sub(r"\n?\s*<option\b[^>]*/>", "", z1_text)
        tramp_opt_str = ET.tostring(trampoline_opt, encoding="unicode").strip()
        m_root = re.search(r"<mujoco\b[^>]*>", z1_text)
        if m_root:
            z1_text = z1_text.replace(m_root.group(0), m_root.group(0) + "\n  " + tramp_opt_str, 1)
        else:
            z1_text = tramp_opt_str + "\n" + z1_text

    out_xml = Path(out_xml)
    out_xml.write_text(z1_text, encoding="utf-8")
    return out_xml


def _trampoline_floor_quads(
    cx: float, cy: float, hole_half: float
) -> list[tuple[str, float, float, float, float]]:
    """Four rigid floor rectangles around a square hole at (cx, cy), with zero overlap.

    A plane geom's footprint spans ``[px-sx, px+sx] x [py-sy, py+sy]``, so the previous
    four full-width strips (each spanning the whole extent) double-covered the four corner
    squares (z-fighting render overlap). This uses the standard square-ring decomposition —
    north/south span the full width while west/east span only the hole's y-band — so the
    four rectangles meet exactly at the hole corners with no shared area and no gaps.
    ``ext = 4.0 + hole_half`` is the outer half-extent; the square
    ``[-hole_half, hole_half]^2`` is left open for the trampoline sheet.
    """
    ext = 4.0 + hole_half
    band = (ext - hole_half) / 2.0  # half-thickness of the north/south strips
    return [
        ("north", ext, band, cx, cy + (ext + hole_half) / 2.0),
        ("south", ext, band, cx, cy - (ext + hole_half) / 2.0),
        ("west", band, hole_half, cx - (ext + hole_half) / 2.0, cy),
        ("east", band, hole_half, cx + (ext + hole_half) / 2.0, cy),
    ]


# --------------------------------------------------------------------------- #
# Entry helpers used by sim2sim.py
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
}


def configure_heading_anchor(cfg: RobotConfig, lock_heading: bool, heading_k: float, heading_d: float) -> None:
    if lock_heading and heading_k == 0.0 and heading_d == 0.0:
        heading_k = 50.0
        heading_d = 6.0
    cfg.heading_k = float(heading_k)
    cfg.heading_d = float(heading_d)


def periodic_push_velocity(
    sim_t: float,
    interval_s: float,
    speed: float,
    duration_s: float,
    direction_xy: Optional[Sequence[float]] = None,
) -> tuple[Optional[int], Optional[np.ndarray]]:
    """Return the active planar push velocity for ``sim_t``."""
    interval = float(interval_s)
    duration = float(duration_s)
    speed = float(speed)
    if interval <= 0.0 or duration <= 0.0 or speed <= 0.0:
        return None, None
    event_id = int(np.floor((float(sim_t) + 1e-9) / interval))
    if event_id < 1:
        return None, None
    event_start = event_id * interval
    if sim_t < event_start - 1e-9 or sim_t >= event_start + duration:
        return None, None

    if direction_xy is None:
        directions = (
            np.array([1.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0], dtype=np.float64),
            np.array([-1.0, 0.0], dtype=np.float64),
            np.array([0.0, -1.0], dtype=np.float64),
        )
        direction = directions[(event_id - 1) % len(directions)]
    else:
        direction = np.array(direction_xy, dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-9:
            return None, None
        direction = direction / norm
    return event_id, direction * speed


def run(robot: str, policy_path: str, model_path: Optional[str] = None, duration: float = 100.0,
        headless: bool = False, smoke: int = 0, command: Optional[Sequence[float]] = None,
        headless_video: Optional[str] = None, video_fps: float = 50.0,
        video_width: int = 640, video_height: int = 368,
        auto_reset: bool = False, keep_cmd_on_fall: bool = False,
        terrain: str = "plane", terrain_level: int = 5,
        terrain_mesh: Optional[str] = None, terrain_assets: Optional[str] = None,
        lock_heading: bool = False, heading_k: float = 0.0, heading_d: float = 0.0,
        zero_command_after: Optional[float] = None,
        vx_ramp_start: Optional[float] = None, vx_ramp_end: Optional[float] = None,
        vx_ramp_duration_s: float = 0.0,
        push_interval_s: float = 0.0, push_speed: float = 0.0, push_duration_s: float = 0.2,
        push_direction: Optional[Sequence[float]] = None,
        show_ground_forces: bool = False, ground_force_scale: float = 0.002,
        feet_force_out: Optional[str] = None) -> dict:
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
        vx_ramp_start=vx_ramp_start,
        vx_ramp_end=vx_ramp_end,
        vx_ramp_duration_s=vx_ramp_duration_s,
        push_interval_s=push_interval_s,
        push_speed=push_speed,
        push_duration_s=push_duration_s,
        push_direction=push_direction,
        show_ground_forces=show_ground_forces,
        ground_force_scale=ground_force_scale,
        feet_force_out=feet_force_out,
    )


def run_entry(robot: str, default_policy_dir: Path, description: str,
              default_event_reset: bool = False,
              spawn_offset_xy: Optional[Tuple[float, float]] = None) -> None:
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
                        help="Legacy gait selector; both values use the upstream training gait.")
    parser.add_argument("--headless-video", default=None, help="Optional MP4 output path for headless rendering.")
    parser.add_argument("--feet-force-out", default=None,
                        help="Optional JSON output path for per-step left/right foot normal-force history.")
    parser.add_argument("--video-fps", type=float, default=50.0, help="FPS used when writing --headless-video.")
    parser.add_argument("--video-width", type=int, default=640, help="Video width for --headless-video.")
    parser.add_argument("--video-height", type=int, default=368, help="Video height for --headless-video.")
    parser.add_argument("--auto-reset", action="store_true",
                        help="Auto-reset to the initial standing pose when the robot falls (pelvis < 60%% base_z).")
    parser.add_argument("--keep-cmd-on-fall", action="store_true",
                        help="With --auto-reset, keep the velocity command across a fall-reset (default: clear to 0 0 0).")
    parser.add_argument("--zero-command-after", type=float, default=None, metavar="SECONDS",
                        help="After SECONDS of sim time, set command to 0 0 0 without resetting the robot.")
    parser.add_argument("--vx-ramp-start", type=float, default=None, metavar="MPS",
                        help="Optional commanded vx at t=0 for a linear ramp profile.")
    parser.add_argument("--vx-ramp-end", type=float, default=None, metavar="MPS",
                        help="Optional commanded vx target reached after --vx-ramp-duration-s.")
    parser.add_argument("--vx-ramp-duration-s", type=float, default=0.0, metavar="SECONDS",
                        help="Duration of the optional linear vx ramp. After this, vx stays at --vx-ramp-end.")
    parser.add_argument("--push-speed", type=float, default=0.0,
                        help="Planar base velocity push magnitude in m/s. 0 disables periodic pushes.")
    parser.add_argument("--push-interval-s", type=float, default=0.0,
                        help="Seconds between periodic pushes. First push starts after one interval.")
    parser.add_argument("--push-duration-s", type=float, default=0.2,
                        help="Duration in seconds for each planar velocity push.")
    parser.add_argument("--push-direction", type=float, nargs=2, default=None, metavar=("X", "Y"),
                        help="Optional fixed world-XY push direction. Default cycles +x,+y,-x,-y.")
    parser.add_argument("--show-ground-forces", action="store_true",
                        help="Render native MuJoCo arrows for active foot-ground contact forces.")
    parser.add_argument("--ground-force-scale", type=float, default=0.002, metavar="M_PER_N",
                        help="Ground-force arrow length in meters per Newton (default: 0.002; unclamped).")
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
    parser.add_argument("--gait-cycle", type=float, default=None,
                        help="Gait cycle period in seconds. REQUIRED every run (no default): "
                             "must match the policy's trained gait (seed007 long-stride = 0.7).")
    parser.add_argument("--event-reset", action="store_true",
                        default=default_event_reset,
                        help="Enable closed-loop event-reset gait: each foot's phase snaps to "
                             "stance-start on its real touchdown (mirrors seed006d). Off = open-loop beat.")
    parser.add_argument("--gait-cycle-adaptive", action="store_true",
                        default=False,
                        help="Command-adaptive stride period (mirrors seed006e/006f): "
                             "gait_cycle = clamp(step_len/speed, gait_cycle_min, gait_cycle_max) on a "
                             "continuous phase clock. Off = fixed --gait-cycle.")
    parser.add_argument("--step-len", type=float, default=None,
                        help="Stride length (m) for --gait-cycle-adaptive (default 0.6).")
    parser.add_argument("--gait-cycle-min", type=float, default=None,
                        help="Fastest stride period (s) for --gait-cycle-adaptive (default 0.4, 2.5 Hz).")
    parser.add_argument("--gait-cycle-max", type=float, default=None,
                        help="Slowest stride period (s) for --gait-cycle-adaptive; also the "
                             "low-speed/stand cycle (default 1.0).")
    parser.add_argument("--gait-air-ratio", type=float, default=None,
                        help="Air (swing) fraction of the gait cycle for BOTH feet. REQUIRED every "
                             "run (no default): must match the trained cfg (seed007 long-stride "
                             "uses 0.6, base Z1 uses 0.5). air_ratio drives the phase_ratio obs the "
                             "policy was trained on.")
    args = parser.parse_args()

    # Gait alignment gate: NO silent defaults — the user must state the policy's trained gait on
    # every run. gait_cycle and gait_air_ratio drive the phase-ratio observation the policy was
    # trained on, and there is no trustworthy default (base Z1 = 1.0s/0.5 air, but every seed007
    # long-stride policy trained at 0.7s/0.6 air). Refuse to start unless BOTH are passed
    # explicitly, so a policy is never driven with a gait phase it wasn't trained on.
    missing = []
    if args.gait_cycle is None:
        missing.append("--gait-cycle")
    if args.gait_air_ratio is None:
        missing.append("--gait-air-ratio")
    if missing:
        print(
            f"\n[ERROR] gait alignment gate: missing required flag(s): {', '.join(missing)}.\n"
            f"  sim2sim must be given the policy's trained gait on every run — no default is used.\n"
            f"  Pass both flags explicitly, e.g.:\n"
            f"    --gait-cycle 0.7 --gait-air-ratio 0.6   # seed007-family long-stride (0.7 s / 60% air)\n"
            f"    --gait-cycle 1.0 --gait-air-ratio 0.5   # base Z1 omni-run gait (1.0 s / 50% air)\n"
            f"  NOTE: --gait-cycle-adaptive only changes the phase clock; --gait-air-ratio is still required.",
            file=sys.stderr,
        )
        sys.exit(2)

    policy = args.policy or latest_checkpoint(default_policy_dir)
    if policy is None:
        print(f"[ERROR] no policy found under {default_policy_dir}; pass --policy PATH", file=sys.stderr)
        sys.exit(1)

    cfg = ROBOTS[robot]()
    if spawn_offset_xy is not None:
        cfg.spawn_offset_xy = (float(spawn_offset_xy[0]), float(spawn_offset_xy[1]))
    cfg.command_ranges = COMMAND_PROFILES[args.command_profile]
    configure_heading_anchor(cfg, lock_heading=args.lock_heading, heading_k=args.heading_k, heading_d=args.heading_d)
    cfg.generate_terrain = bool(args.generate_terrain)
    cfg.regenerate_terrain = bool(args.regenerate_terrain)
    cfg.generated_terrain_dir = Path(args.generated_terrain_dir) if args.generated_terrain_dir else None
    cfg.generated_terrain_num_cols = int(args.generated_terrain_num_cols)
    cfg.generated_terrain_resolution = float(args.generated_terrain_resolution)
    cfg.generated_terrain_seed = int(args.generated_terrain_seed)
    if args.gait_cycle is not None:
        cfg.gait_cycle = float(args.gait_cycle)
    cfg.gait_event_reset = bool(args.event_reset)
    cfg.gait_cycle_adaptive = bool(args.gait_cycle_adaptive)
    if args.step_len is not None:
        cfg.step_len = float(args.step_len)
    if args.gait_cycle_min is not None:
        cfg.gait_cycle_min = float(args.gait_cycle_min)
    if args.gait_cycle_max is not None:
        cfg.gait_cycle_max = float(args.gait_cycle_max)
    if args.gait_air_ratio is not None:
        cfg.gait_air_ratio = (float(args.gait_air_ratio), float(args.gait_air_ratio))
    if cfg.gait_cycle <= 0.0:
        print(f"[ERROR] gait cycle must be > 0, got {cfg.gait_cycle}", file=sys.stderr)
        sys.exit(2)
    if not all(0.0 < r < 1.0 for r in cfg.gait_air_ratio):
        print(f"[ERROR] gait air ratio must be in (0, 1), got {cfg.gait_air_ratio}", file=sys.stderr)
        sys.exit(2)
    if cfg.gait_cycle_adaptive:
        # With a command-adaptive phase clock, gait_cycle is a live signal (obs changes with
        # speed); the fixed --gait-cycle/--gait-air-ratio values are still required and still
        # applied to the air-ratio obs, but warn that the cycle you stated is not the obs clock.
        if cfg.gait_cycle_min >= cfg.gait_cycle_max:
            print(f"[ERROR] adaptive gait: gait_cycle_min {cfg.gait_cycle_min} >= "
                  f"gait_cycle_max {cfg.gait_cycle_max}", file=sys.stderr)
            sys.exit(2)
        print("[sim2sim] WARNING: --gait-cycle-adaptive drives gait_cycle from command speed; "
              "the fixed --gait-cycle value you passed is NOT the obs phase clock. "
              "The --gait-air-ratio you passed still drives the phase_ratio obs.", file=sys.stderr)
    ramp_flags = [args.vx_ramp_start is not None, args.vx_ramp_end is not None]
    if any(ramp_flags) and not all(ramp_flags):
        print("[ERROR] --vx-ramp-start and --vx-ramp-end must be passed together", file=sys.stderr)
        sys.exit(2)
    if args.vx_ramp_duration_s < 0.0:
        print(f"[ERROR] --vx-ramp-duration-s must be >= 0, got {args.vx_ramp_duration_s}", file=sys.stderr)
        sys.exit(2)
    runner = MujocoAmpRunner(cfg, policy_path=policy, model_path=args.model,
                             terrain=args.terrain, terrain_level=args.terrain_level,
                             terrain_mesh=args.terrain_mesh, terrain_assets=args.terrain_assets)
    print(f"[sim2sim:{robot}] task={args.task} | command_profile={args.command_profile} | "
          f"gait_cycle={cfg.gait_cycle:.3f}s air_ratio={cfg.gait_air_ratio} "
          f"phase_offset={cfg.gait_phase_offset} low_speed_threshold={cfg.low_speed_threshold:.3f} | "
          f"event_reset={cfg.gait_event_reset} | "
          f"adaptive={cfg.gait_cycle_adaptive} step_len={cfg.step_len:.3f} "
          f"cycle_range=[{cfg.gait_cycle_min:.3f},{cfg.gait_cycle_max:.3f}] | "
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
        vx_ramp_start=args.vx_ramp_start,
        vx_ramp_end=args.vx_ramp_end,
        vx_ramp_duration_s=args.vx_ramp_duration_s,
        push_interval_s=args.push_interval_s,
        push_speed=args.push_speed,
        push_duration_s=args.push_duration_s,
        push_direction=args.push_direction,
        show_ground_forces=args.show_ground_forces,
        ground_force_scale=args.ground_force_scale,
        feet_force_out=args.feet_force_out,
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
    parser.add_argument("--push-speed", type=float, default=0.0)
    parser.add_argument("--push-interval-s", type=float, default=0.0)
    parser.add_argument("--push-duration-s", type=float, default=0.2)
    parser.add_argument("--push-direction", type=float, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--show-ground-forces", action="store_true",
                        help="Render native MuJoCo arrows for active foot-ground contact forces.")
    parser.add_argument("--ground-force-scale", type=float, default=0.002, metavar="M_PER_N",
                        help="Ground-force arrow length in meters per Newton (default: 0.002; unclamped).")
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
        args.push_interval_s,
        args.push_speed,
        args.push_duration_s,
        args.push_direction,
        args.show_ground_forces,
        args.ground_force_scale,
    )
    print(f"[{'smoke PASS' if args.smoke>0 and res.get('pass') else 'done'}] {res}")


if __name__ == "__main__":
    main()
