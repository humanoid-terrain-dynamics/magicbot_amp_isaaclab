"""Convert GMR-style Z2 pkl (31 DoF) to ``motion.npz`` via Isaac Lab replay.

GMR ``dof_pos`` order follows ``link_body_list`` (waist → head → arms → legs).
Isaac / policy order is ``Z2_URDF_JOINT_NAMES`` (legs → waist → head → arms).

Example::

    python legged_lab/scripts/pkl_to_npz_z2.py \\
        --input_pkl legged_lab/envs/dreame/datasets/pkl/run1_subject2.pkl \\
        --output_npz legged_lab/envs/dreame/datasets/npz/run1_subject2/motion.npz \\
        --headless --output_fps 50
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher

# GMR link_body_list[1:] → joint names (torso_link → waist_pitch_joint)
_GMR_JOINT_NAMES = [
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

parser = argparse.ArgumentParser(description="GMR Z2 pkl → motion.npz (Isaac replay).")
parser.add_argument("--input_pkl", type=str, required=True)
parser.add_argument(
    "--output_npz",
    type=str,
    default=None,
    help="Output .npz path (default: datasets/npz/<pkl_stem>/motion.npz).",
)
parser.add_argument("--input_fps", type=float, default=None, help="Fallback when pkl has no fps.")
parser.add_argument(
    "--output_fps",
    type=int,
    default=None,
    help="Output fps (default: same as pkl source fps).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_slerp

from legged_lab.assets.dreame_lite.z2 import Z2_CFG, Z2_URDF_JOINT_NAMES

GMR_TO_Z2_INDEX = [_GMR_JOINT_NAMES.index(name) for name in Z2_URDF_JOINT_NAMES]


def _load_pkl(path: str) -> dict:
    with open(path, "rb") as f:
        try:
            raw = pickle.load(f)
        except Exception:
            import joblib

            raw = joblib.load(path)
    if not isinstance(raw, dict):
        raise TypeError(f"Expected dict in pkl, got {type(raw)}")
    return raw


def _input_fps(motion: dict) -> float:
    if "fps" in motion:
        fps = motion["fps"]
        return float(fps.item() if hasattr(fps, "item") else fps)
    if "frame_rate" in motion:
        fps = motion["frame_rate"]
        return float(fps.item() if hasattr(fps, "item") else fps)
    if args_cli.input_fps is not None:
        return float(args_cli.input_fps)
    return 30.0


class PKLMotionLoader:
    def __init__(self, motion_data: dict, input_fps: float, output_fps: int, device: torch.device):
        self.input_dt = 1.0 / input_fps
        self.output_dt = 1.0 / output_fps
        self.device = device
        self.current_idx = 0

        root_pos = np.asarray(motion_data["root_pos"], dtype=np.float32)
        root_rot = np.asarray(motion_data["root_rot"], dtype=np.float32)
        dof = np.asarray(motion_data["dof_pos"], dtype=np.float32)
        if dof.shape[1] != 31:
            raise ValueError(f"Expected 31 DoF, got {dof.shape[1]}")
        dof = dof[:, GMR_TO_Z2_INDEX]

        self.motion_base_poss_input = torch.from_numpy(root_pos).to(device)
        self.motion_base_rots_input = torch.from_numpy(root_rot[:, [3, 0, 1, 2]]).to(device)  # xyzw → wxyz
        self.motion_dof_poss_input = torch.from_numpy(dof).to(device)

        self.input_frames = dof.shape[0]
        self.duration = self.input_frames * self.input_dt
        self._interpolate(output_fps)
        self._compute_velocities()

    def _interpolate(self, output_fps: int):
        times = torch.arange(0, self.duration, self.output_dt, device=self.device, dtype=torch.float32)
        self.output_frames = times.shape[0]
        phase = times / self.duration
        index_0 = (phase * (self.input_frames - 1)).floor().long()
        index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1, device=self.device))
        blend = phase * (self.input_frames - 1) - index_0

        def lerp(a, b):
            return a * (1 - blend.unsqueeze(-1)) + b * blend.unsqueeze(-1)

        self.motion_base_poss = lerp(self.motion_base_poss_input[index_0], self.motion_base_poss_input[index_1])
        self.motion_dof_poss = lerp(self.motion_dof_poss_input[index_0], self.motion_dof_poss_input[index_1])
        slerped = torch.zeros_like(self.motion_base_rots_input[: self.output_frames])
        for i in range(self.output_frames):
            slerped[i] = quat_slerp(
                self.motion_base_rots_input[index_0[i]],
                self.motion_base_rots_input[index_1[i]],
                blend[i].item(),
            )
        self.motion_base_rots = slerped

    def _compute_velocities(self):
        self.motion_base_lin_vels = torch.gradient(self.motion_base_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_dof_vels = torch.gradient(self.motion_dof_poss, spacing=self.output_dt, dim=0)[0]
        self.motion_base_ang_vels = self._so3_derivative(self.motion_base_rots, self.output_dt)

    @staticmethod
    def _so3_derivative(rotations: torch.Tensor, dt: float) -> torch.Tensor:
        q_prev, q_next = rotations[:-2], rotations[2:]
        q_rel = quat_mul(q_next, quat_conjugate(q_prev))
        omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
        return torch.cat([omega[:1], omega, omega[-1:]], dim=0)

    def get_next_state(self):
        i = self.current_idx
        state = (
            self.motion_base_poss[i : i + 1],
            self.motion_base_rots[i : i + 1],
            self.motion_base_lin_vels[i : i + 1],
            self.motion_base_ang_vels[i : i + 1],
            self.motion_dof_poss[i : i + 1],
            self.motion_dof_vels[i : i + 1],
        )
        self.current_idx += 1
        done = self.current_idx >= self.output_frames
        if done:
            self.current_idx = 0
        return state, done


@configclass
class ReplayZ2SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    robot: ArticulationCfg = Z2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot", actuators={})


def main():
    input_pkl = Path(args_cli.input_pkl).resolve()
    if args_cli.output_npz:
        output_npz = Path(args_cli.output_npz).resolve()
    else:
        stem = input_pkl.stem
        output_npz = (
            Path(__file__).resolve().parents[1]
            / "envs"
            / "dreame"
            / "datasets"
            / "npz"
            / stem
            / "motion.npz"
        )
    output_npz.parent.mkdir(parents=True, exist_ok=True)

    motion_data = _load_pkl(str(input_pkl))
    src_fps = _input_fps(motion_data)
    out_fps = int(args_cli.output_fps) if args_cli.output_fps is not None else int(round(src_fps))
    print(
        f"[pkl_to_npz_z2] {input_pkl.name}: {motion_data['dof_pos'].shape[0]} frames @ {src_fps:g} Hz → {out_fps} Hz",
        flush=True,
    )

    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 1.0 / out_fps
    sim = SimulationContext(sim_cfg)
    scene = InteractiveScene(ReplayZ2SceneCfg(num_envs=1, env_spacing=2.0))
    sim.reset()

    robot = scene["robot"]
    joint_ids = robot.find_joints(Z2_URDF_JOINT_NAMES, preserve_order=True)[0]

    loader = PKLMotionLoader(motion_data, src_fps, out_fps, sim.device)
    log = {k: [] for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")}
    n_out = loader.output_frames
    print(f"[pkl_to_npz_z2] Replaying {n_out} frames...")

    for _ in range(n_out):
        (base_pos, base_rot, base_lin_vel, base_ang_vel, dof_pos, dof_vel), _ = loader.get_next_state()

        root = robot.data.default_root_state.clone()
        root[:, :3] = base_pos
        root[:, :2] += scene.env_origins[:, :2]
        root[:, 3:7] = base_rot
        root[:, 7:10] = base_lin_vel
        root[:, 10:] = base_ang_vel
        robot.write_root_state_to_sim(root)

        jpos = robot.data.default_joint_pos.clone()
        jvel = robot.data.default_joint_vel.clone()
        jpos[:, joint_ids] = dof_pos
        jvel[:, joint_ids] = dof_vel
        robot.write_joint_state_to_sim(jpos, jvel)
        sim.render()
        scene.update(sim.get_physics_dt())

        log["joint_pos"].append(robot.data.joint_pos[0].cpu().numpy().copy())
        log["joint_vel"].append(robot.data.joint_vel[0].cpu().numpy().copy())
        log["body_pos_w"].append(robot.data.body_pos_w[0].cpu().numpy().copy())
        log["body_quat_w"].append(robot.data.body_quat_w[0].cpu().numpy().copy())
        log["body_lin_vel_w"].append(robot.data.body_lin_vel_w[0].cpu().numpy().copy())
        log["body_ang_vel_w"].append(robot.data.body_ang_vel_w[0].cpu().numpy().copy())

    out = {"fps": np.array([out_fps], dtype=np.float64)}
    for k in log:
        out[k] = np.stack(log[k], axis=0)
    out["joint_names"] = np.array(robot.joint_names, dtype=object)
    out["body_names"] = np.array(robot.body_names, dtype=object)
    out["policy_joint_names"] = np.array(Z2_URDF_JOINT_NAMES, dtype=object)

    np.savez(output_npz, **out)
    print(f"✅ Saved {output_npz}  T={out['joint_pos'].shape[0]}  policy_dof={len(Z2_URDF_JOINT_NAMES)}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
        os._exit(0)
