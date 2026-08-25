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

import argparse
import importlib
import os
import signal
import subprocess
import sys
from datetime import datetime

import numpy as np
import torch
from isaaclab.app import AppLauncher
# from isaaclab.assets.articulation import Articulation

from legged_lab.utils import task_registry
from rsl_rl.runners import AmpOnPolicyRunner, OnPolicyRunner

# local imports
import legged_lab.utils.cli_args as cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--extra_task_register",
    type=str,
    default=None,
    help="Optional module path that registers experiment-specific tasks.",
)
parser.add_argument("--cmd_vx", type=float, default=0.0, help="Fixed command linear x velocity.")
parser.add_argument("--cmd_vy", type=float, default=0.0, help="Fixed command linear y velocity.")
parser.add_argument("--cmd_wz", type=float, default=0.0, help="Fixed command yaw angular velocity.")
parser.add_argument("--duration_s", type=float, default=0.0, help="Play duration in seconds. 0 means run until window closes.")
parser.add_argument(
    "--log_joint_tn",
    action="store_true",
    default=False,
    help="Log env-0 joint velocity/torque and export TN curve plot.",
)
parser.add_argument(
    "--log-pelvis-rp",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Log env-0 pelvis roll/pitch and body-frame angular rates; export plot on exit (default: off).",
)
parser.add_argument(
    "--print-foot-force",
    type=int,
    nargs="?",
    const=10,
    default=0,
    metavar="N",
    help="Print env-0 foot contact force (world frame, N) every N env steps. 0=off. Default 10.",
)
parser.add_argument(
    "--print-feet-y-distance",
    type=int,
    nargs="?",
    const=10,
    default=0,
    metavar="N",
    help="Print env-0 feet_y_distance term |left_y-right_y-0.12| in body frame every N steps. 0=off. Default 10.",
)
parser.add_argument(
    "--print-downward-speed",
    "--print_downward_speed",
    type=int,
    nargs="?",
    const=10,
    default=0,
    metavar="N",
    dest="print_downward_speed",
    help="Print env-0 touchdown downward_speed=max(-vz,0) [m/s] on first-contact frames only. 0=off.",
)
parser.add_argument(
    "--follow-camera",
    action="store_true",
    default=False,
    help="Track viewport camera on env-0 robot root (GUI play only). Default: free camera.",
)
parser.add_argument(
    "--no-follow-camera",
    action="store_true",
    default=False,
    help=argparse.SUPPRESS,
)
parser.add_argument(
    "--video",
    action="store_true",
    default=False,
    help="Record viewport video to exported/videos/ (requires rendering; auto-enables cameras).",
)
parser.add_argument(
    "--video_fps",
    type=float,
    default=0.0,
    help="Output video FPS. 0 uses 1/env.step_dt (default).",
)
parser.add_argument(
    "--video_stride",
    type=int,
    default=1,
    help="Capture every N env steps (1=every step).",
)
parser.add_argument(
    "--terrain",
    type=str,
    default="plane",
    choices=("train", "plane", "gravel", "rough", "slope15_up", "slope15_down"),
    help="Play terrain: plane (default), train=use task cfg, gravel, rough, slope15_up, or slope15_down.",
)
parser.add_argument(
    "--terrain-rows",
    type=int,
    default=None,
    help="Override generator rows (only for --terrain gravel/rough).",
)
parser.add_argument(
    "--terrain-cols",
    type=int,
    default=None,
    help="Override generator cols (only for --terrain gravel/rough).",
)
parser.add_argument(
    "--terrain-diff-min",
    type=float,
    default=None,
    help="Override difficulty_range lower bound (gravel/rough only).",
)
parser.add_argument(
    "--terrain-diff-max",
    type=float,
    default=None,
    help="Override difficulty_range upper bound (gravel/rough only).",
)
parser.add_argument(
    "--terrain-curriculum",
    action="store_true",
    default=None,
    help="Force terrain curriculum on (gravel/rough only). Default: follow task cfg.",
)
parser.add_argument(
    "--no-terrain-curriculum",
    action="store_true",
    default=False,
    help="Force terrain curriculum off (gravel/rough only).",
)
parser.add_argument(
    "--terrain-init-level",
    type=int,
    default=None,
    help="Override max_init_terrain_level (gravel/rough only).",
)
parser.add_argument(
    "--force-terrain-level",
    type=int,
    default=None,
    help="Force all play envs onto an exact terrain row after scene creation. Use for level sweep videos.",
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# Start camera rendering
if "sensor" in args_cli.task:
    args_cli.enable_cameras = True
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab_rl.rsl_rl import export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

from legged_lab.envs import *  # noqa:F401, F403
from legged_lab.mdp.rewards import compute_feet_y_distance_parts, compute_touchdown_downward_speed_parts
from legged_lab.utils.cli_args import update_rsl_rl_cfg
import isaaclab.terrains as terrain_gen
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

from legged_lab.terrains import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG

if args_cli.extra_task_register:
    importlib.import_module(args_cli.extra_task_register)

_TERRAIN_PRESETS = {
    "gravel": GRAVEL_TERRAINS_CFG,
    "rough": ROUGH_TERRAINS_CFG,
}

_DEG_15_RAD = 15.0 * np.pi / 180.0
_SLOPE15_COMMON = dict(
    curriculum=False,
    size=(48.0, 8.0),
    border_width=5.0,
    num_rows=1,
    num_cols=8,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
)
_TERRAIN_PRESETS["slope15_up"] = TerrainGeneratorCfg(
    **_SLOPE15_COMMON,
    sub_terrains={
        "slope15_up": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=1.0,
            slope_range=(_DEG_15_RAD, _DEG_15_RAD),
            platform_width=2.0,
            border_width=0.25,
        )
    },
)
_TERRAIN_PRESETS["slope15_down"] = TerrainGeneratorCfg(
    **_SLOPE15_COMMON,
    sub_terrains={
        "slope15_down": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=1.0,
            slope_range=(_DEG_15_RAD, _DEG_15_RAD),
            platform_width=2.0,
            border_width=0.25,
        )
    },
)

_PLOT_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_joint_tn_from_csv.py")
_PELVIS_RP_PLOT_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_pelvis_rp_from_csv.py")


def _viewport_resolution_from_env() -> tuple[int, int] | None:
    raw = os.getenv("LEGGED_LAB_VIEWPORT_RES")
    if not raw:
        return None
    try:
        width_str, height_str = raw.lower().replace(" ", "").split("x", maxsplit=1)
        width = int(width_str)
        height = int(height_str)
    except (TypeError, ValueError):
        print(f"[WARN] Ignore invalid LEGGED_LAB_VIEWPORT_RES={raw!r}; expected WIDTHxHEIGHT.", flush=True)
        return None
    if width <= 0 or height <= 0:
        print(f"[WARN] Ignore non-positive LEGGED_LAB_VIEWPORT_RES={raw!r}.", flush=True)
        return None
    return (width, height)


def _try_set_viewport_resolution() -> None:
    resolution = _viewport_resolution_from_env()
    if resolution is None:
        return
    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is None:
            print("[WARN] Active viewport not available; skip LEGGED_LAB_VIEWPORT_RES override.", flush=True)
            return
        width, height = resolution
        if hasattr(viewport, "set_texture_resolution"):
            viewport.set_texture_resolution((width, height))
        elif hasattr(viewport, "set_resolution"):
            viewport.set_resolution((width, height))
        else:
            print("[WARN] Active viewport has no known resolution setter; skip override.", flush=True)
            return
        print(f"[INFO] Active viewport resolution set to {width}x{height} via LEGGED_LAB_VIEWPORT_RES.", flush=True)
    except Exception as exc:
        print(f"[WARN] Failed to apply LEGGED_LAB_VIEWPORT_RES override: {exc}", flush=True)


def _pelvis_roll_pitch_from_quat_wxyz(quat_wxyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract roll/pitch (rad) from root quaternion (w, x, y, z), matching dreame_env AMP convention."""
    qw, qx, qy, qz = quat_wxyz[..., 0], quat_wxyz[..., 1], quat_wxyz[..., 2], quat_wxyz[..., 3]
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = torch.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = torch.asin(torch.clamp(sinp, -1.0, 1.0))
    return roll, pitch


def _sample_pelvis_rp(env) -> tuple[float, float, float, float]:
    quat_w = env.robot.data.root_link_quat_w[0]
    ang_vel_b = env.robot.data.root_ang_vel_b[0]
    roll, pitch = _pelvis_roll_pitch_from_quat_wxyz(quat_w)
    return (
        float(roll.item()),
        float(pitch.item()),
        float(ang_vel_b[0].item()),
        float(ang_vel_b[1].item()),
    )


def export_pelvis_rp_logs(
    export_model_dir: str,
    pelvis_rp_log: list[tuple[float, float, float, float, float]],
    exported: list[bool],
) -> str | None:
    """Write pelvis roll/pitch CSV/NPZ and spawn a subprocess to render PNG."""
    if exported[0] or not pelvis_rp_log:
        return None
    exported[0] = True

    out_dir = os.path.join(export_model_dir, f"pelvis_rp_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    times = np.array([x[0] for x in pelvis_rp_log], dtype=np.float64)
    roll = np.array([x[1] for x in pelvis_rp_log], dtype=np.float64)
    pitch = np.array([x[2] for x in pelvis_rp_log], dtype=np.float64)
    roll_rate = np.array([x[3] for x in pelvis_rp_log], dtype=np.float64)
    pitch_rate = np.array([x[4] for x in pelvis_rp_log], dtype=np.float64)

    csv_path = os.path.join(out_dir, "pelvis_rp_timeseries.csv")
    header = "time_s,pelvis_roll_rad,pelvis_pitch_rad,pelvis_roll_rate_rad_s,pelvis_pitch_rate_rad_s"
    data = np.column_stack([times, roll, pitch, roll_rate, pitch_rate])
    np.savetxt(csv_path, data, delimiter=",", header=header, comments="")

    npz_path = os.path.join(out_dir, "pelvis_rp_timeseries.npz")
    np.savez(
        npz_path,
        time_s=times,
        pelvis_roll_rad=roll,
        pelvis_pitch_rad=pitch,
        pelvis_roll_rate_rad_s=roll_rate,
        pelvis_pitch_rate_rad_s=pitch_rate,
    )

    print(f"[INFO] Pelvis RP timeseries CSV: {csv_path}", flush=True)
    print(f"[INFO] Pelvis RP timeseries NPZ: {npz_path}", flush=True)
    print(f"[INFO] Rendering pelvis RP figure in subprocess -> {out_dir}", flush=True)

    proc = subprocess.run(
        [sys.executable, _PELVIS_RP_PLOT_SCRIPT, "--input", out_dir],
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.returncode != 0:
        print(f"[WARN] Pelvis RP figure subprocess exit {proc.returncode}", flush=True)
        if proc.stderr:
            print(proc.stderr, end="", flush=True)
        try:
            from legged_lab.scripts.plot_pelvis_rp_from_csv import save_pelvis_rp_figures

            save_pelvis_rp_figures(out_dir, times, roll, pitch, roll_rate, pitch_rate)
        except Exception as e:
            print(f"[WARN] In-process pelvis RP figure export also failed: {e}", flush=True)
    else:
        print(f"[INFO] Pelvis RP figure saved under: {out_dir}", flush=True)

    return out_dir


def export_joint_tn_logs(
    export_model_dir: str,
    joint_tn_log: list[tuple[float, np.ndarray, np.ndarray]],
    joint_names: list[str],
    exported: list[bool],
) -> str | None:
    """Write CSV/NPZ and spawn a subprocess to render PNGs (safe while Isaac is shutting down)."""
    if exported[0] or not joint_tn_log:
        return None
    exported[0] = True

    out_dir = os.path.join(export_model_dir, f"tn_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    times = np.array([x[0] for x in joint_tn_log], dtype=np.float64)
    vel = np.stack([x[1] for x in joint_tn_log], axis=0)
    tau = np.stack([x[2] for x in joint_tn_log], axis=0)

    csv_path = os.path.join(out_dir, "joint_tn_timeseries.csv")
    header_cols = ["time_s"]
    for jn in joint_names:
        header_cols.append(f"vel__{jn}")
    for jn in joint_names:
        header_cols.append(f"tau__{jn}")
    data = np.concatenate([times[:, None], vel, tau], axis=1)
    np.savetxt(csv_path, data, delimiter=",", header=",".join(header_cols), comments="")

    npz_path = os.path.join(out_dir, "joint_tn_timeseries.npz")
    np.savez(npz_path, time_s=times, joint_vel=vel, joint_tau=tau, joint_names=np.array(joint_names))

    # Per-joint equivalent thermal torque proxy: RMS(tau) = sqrt(mean(tau^2)).
    tau_rms = np.sqrt(np.mean(np.square(tau), axis=0))
    rms_csv_path = os.path.join(out_dir, "joint_tau_rms_summary.csv")
    rms_data = np.column_stack([np.array(joint_names, dtype=object), tau_rms.astype(np.float64)])
    np.savetxt(
        rms_csv_path,
        rms_data,
        delimiter=",",
        header="joint_name,tau_rms",
        comments="",
        fmt=["%s", "%.10f"],
    )

    print(f"[INFO] Joint timeseries CSV: {csv_path}", flush=True)
    print(f"[INFO] Joint timeseries NPZ: {npz_path}", flush=True)
    print(f"[INFO] Joint torque RMS CSV: {rms_csv_path}", flush=True)
    print(f"[INFO] Rendering TN figures in subprocess -> {out_dir}", flush=True)

    proc = subprocess.run(
        [sys.executable, _PLOT_SCRIPT, "--input", out_dir],
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout, end="", flush=True)
    if proc.returncode != 0:
        print(f"[WARN] Figure subprocess exit {proc.returncode}", flush=True)
        if proc.stderr:
            print(proc.stderr, end="", flush=True)
        try:
            from legged_lab.scripts.plot_joint_tn_from_csv import save_joint_tn_figures

            save_joint_tn_figures(out_dir, times, vel, tau, joint_names)
        except Exception as e:
            print(f"[WARN] In-process figure export also failed: {e}", flush=True)
    else:
        print(f"[INFO] Figures saved under: {out_dir}", flush=True)

    return out_dir


def _disable_play_randomization(env_cfg) -> None:
    """Turn off domain randomization and curricula for deterministic play/eval."""
    env_cfg.noise.add_noise = False
    env_cfg.scene.height_scanner.drift_range = (0.0, 0.0)

    if hasattr(env_cfg, "enable_reward_weight_curriculum"):
        env_cfg.enable_reward_weight_curriculum = False

    if hasattr(env_cfg, "commands"):
        env_cfg.commands.enable_lin_vel_x_curriculum = False
        env_cfg.commands.rel_standing_envs = 0.0
        env_cfg.commands.rel_heading_envs = 0.0
        env_cfg.commands.rel_turn_in_place_envs = 0.0

    tg = getattr(env_cfg.scene, "terrain_generator", None)
    if tg is not None:
        tg.curriculum = False

    domain_rand = env_cfg.domain_rand
    domain_rand.action_delay.enable = False
    domain_rand.joint_obs_delay.enable = False

    imu_cfg = getattr(domain_rand, "imu_offset", None)
    if imu_cfg is not None:
        imu_cfg.enable = False

    ub_cfg = getattr(domain_rand, "upper_body_disturbance", None)
    if ub_cfg is not None:
        ub_cfg.enable = False
        if hasattr(ub_cfg, "enable_arm_openness_curriculum"):
            ub_cfg.enable_arm_openness_curriculum = False

    events = domain_rand.events
    for name in (
        "physics_material",
        "add_base_mass",
        "arm_payload_mass",
        "randomize_pd_gains",
        "inertias",
        "joint_default",
        "push_robot",
    ):
        if hasattr(events, name):
            setattr(events, name, None)

    reset_base = getattr(events, "reset_base", None)
    if reset_base is not None:
        reset_base.params["pose_range"] = {k: (0.0, 0.0) for k in reset_base.params["pose_range"]}
        reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in reset_base.params["velocity_range"]}

    reset_joints = getattr(events, "reset_robot_joints", None)
    if reset_joints is not None:
        params = reset_joints.params
        func_name = getattr(reset_joints.func, "__name__", "")
        if "scale" in func_name:
            params["position_range"] = (1.0, 1.0)
        else:
            params["position_range"] = (0.0, 0.0)
        if "velocity_range" in params:
            params["velocity_range"] = (0.0, 0.0)


def _configure_play_terrain(env_cfg, args_cli) -> None:
    """Apply play CLI terrain options to env scene config."""
    if args_cli.terrain == "train":
        scene = env_cfg.scene
        if scene.terrain_type == "generator" and scene.terrain_generator is not None:
            tg = scene.terrain_generator
            if args_cli.terrain_init_level is not None:
                scene.max_init_terrain_level = args_cli.terrain_init_level
            if args_cli.terrain_rows is not None:
                tg.num_rows = args_cli.terrain_rows
            if args_cli.terrain_cols is not None:
                tg.num_cols = args_cli.terrain_cols
            if args_cli.no_terrain_curriculum:
                tg.curriculum = False
            elif args_cli.terrain_curriculum:
                tg.curriculum = True
            if args_cli.terrain_diff_min is not None or args_cli.terrain_diff_max is not None:
                lo = args_cli.terrain_diff_min if args_cli.terrain_diff_min is not None else tg.difficulty_range[0]
                hi = args_cli.terrain_diff_max if args_cli.terrain_diff_max is not None else tg.difficulty_range[1]
                tg.difficulty_range = (lo, hi)
        if scene.terrain_type == "generator" and scene.terrain_generator is not None:
            tg = scene.terrain_generator
            print(
                f"[INFO] Play terrain=train (from task cfg): "
                f"type=generator, grid={tg.num_rows}x{tg.num_cols}, "
                f"curriculum={tg.curriculum}, "
                f"difficulty={tuple(tg.difficulty_range)}, "
                f"init_level={scene.max_init_terrain_level}",
                flush=True,
            )
        else:
            print(f"[INFO] Play terrain=train (from task cfg): type={scene.terrain_type}", flush=True)
        return

    if args_cli.terrain == "plane":
        env_cfg.scene.terrain_type = "plane"
        env_cfg.scene.terrain_generator = None
        print("[INFO] Play terrain=plane", flush=True)
        return

    env_cfg.scene.terrain_type = "generator"
    env_cfg.scene.terrain_generator = _TERRAIN_PRESETS[args_cli.terrain]
    tg = env_cfg.scene.terrain_generator
    if args_cli.terrain_init_level is not None:
        env_cfg.scene.max_init_terrain_level = args_cli.terrain_init_level
    if args_cli.terrain_rows is not None:
        tg.num_rows = args_cli.terrain_rows
    if args_cli.terrain_cols is not None:
        tg.num_cols = args_cli.terrain_cols
    if args_cli.no_terrain_curriculum:
        tg.curriculum = False
    elif args_cli.terrain_curriculum:
        tg.curriculum = True
    if args_cli.terrain_diff_min is not None or args_cli.terrain_diff_max is not None:
        lo = args_cli.terrain_diff_min if args_cli.terrain_diff_min is not None else tg.difficulty_range[0]
        hi = args_cli.terrain_diff_max if args_cli.terrain_diff_max is not None else tg.difficulty_range[1]
        tg.difficulty_range = (lo, hi)
    print(
        f"[INFO] Play terrain={args_cli.terrain}: "
        f"grid={tg.num_rows}x{tg.num_cols}, "
        f"difficulty={tuple(tg.difficulty_range)}, "
        f"curriculum={tg.curriculum}, init_level={env_cfg.scene.max_init_terrain_level}",
        flush=True,
    )


def _force_play_terrain_level(env, level: int | None) -> None:
    """Force all play envs to one terrain row for deterministic level-sweep videos."""
    if level is None:
        return
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None or not hasattr(terrain, "terrain_levels") or not hasattr(terrain, "terrain_origins"):
        raise RuntimeError("--force-terrain-level requires generated terrain with terrain_levels/terrain_origins")
    terrain_origins = terrain.terrain_origins
    num_rows = int(terrain_origins.shape[0])
    if level < 0 or level >= num_rows:
        raise ValueError(f"--force-terrain-level {level} outside terrain rows [0, {num_rows - 1}]")
    terrain.terrain_levels[:] = int(level)
    terrain_types = getattr(terrain, "terrain_types", None)
    if terrain_types is None:
        terrain_types = torch.zeros_like(terrain.terrain_levels)
    max_type = int(terrain_origins.shape[1]) - 1
    terrain_types = torch.clamp(terrain_types.to(device=terrain.terrain_levels.device, dtype=torch.long), 0, max_type)
    forced_origins = terrain_origins[terrain.terrain_levels.long(), terrain_types].to(env.scene.env_origins.device)
    env.scene.env_origins[:] = forced_origins
    if hasattr(terrain, "env_origins"):
        terrain.env_origins[:] = forced_origins.to(terrain.env_origins.device)
    unique_levels = sorted(int(v) for v in torch.unique(terrain.terrain_levels).detach().cpu().tolist())
    print(f"[INFO] Forced play terrain level={level}; unique terrain_levels={unique_levels}", flush=True)


def play():
    runner: OnPolicyRunner
    env_cfg: BaseEnvCfg  # noqa:F405

    env_class_name = args_cli.task
    env_cfg, agent_cfg = task_registry.get_cfgs(env_class_name)

    env_cfg.scene.max_episode_length_s = 400.0
    env_cfg.scene.num_envs = 50
    env_cfg.scene.env_spacing = 2.5
    env_cfg.commands.heading_command = False
    env_cfg.commands.resampling_time_range = (1e9, 1e9)
    env_cfg.commands.ranges.lin_vel_x = (args_cli.cmd_vx, args_cli.cmd_vx)
    env_cfg.commands.ranges.lin_vel_y = (args_cli.cmd_vy, args_cli.cmd_vy)
    env_cfg.commands.ranges.ang_vel_z = (args_cli.cmd_wz, args_cli.cmd_wz)
    _configure_play_terrain(env_cfg, args_cli)
    _disable_play_randomization(env_cfg)
    print("[INFO] Play: all domain randomization and curricula disabled.", flush=True)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = update_rsl_rl_cfg(agent_cfg, args_cli)
    if getattr(args_cli, "device", None) is not None:
        env_cfg.device = args_cli.device
        agent_cfg.device = args_cli.device
    env_cfg.scene.seed = agent_cfg.seed
    print(f"[INFO] Play env_cfg.device={env_cfg.device}, agent_cfg.device={agent_cfg.device}", flush=True)

    env_class = task_registry.get_task_class(env_class_name)
    env = env_class(env_cfg, args_cli.headless)
    _force_play_terrain_level(env, args_cli.force_terrain_level)

    viewport_camera = None
    follow_camera = (args_cli.follow_camera or args_cli.video) and (not args_cli.no_follow_camera)
    follow_camera = follow_camera and (not args_cli.headless or args_cli.video)
    if follow_camera:
        from isaaclab.envs import ViewerCfg
        from isaaclab.envs.ui import ViewportCameraController

        # Offsets from robot root: farther / higher so the full humanoid stays in frame.
        viewer_cfg = ViewerCfg(
            eye=(-7.5, 3.5, 3.2),
            lookat=(0.5, 0.0, 0.85),
            origin_type="asset_root",
            asset_name="robot",
            env_index=0,
        )
        viewport_camera = ViewportCameraController(env, viewer_cfg)
        print("[INFO] Viewport camera follows env-0 robot root (omit --follow-camera for free view).")
    if args_cli.video:
        _try_set_viewport_resolution()

    log_root_path = os.path.join("logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)
    print(f"[INFO] Loading resume_path from directory: {resume_path}")
    runner_class: OnPolicyRunner | AmpOnPolicyRunner = eval(agent_cfg.runner_class_name)
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.load(resume_path, load_optimizer=False)

    policy = runner.get_inference_policy(device=env.device)

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(runner.alg.policy, runner.obs_normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(
        runner.alg.policy, normalizer=runner.obs_normalizer, path=export_model_dir, filename="policy.onnx"
    )

    video_recorder = None
    video_exported = [False]
    video_path = ""
    if args_cli.video:
        from legged_lab.scripts.play_video_recorder import PlayVideoRecorder, default_video_path

        video_fps = args_cli.video_fps if args_cli.video_fps > 0 else 1.0 / float(env.step_dt)
        video_path = default_video_path(export_model_dir)
        video_recorder = PlayVideoRecorder(fps=video_fps, stride=args_cli.video_stride)
        print(
            f"[INFO] Recording viewport video -> {video_path} "
            f"(fps={video_fps:.2f}, stride={args_cli.video_stride})",
            flush=True,
        )

    def _flush_play_video() -> None:
        if video_recorder is not None and not video_exported[0] and video_recorder.num_frames > 0:
            video_exported[0] = True
            video_recorder.save(video_path)

    print("policy.onnx in ",export_model_dir)
    print(
        f"[INFO] fixed command set to vx={args_cli.cmd_vx:.3f}, vy={args_cli.cmd_vy:.3f}, wz={args_cli.cmd_wz:.3f}"
    )

    # if not args_cli.headless:
    #     from legged_lab.utils.keyboard import Keyboard

    #     keyboard = Keyboard(env)  # noqa:F841
    
    gamepad = None
    if not args_cli.headless:
        from legged_lab.utils.joystick import Gamepad

        try:
            gamepad = Gamepad(env)
        except RuntimeError as e:
            print(f"[WARN] Gamepad disabled: {e}")

    if args_cli.log_pelvis_rp:
        print("[INFO] Logging env-0 pelvis roll/pitch + body-frame angular rates (export on exit).", flush=True)

    obs, _ = env.get_observations()
    if gamepad is not None:
        gamepad.advance()

    play_step = 0
    max_steps = 0
    if args_cli.duration_s > 0:
        max_steps = int(round(args_cli.duration_s / float(env.step_dt)))
        print(f"[INFO] duration={args_cli.duration_s:.2f}s, step_dt={env.step_dt:.6f}, max_steps={max_steps}")

    joint_tn_log: list[tuple[float, np.ndarray, np.ndarray]] = []
    pelvis_rp_log: list[tuple[float, float, float, float, float]] = []
    # Map logged joint indices to the simulator's actual joint-name table.
    # NOTE: env.urdf_joint_ids are simulator joint IDs, not positional indices in cfg name list.
    joint_names = [env.robot.joint_names[i] for i in env.urdf_joint_ids]

    def _get_joint_torque_slice() -> torch.Tensor:
        # Use physically applied torque for TN logging.
        # computed_torque can be pre-saturation controller demand and may exceed limits.
        return env.robot.data.applied_torque[:, env.urdf_joint_ids]
    print_foot_force_every = getattr(args_cli, "print_foot_force", 0)
    print_feet_y_distance_every = getattr(args_cli, "print_feet_y_distance", 0)
    print_downward_speed_every = args_cli.print_downward_speed
    if print_downward_speed_every > 0:
        print("[INFO] Printing touchdown downward_speed on first-contact frames (L/R feet).")

    joint_tn_exported = [False]
    pelvis_rp_exported = [False]

    def _flush_joint_tn_logs() -> None:
        if args_cli.log_joint_tn:
            export_joint_tn_logs(export_model_dir, joint_tn_log, joint_names, joint_tn_exported)

    def _flush_pelvis_rp_logs() -> None:
        if args_cli.log_pelvis_rp:
            export_pelvis_rp_logs(export_model_dir, pelvis_rp_log, pelvis_rp_exported)

    if args_cli.log_joint_tn or args_cli.log_pelvis_rp or args_cli.video:

        def _signal_export_all(signum, frame):
            print(f"\n[INFO] Signal {signum} received — exporting play logs before exit.", flush=True)
            _flush_joint_tn_logs()
            _flush_pelvis_rp_logs()
            _flush_play_video()

        for _sig in (signal.SIGINT, signal.SIGTERM, signal.SIGQUIT):
            try:
                signal.signal(_sig, _signal_export_all)
            except (ValueError, OSError):
                pass

    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)
                # Apply gamepad after step so the command written here is what the next obs uses
                # (env builds observations at the end of step from command_generator.command).
                if gamepad is not None:
                    gamepad.advance()
                play_step += 1
                if print_feet_y_distance_every > 0 and play_step % print_feet_y_distance_every == 0:
                    y_distance_b, left_y, right_y, y_sep = compute_feet_y_distance_parts(env)
                    cmd_y = float(env.command_generator.command[0, 1].item())
                    y_vel_flag = abs(cmd_y) < 0.1
                    head_line = ""
                    if len(getattr(env.cfg.robot, "urdf_joint_names", None) or []) == 31:
                        head_ids, _ = env.robot.find_joints(
                            ["head_pitch_joint", "head_yaw_joint"], preserve_order=True
                        )
                        hp = env.robot.data.joint_pos[0, head_ids]
                        head_line = f" head_joint_pos={[float(x) for x in hp.cpu().tolist()]}"
                    print(
                        f"[feet_y_distance] step={play_step} "
                        f"y_distance_b={float(y_distance_b[0].item()):.4f} "
                        f"(left_y={float(left_y[0].item()):.4f} right_y={float(right_y[0].item()):.4f} "
                        f"y_sep={float(y_sep[0].item()):.4f} target=0.12) "
                        f"cmd_vy={cmd_y:.3f} reward_active={y_vel_flag}{head_line}"
                    )
                if print_foot_force_every > 0 and play_step % print_foot_force_every == 0:
                    f_w = env.contact_sensor.data.net_forces_w[0, env.feet_cfg.body_ids, :]
                    fz = f_w[:, 2]
                    if torch.abs(fz).max() > 300.0:
                        fn = torch.linalg.norm(f_w, dim=-1)
                        print(
                            f"[foot_force] step={play_step} F_N (world) [N]: {f_w.detach().cpu().tolist()} "
                            f"|Fz|: {fz.detach().cpu().tolist()} |F|: {fn.detach().cpu().tolist()}"
                        )
                if print_downward_speed_every > 0:
                    landing_window, swing_mask, toe_down, heel_down, toe_peak, heel_peak, heel_gap = (
                        compute_touchdown_downward_speed_parts(env)
                    )
                    active = landing_window[0] | swing_mask[0]
                    if active.any():
                        foot_labels = ("L", "R")
                        hits = []
                        for i in range(active.shape[0]):
                            if active[i]:
                                phase = "swing" if swing_mask[0, i] else "land"
                                hits.append(
                                    f"{foot_labels[i]}({phase}): toe={toe_down[0, i].item():.3f} "
                                    f"heel={heel_down[0, i].item():.3f} "
                                    f"peak_t={toe_peak[0, i].item():.3f} "
                                    f"peak_h={heel_peak[0, i].item():.3f} "
                                    f"heel_gap={heel_gap[0, i].item()*1000:.1f}mm"
                                )
                        print(f"[touchdown_speed] step={play_step} " + " | ".join(hits))
                if args_cli.log_joint_tn:
                    t = play_step * float(env.step_dt)
                    jvel = env.robot.data.joint_vel[0, env.urdf_joint_ids].detach().cpu().numpy().copy()
                    jtau = _get_joint_torque_slice()[0].detach().cpu().numpy().copy()
                    joint_tn_log.append((t, jvel, jtau))
                if args_cli.log_pelvis_rp:
                    t = play_step * float(env.step_dt)
                    roll, pitch, roll_rate, pitch_rate = _sample_pelvis_rp(env)
                    pelvis_rp_log.append((t, roll, pitch, roll_rate, pitch_rate))

                if video_recorder is not None:
                    env.sim.render()
                    video_recorder.capture()

                if max_steps > 0 and play_step >= max_steps:
                    print(
                        f"[INFO] Reached target duration {args_cli.duration_s:.2f}s. "
                        "Exporting logs now (do not Ctrl+C until finished).",
                        flush=True,
                    )
                    _flush_joint_tn_logs()
                    _flush_pelvis_rp_logs()
                    _flush_play_video()
                    break
    finally:
        _flush_joint_tn_logs()
        _flush_pelvis_rp_logs()
        _flush_play_video()

    if viewport_camera is not None:
        del viewport_camera


if __name__ == "__main__":
    play()
    simulation_app.close()
