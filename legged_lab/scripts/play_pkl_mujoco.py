"""Kinematic replay of GMR-retarget mocap PKLs on the Dreame MuJoCo model.

Loads motion `.pkl` files (pickle or joblib), auto-detects the robot from each
``dof_pos`` width, loads the matching MJCF, and drives the model through the
mocap frames by writing the floating-base pose + joint angles straight into
``qpos`` and calling ``mj_forward`` (NO dynamics — the robot cannot fall, it
just plays back the mocap exactly). Loops each clip until ``--per-clip``
seconds elapse, then advances. PKLs for different robots are grouped and the
matching model is reloaded between groups.

DoF → robot:
    31  →  Z2 (MagicBotZ2_hosted.xml); pkl dof is GMR order, reordered to URDF.
    23  →  Z1 23-DoF (MagicBotZ1_23dof_20260325.xml); pkl dof already URDF order.

Quaternions in the PKLs are XYZW (verified against gmr_data_conversion.py);
MuJoCo wants WXYZ.

Usage:
    python legged_lab/scripts/play_pkl_mujoco.py --pkl a.pkl b.pkl c.pkl
    python legged_lab/scripts/play_pkl_mujoco.py --pkl a.pkl --per-clip 30 --speed 0.5
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
_ASSET = REPO_ROOT / "legged_lab" / "assets" / "dreame_lite"

# --- Z2 GMR→URDF joint reorder (mirrors gmr_data_conversion.py) ---------------
_GMR_JOINT_NAMES_Z2 = [
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "head_pitch_joint", "head_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
_Z2_URDF_JOINT_NAMES = [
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
GMR_TO_Z2_INDEX = np.array([_GMR_JOINT_NAMES_Z2.index(n) for n in _Z2_URDF_JOINT_NAMES])

_Z1_23DOF_JOINT_NAMES = [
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


def _load_motion(path: Path) -> dict:
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            import joblib
            return joblib.load(path)


def _normalize(raw: dict) -> dict:
    d = dict(raw)
    if "root_pos" not in d and "BASE_POS" in d:
        d["root_pos"] = d["BASE_POS"]
    if "dof_pos" not in d and "JOINT_POS" in d:
        d["dof_pos"] = d["JOINT_POS"]
    if "root_rot" not in d and "BASE_ROT" in d:
        d["root_rot"] = d["BASE_ROT"]
    return d


def _ensure_floor(xml_path: Path) -> str:
    """Return a path to XML text with a floor plane + sun light; writes a sibling file if injecting."""
    text = xml_path.read_text(encoding="utf-8")
    if 'name="floor"' in text:
        return str(xml_path)
    inject = (
        '    <geom name="floor" type="plane" size="0 0 30" pos="0 0 0" '
        'rgba="0.18 0.20 0.24 1" friction="1.2 0.05 0.01"/>\n'
        '    <light name="sun" directional="true" pos="0 0 4" dir="0.1 0.2 -1" '
        'diffuse="0.9 0.9 0.9" specular="0.15 0.15 0.15"/>\n'
    )
    idx = text.find("<worldbody>")
    if idx == -1:
        return str(xml_path)
    cut = idx + len("<worldbody>\n")
    out = xml_path.with_suffix(".floored.xml")
    out.write_text(text[:cut] + inject + text[cut:], encoding="utf-8")
    return str(out)


def _resolve_robot(dof_width: int) -> tuple[str, Path, np.ndarray | None, list[str]]:
    """Return (robot_name, mjcf_path, dof_reorder_index_or_None, joint_name_list)."""
    if dof_width == 31:
        return "Z2 (31-DoF)", _ASSET / "z2" / "mjcf" / "MagicBotZ2_hosted.xml", GMR_TO_Z2_INDEX, _Z2_URDF_JOINT_NAMES
    if dof_width == 23:
        return "Z1 (23-DoF)", _ASSET / "dreame_z1" / "mjcf" / "MagicBotZ1_23dof_20260325.xml", None, _Z1_23DOF_JOINT_NAMES
    raise ValueError(f"Cannot infer robot from dof_pos width={dof_width} (expected 23 or 31).")


def _build_qposadr(model, joint_names: list[str]) -> dict:
    import mujoco
    mp = {}
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            avail = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
            raise RuntimeError(f"Joint '{name}' not in model. Model joints: {avail}")
        mp[name] = int(model.jnt_qposadr[jid])
    return mp


def play_clip(model, data, viewer, pkl_path: Path, qposadr: dict, joint_names: list[str],
              reorder: np.ndarray | None, per_clip: float, speed: float) -> None:
    import mujoco

    raw = _normalize(_load_motion(pkl_path))
    root_pos = np.asarray(raw["root_pos"], dtype=np.float64)
    root_rot_xyzw = np.asarray(raw["root_rot"], dtype=np.float64)
    dof_pos = np.asarray(raw["dof_pos"], dtype=np.float64)
    n = root_pos.shape[0]
    fps = float(raw.get("fps") or raw.get("frame_rate") or 30.0)
    dt = 1.0 / (fps * max(speed, 1e-6))

    dof_apply = dof_pos[:, reorder] if reorder is not None else dof_pos
    if dof_apply.shape[1] != len(joint_names):
        raise ValueError(f"{pkl_path.name}: applied dof {dof_apply.shape[1]} != model joints {len(joint_names)}")

    # Precompute per-joint qpos addresses for a fast write each frame.
    addr = np.array([qposadr[name] for name in joint_names], dtype=np.int32)
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    print(
        f"\n>> {pkl_path.name}\n"
        f"    frames={n}  fps={fps:g}  duration={n/fps:.1f}s  "
        f"root_z=[{root_pos[:,2].min():.3f},{root_pos[:,2].max():.3f}]  "
        f"xy=[{root_pos[:,0].min():.1f}..{root_pos[:,0].max():.1f}] x "
        f"[{root_pos[:,1].min():.1f}..{root_pos[:,1].max():.1f}]"
    )

    frame_i = 0
    started = time.perf_counter()
    next_render = started
    while (time.perf_counter() - started) < per_clip:
        if not _viewer_alive(viewer):
            return
        f = frame_i % n
        data.qpos[0:3] = root_pos[f]
        data.qpos[3:7] = root_rot_xyzw[f, [3, 0, 1, 2]]  # xyzw → wxyz
        data.qpos[addr] = dof_apply[f]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        if viewer is not None:
            if pelvis_id >= 0:
                viewer.cam.lookat[:] = data.xpos[pelvis_id]
            viewer.render()
        frame_i += 1
        next_render += dt
        slack = next_render - time.perf_counter()
        if slack > 0:
            time.sleep(slack)


def _viewer_alive(v) -> bool:
    """mujoco-python-viewer exposes is_running as a property in some versions, a method in others."""
    if v is None:
        return True
    isr = getattr(v, "is_running", None)
    if callable(isr):
        return bool(isr())
    if isinstance(isr, bool):
        return isr
    return True


def _open_viewer(model, data):
    import mujoco_viewer
    v = mujoco_viewer.MujocoViewer(model, data)
    # Chase cam: follow pelvis xy, fixed offset.
    try:
        v.cam.distance = 3.2
        v.cam.elevation = -18
        v.cam.azimuth = 90
    except Exception:
        pass
    return v


def main() -> None:
    import mujoco

    ap = argparse.ArgumentParser(description="Kinematic replay of mocap PKLs in MuJoCo.")
    ap.add_argument("--pkl", nargs="+", required=True, type=Path, help="One or more motion .pkl files (played in order).")
    ap.add_argument("--per-clip", type=float, default=15.0, help="Seconds to loop each clip before advancing (default 15).")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default 1.0).")
    ap.add_argument("--no-viewer", action="store_true", help="Headless sanity pass (no window).")
    args = ap.parse_args()

    # Group PKLs by robot (dof width) so we reload the right model per group.
    groups: dict[int, list[Path]] = {}
    for pkl in args.pkl:
        w = int(np.asarray(_normalize(_load_motion(pkl))["dof_pos"]).shape[1])
        groups.setdefault(w, []).append(pkl)

    for width, pkls in groups.items():
        robot_name, mjcf_path, reorder, joint_names = _resolve_robot(width)
        xml = _ensure_floor(mjcf_path)
        print(f"\n[model] {robot_name}  <-  {Path(xml).name}  (clips: {[p.name for p in pkls]})")
        model = mujoco.MjModel.from_xml_path(xml)
        data = mujoco.MjData(model)
        qposadr = _build_qposadr(model, joint_names)

        viewer = None if args.no_viewer else _open_viewer(model, data)
        try:
            for pkl in pkls:
                play_clip(model, data, viewer, pkl, qposadr, joint_names, reorder, args.per_clip, args.speed)
        finally:
            if viewer is not None:
                viewer.close()

    print("\n[play_pkl_mujoco] done.")


if __name__ == "__main__":
    main()
