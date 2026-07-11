#!/usr/bin/env python3
"""Tkinter-hosted MuJoCo browser for local MagicBot XS PKL motion clips.

Renders one selected clip offscreen with MuJoCo and shows it inside a Tkinter
window. The left panel lists all `.pkl` files under a folder, defaulting to the
shared `pkl_xs` clip set. This is the 15-DoF XS sibling of
`magicbot_amp_mjlab/scripts/z1/vis_pkl_dataset_labeled.py` (Z1, 24-DoF).

The XS model is the generated floating-base MJCF
(`mjcf/MagicBot_XS_floating.xml`) so the walk translates across the ground.
This script is self-contained: it reads each pkl directly with `pickle` (no
`general_motion_retargeting` dependency) and applies the pkl's xyzw->wxyz root
quaternion conversion before writing MuJoCo qpos.

Controls:
  Space        pause / resume
  Left / Right previous / next clip
  Up / Down    step frame while paused
  Home / End   first / last clip
  R            restart current clip
  S            toggle raw vs smoothed (only if --smooth given)
  Q / Esc      quit

Usage:
  python vis_pkl_dataset_xs.py
  python vis_pkl_dataset_xs.py --pkl_folder <dir> --mjcf <path.xml>
  python vis_pkl_dataset_xs.py --loop_each
  # preview-only cleanup (does NOT modify the pkl):
  python vis_pkl_dataset_xs.py --decimate 4 --smooth 12   # 240Hz -> ~60Hz, 50ms box smooth
"""
from __future__ import annotations

import argparse
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk
import tkinter as tk


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MJCF = SCRIPT_DIR / "mjcf" / "MagicBot_XS_floating.xml"
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_Z1_MJCF = (
    REPO_ROOT
    / "legged_lab"
    / "assets"
    / "dreame_lite"
    / "dreame_z1"
    / "mjcf"
    / "MagicBotZ1_23dof_20260325.xml"
)
DEFAULT_PKL_FOLDER = Path(
    r"D:/Users/20174/Downloads/260525_x1_xs_pkl/run_172_walk_pkl/pkl_xs"
)

XS_NUM_DOF = 15
Z1_NUM_DOF = 23
Z1_GMR_NUM_DOF = 24
ROOT_BODY_NAME = "pelvis"
Z1_24_TO_23_INDEX = np.array(
    [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
    ],
    dtype=np.int32,
)

RENDER_WIDTH = 1280
RENDER_HEIGHT = 720
LIST_WIDTH = 38

DEFAULT_CAMERA_DISTANCE = 3.0
DEFAULT_CAMERA_ELEVATION = -20.0
DEFAULT_CAMERA_AZIMUTH = 90.0


@dataclass
class MotionClip:
    path: Path
    root_pos: np.ndarray
    root_quat: np.ndarray  # wxyz (MuJoCo order)
    dof_pos: np.ndarray
    fps: float
    num_frames: int

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.fps if self.fps > 0 else 0.0


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def iter_pkl_files(folder: str | Path, pattern: str = "*.pkl"):
    folder = Path(folder)
    if folder.is_file():
        yield folder
        return
    yield from sorted(folder.rglob(pattern))


def canonicalize_dof_pos(dof_pos: np.ndarray, robot: str, path_name: str) -> np.ndarray:
    if robot == "xs":
        if dof_pos.ndim != 2 or dof_pos.shape[1] != XS_NUM_DOF:
            raise ValueError(
                f"{path_name} is not a MagicBot XS {XS_NUM_DOF}-DoF PKL clip: "
                f"got dof_pos shape {dof_pos.shape}"
            )
        return dof_pos
    if robot == "z1":
        if dof_pos.ndim != 2:
            raise ValueError(f"{path_name}: expected dof_pos (N,D), got {dof_pos.shape}")
        if dof_pos.shape[1] == Z1_GMR_NUM_DOF:
            return dof_pos[:, Z1_24_TO_23_INDEX]
        if dof_pos.shape[1] == Z1_NUM_DOF:
            return dof_pos
        raise ValueError(
            f"{path_name} is not a MagicBot Z1 {Z1_NUM_DOF}/{Z1_GMR_NUM_DOF}-DoF PKL clip: "
            f"got dof_pos shape {dof_pos.shape}"
        )
    raise ValueError(f"Unsupported robot {robot!r}")


def load_pkl_motion(path: str | Path, robot: str = "xs") -> MotionClip:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PKL file not found: {path}")

    with open(path, "rb") as f:
        data = pickle.load(f)

    root_pos = np.asarray(data["root_pos"], dtype=np.float64)
    root_quat = np.asarray(data["root_rot"], dtype=np.float64)  # stored xyzw
    dof_pos = np.asarray(data["dof_pos"], dtype=np.float64)
    fps = float(np.asarray(data["fps"]).reshape(-1)[0])

    dof_pos = canonicalize_dof_pos(dof_pos, robot=robot, path_name=path.name)
    if root_pos.shape[0] != dof_pos.shape[0] or root_quat.shape[0] != dof_pos.shape[0]:
        raise ValueError(
            f"{path.name}: root_pos/root_rot/dof_pos frame counts disagree "
            f"({root_pos.shape[0]}/{root_quat.shape[0]}/{dof_pos.shape[0]})"
        )
    if root_quat.shape[1] != 4:
        raise ValueError(f"{path.name}: expected root_rot (N,4), got {root_quat.shape}")

    # pkl stores root orientation as xyzw; MuJoCo qpos[3:7] expects wxyz.
    root_quat = root_quat[:, [3, 0, 1, 2]]

    return MotionClip(
        path=path,
        root_pos=root_pos,
        root_quat=root_quat,
        dof_pos=dof_pos,
        fps=fps,
        num_frames=int(root_pos.shape[0]),
    )


def clip_speed(motion: MotionClip) -> float:
    if motion.num_frames < 2:
        return 0.0
    delta_xy = np.diff(motion.root_pos[:, :2], axis=0)
    return float(np.linalg.norm(delta_xy, axis=1).mean() * motion.fps)


def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    """Zero-phase box filter along axis 0. Used for preview smoothing only."""
    if window < 3 or arr.shape[0] < window:
        return arr
    kernel = np.ones(window) / window
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="same"), 0, arr)


def decimate_clip(motion: MotionClip, k: int) -> MotionClip:
    """Keep every k-th frame (k>=2). Reduces visible per-frame noise and brings
    240Hz clips closer to a typical control/view rate."""
    if k <= 1:
        return motion
    root_pos = motion.root_pos[::k]
    return MotionClip(
        path=motion.path,
        root_pos=root_pos,
        root_quat=motion.root_quat[::k],
        dof_pos=motion.dof_pos[::k],
        fps=motion.fps,
        num_frames=int(root_pos.shape[0]),
    )


def smooth_clip(motion: MotionClip, window: int) -> MotionClip:
    """Preview-only moving-average smoothing of root_pos / dof_pos / root_quat.
    Does NOT touch the source pkl. Quaternions are averaged component-wise then
    renormalized (good enough for visualization; not a proper slerp)."""
    if window < 3 or motion.num_frames < window:
        return motion
    root_quat = _moving_average(motion.root_quat, window)
    root_quat = root_quat / np.linalg.norm(root_quat, axis=1, keepdims=True).clip(min=1e-9)
    return MotionClip(
        path=motion.path,
        root_pos=_moving_average(motion.root_pos, window),
        root_quat=root_quat,
        dof_pos=_moving_average(motion.dof_pos, window),
        fps=motion.fps,
        num_frames=motion.num_frames,
    )


class App:
    def __init__(
        self,
        pkl_files: list[Path],
        mjcf_path: Path,
        robot: str = "xs",
        loop_each: bool = False,
        max_frames: int = 0,
        decimate: int = 1,
        smooth: int = 0,
    ) -> None:
        self.files = pkl_files
        self.robot = robot
        self.loop_each = loop_each
        self.max_frames = max_frames
        self.decimate = max(1, decimate)
        self.smooth_window = smooth
        self._running = True
        self._photo: ImageTk.PhotoImage | None = None

        # Order matters: low-pass at full rate FIRST, then downsample (proper
        # anti-aliasing). So --smooth is always interpreted at the clip's native
        # fps (e.g. w=12 @ 240Hz = 50ms), independent of --decimate.
        raw = [load_pkl_motion(path, robot=self.robot) for path in self.files]
        self.motions_raw = [decimate_clip(motion, self.decimate) for motion in raw]
        self.motions_smooth = (
            [decimate_clip(smooth_clip(motion, self.smooth_window), self.decimate) for motion in raw]
            if self.smooth_window >= 3
            else self.motions_raw
        )
        self.use_smooth = self.smooth_window >= 3
        self.motions = self.motions_smooth if self.use_smooth else self.motions_raw
        self.speeds = [clip_speed(motion) for motion in self.motions_raw]
        self.idx = 0
        self.frame = 0
        self.paused = False

        self.model = mj.MjModel.from_xml_path(str(mjcf_path))
        self.model.vis.global_.offwidth = RENDER_WIDTH
        self.model.vis.global_.offheight = RENDER_HEIGHT
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, height=RENDER_HEIGHT, width=RENDER_WIDTH)
        self.cam = mj.MjvCamera()
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE
        self.cam.distance = DEFAULT_CAMERA_DISTANCE
        self.cam.elevation = DEFAULT_CAMERA_ELEVATION
        self.cam.azimuth = DEFAULT_CAMERA_AZIMUTH
        self.scene_option = mj.MjvOption()
        self.pelvis_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, ROOT_BODY_NAME)
        if self.pelvis_id < 0:
            raise RuntimeError(f"Root body {ROOT_BODY_NAME!r} not found in {mjcf_path}")

        self.header_font = load_font(24)
        self.status_font = load_font(18)

        self.root = tk.Tk()
        self.root.title(f"MagicBot {self.robot.upper()} PKL Browser")
        self.root.geometry("1660x860")
        self.root.configure(bg="#131722")

        self._build_layout()
        self._bind_keys()
        self._select_index(0, reset_frame=True)
        self._schedule()

    def _build_layout(self) -> None:
        container = tk.Frame(self.root, bg="#131722")
        container.pack(fill="both", expand=True)

        sidebar = tk.Frame(container, bg="#0f1320", width=380)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        viewer_panel = tk.Frame(container, bg="#131722")
        viewer_panel.pack(side="right", fill="both", expand=True)

        title = tk.Label(
            sidebar,
            text="PKL Clips",
            bg="#0f1320",
            fg="#eef3ff",
            font=("Segoe UI", 16, "bold"),
            anchor="w",
            padx=16,
            pady=12,
        )
        title.pack(fill="x")

        self.folder_var = tk.StringVar(value=str(self.files[0].parent if self.files else DEFAULT_PKL_FOLDER))
        folder_label = tk.Label(
            sidebar,
            textvariable=self.folder_var,
            bg="#0f1320",
            fg="#7f8ca8",
            font=("Consolas", 9),
            anchor="w",
            justify="left",
            wraplength=340,
            padx=16,
            pady=0,
        )
        folder_label.pack(fill="x")

        self.summary_var = tk.StringVar()
        summary_label = tk.Label(
            sidebar,
            textvariable=self.summary_var,
            bg="#0f1320",
            fg="#b5bfd6",
            font=("Segoe UI", 10),
            anchor="w",
            justify="left",
            padx=16,
            pady=10,
        )
        summary_label.pack(fill="x")

        list_frame = tk.Frame(sidebar, bg="#0f1320")
        list_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        scrollbar = tk.Scrollbar(list_frame, orient="vertical")
        scrollbar.pack(side="right", fill="y")

        self.listbox = tk.Listbox(
            list_frame,
            width=LIST_WIDTH,
            bg="#171d2d",
            fg="#dbe2f2",
            selectbackground="#2b6cff",
            selectforeground="#ffffff",
            activestyle="none",
            font=("Consolas", 10),
            yscrollcommand=scrollbar.set,
        )
        self.listbox.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.listbox.yview)

        for path, motion, speed in zip(self.files, self.motions_raw, self.speeds):
            seconds = motion.duration_seconds
            self.listbox.insert(
                "end",
                f"{path.stem:<24.24}  {seconds:5.1f}s  {speed:4.2f}m/s",
            )
        self.listbox.bind("<<ListboxSelect>>", self._on_listbox_select)

        self.info_var = tk.StringVar()
        info = tk.Label(
            sidebar,
            textvariable=self.info_var,
            bg="#0f1320",
            fg="#dbe2f2",
            font=("Consolas", 10),
            anchor="w",
            justify="left",
            padx=16,
            pady=10,
        )
        info.pack(fill="x")

        controls = tk.Label(
            sidebar,
            text=(
                "Space pause/resume\n"
                "Left/Right prev/next clip\n"
                "Up/Down step frame when paused\n"
                "R restart clip   Home/End jump\n"
                "S toggle smooth on/off\n"
                "Q or Esc quit"
            ),
            bg="#0f1320",
            fg="#7f8ca8",
            font=("Segoe UI", 9),
            anchor="w",
            justify="left",
            padx=16,
            pady=12,
        )
        controls.pack(fill="x")

        self.image_label = tk.Label(viewer_panel, bg="#131722")
        self.image_label.pack(fill="both", expand=True, padx=12, pady=12)

        total_frames = sum(motion.num_frames for motion in self.motions_raw)
        self.summary_var.set(f"{len(self.files)} clips  |  {total_frames} total frames")

    def _bind_keys(self) -> None:
        self.root.bind("<space>", lambda _: self.toggle_pause())
        self.root.bind("<Left>", lambda _: self.next_clip(-1))
        self.root.bind("<Right>", lambda _: self.next_clip(1))
        self.root.bind("<Up>", lambda _: self.step_frame(1))
        self.root.bind("<Down>", lambda _: self.step_frame(-1))
        self.root.bind("<Home>", lambda _: self._select_index(0, reset_frame=True))
        self.root.bind("<End>", lambda _: self._select_index(len(self.files) - 1, reset_frame=True))
        self.root.bind("r", lambda _: self.restart_clip())
        self.root.bind("s", lambda _: self.toggle_smooth())
        self.root.bind("q", lambda _: self.quit())
        self.root.bind("<Escape>", lambda _: self.quit())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

    def _on_listbox_select(self, _event) -> None:
        selection = self.listbox.curselection()
        if selection:
            self._select_index(selection[0], reset_frame=True)

    def _select_index(self, idx: int, reset_frame: bool) -> None:
        self.idx = idx % len(self.files)
        if reset_frame:
            self.frame = 0
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(self.idx)
        self.listbox.activate(self.idx)
        self.listbox.see(self.idx)
        self._update_info_panel()

    def _update_info_panel(self) -> None:
        path = self.files[self.idx]
        motion = self.motions_raw[self.idx]
        speed = self.speeds[self.idx]
        seconds = motion.duration_seconds
        self.info_var.set(
            "\n".join(
                [
                    f"[{self.idx + 1}/{len(self.files)}] {path.name}",
                    f"length : {motion.num_frames} frames  ({seconds:.2f}s @ {motion.fps:.1f} fps)",
                    f"dof    : {motion.dof_pos.shape[1]}",
                    f"speed  : {speed:.3f} m/s",
                ]
            )
        )

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def restart_clip(self) -> None:
        self.frame = 0

    def toggle_smooth(self) -> None:
        """Live A/B between raw and smoothed trajectory (only if --smooth given)."""
        if self.smooth_window < 3:
            return
        self.use_smooth = not self.use_smooth
        self.motions = self.motions_smooth if self.use_smooth else self.motions_raw
        self.frame = min(self.frame, self._clip_frames(self.motions[self.idx]) - 1)
        self.render_current()

    def next_clip(self, delta: int) -> None:
        self._select_index(self.idx + delta, reset_frame=True)

    def step_frame(self, delta: int) -> None:
        if not self.paused:
            self.paused = True
        motion = self.motions[self.idx]
        clip_frames = self._clip_frames(motion)
        self.frame = min(max(self.frame + delta, 0), clip_frames - 1)
        self.render_current()

    def quit(self) -> None:
        self._running = False
        try:
            self.renderer.close()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def _clip_frames(self, motion: MotionClip) -> int:
        if self.max_frames > 0:
            return min(motion.num_frames, self.max_frames)
        return motion.num_frames

    def _advance_after_end(self) -> None:
        if self.loop_each:
            self.frame = 0
            return
        self._select_index(self.idx + 1, reset_frame=True)

    def _apply_motion_frame(self, motion: MotionClip, frame_idx: int) -> np.ndarray:
        self.data.qpos[:3] = motion.root_pos[frame_idx]
        self.data.qpos[3:7] = motion.root_quat[frame_idx]   # already wxyz
        self.data.qpos[7:] = motion.dof_pos[frame_idx]
        self.data.qvel[:] = 0.0
        mj.mj_forward(self.model, self.data)
        return motion.root_pos[frame_idx]

    def render_current(self) -> None:
        motion = self.motions[self.idx]
        clip_frames = self._clip_frames(motion)
        if self.frame >= clip_frames:
            self._advance_after_end()
            motion = self.motions[self.idx]
            clip_frames = self._clip_frames(motion)

        root_pos = self._apply_motion_frame(motion, self.frame)
        self.cam.lookat[:] = self.data.xpos[self.pelvis_id]
        self.renderer.update_scene(self.data, camera=self.cam, scene_option=self.scene_option)
        rgb = self.renderer.render()

        path = self.files[self.idx]
        mode = (
            f"SMOOTH w={self.smooth_window}" if (self.use_smooth and self.smooth_window >= 3) else "RAW"
        )
        header = f"[{self.idx + 1}/{len(self.files)}] {path.stem}  |  {self.speeds[self.idx]:.2f} m/s  |  {mode}"

        state = "PAUSED" if self.paused else "PLAY"
        status = (
            f"frame {self.frame + 1}/{clip_frames}  |  {state}  |  "
            "Space pause  Left/Right clip  Up/Down step  R restart  Q quit"
        )
        print("\r" + status[:140], end="", flush=True)

        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img)

        header_box = draw.textbbox((0, 0), header, font=self.header_font)
        draw.rectangle([10, 10, 18 + header_box[2], 18 + header_box[3]], fill=(0, 0, 0))
        draw.text((14, 12), header, fill=(255, 230, 0), font=self.header_font)

        status_box = draw.textbbox((0, 0), status, font=self.status_font)
        top = 24 + header_box[3]
        draw.rectangle([10, top, 18 + status_box[2], top + 8 + status_box[3]], fill=(0, 0, 0))
        draw.text((14, top + 2), status, fill=(210, 255, 210), font=self.status_font)

        self._photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=self._photo)
        self._update_info_panel()

        if not self.paused:
            self.frame += 1

    def _schedule(self) -> None:
        if not self._running:
            return
        try:
            self.render_current()
        except Exception as exc:
            print(f"\nrender error: {exc}")
            self.quit()
            return

        fps = self.motions[self.idx].fps
        delay_ms = max(1, int(round(1000.0 * self.decimate / fps))) if fps > 0 else 33
        self.root.after(delay_ms, self._schedule)

    def run(self) -> None:
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot",
        choices=["xs", "z1"],
        default="xs",
        help="Robot PKL/model family. Use z1 for LAFAN1/GMR Z1 lateral clips.",
    )
    parser.add_argument(
        "--pkl_folder",
        default=str(DEFAULT_PKL_FOLDER),
        help=f"Folder containing XS PKL files (default: {DEFAULT_PKL_FOLDER})",
    )
    parser.add_argument("--mjcf", default=None, help="MuJoCo XML path. Defaults to the selected robot model.")
    parser.add_argument("--pattern", default="*.pkl", help="File pattern to match")
    parser.add_argument("--loop_each", action="store_true", help="Loop each clip until you switch")
    parser.add_argument("--max_frames", type=int, default=0, help="0 = full clip")
    parser.add_argument(
        "--decimate",
        type=int,
        default=1,
        help="Show every N-th frame (>=1; e.g. 4 on a 240Hz clip ~= 60Hz). Cuts per-frame noise visibility.",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=0,
        help="Moving-average window in frames (>=3 enables). Preview-only; source pkl is not modified. "
        "At 240Hz, w=12 ~= 50ms window. Press S at runtime to toggle raw vs smoothed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_mjcf = DEFAULT_Z1_MJCF if args.robot == "z1" else DEFAULT_MJCF
    mjcf_path = Path(args.mjcf) if args.mjcf is not None else default_mjcf
    if not mjcf_path.exists():
        print(f"MJCF not found: {mjcf_path}")
        return
    pkl_files = list(iter_pkl_files(args.pkl_folder, args.pattern))
    if not pkl_files:
        print(f"No PKL files found in {args.pkl_folder}")
        return

    print(
        f"Found {len(pkl_files)} clips under {args.pkl_folder}. "
        f"Model: {mjcf_path.name}. "
        "Controls: Space pause  Left/Right clip  Up/Down frame  R restart  Q quit"
    )
    App(
        pkl_files=pkl_files,
        mjcf_path=mjcf_path,
        robot=args.robot,
        loop_each=args.loop_each,
        max_frames=args.max_frames,
        decimate=args.decimate,
        smooth=args.smooth,
    ).run()
    print("\nDone!")


if __name__ == "__main__":
    main()
