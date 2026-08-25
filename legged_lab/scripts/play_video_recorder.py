"""Capture viewport RGB frames during play.py and export MP4."""

from __future__ import annotations

import os
from datetime import datetime

import numpy as np


def _video_resolution_from_env(default: tuple[int, int]) -> tuple[int, int]:
    raw = os.getenv("LEGGED_LAB_PLAY_VIDEO_RES")
    if not raw:
        return default
    try:
        width_str, height_str = raw.lower().replace(" ", "").split("x", maxsplit=1)
        width = int(width_str)
        height = int(height_str)
    except (TypeError, ValueError):
        print(f"[WARN] Ignore invalid LEGGED_LAB_PLAY_VIDEO_RES={raw!r}; expected WIDTHxHEIGHT.", flush=True)
        return default
    if width <= 0 or height <= 0:
        print(f"[WARN] Ignore non-positive LEGGED_LAB_PLAY_VIDEO_RES={raw!r}.", flush=True)
        return default
    return (width, height)


class PlayVideoRecorder:
    """Record frames from the Isaac viewport camera via Replicator."""

    def __init__(
        self,
        cam_prim_path: str = "/OmniverseKit_Persp",
        resolution: tuple[int, int] = (1280, 720),
        fps: float = 50.0,
        stride: int = 1,
    ):
        import omni.replicator.core as rep

        self.fps = float(fps)
        self.stride = max(1, int(stride))
        self._step = 0
        self._frames: list[np.ndarray] = []
        resolution = _video_resolution_from_env(resolution)

        self._render_product = rep.create.render_product(cam_prim_path, resolution)
        self._rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self._rgb_annotator.attach([self._render_product])

    @property
    def num_frames(self) -> int:
        return len(self._frames)

    def capture(self) -> None:
        self._step += 1
        if (self._step - 1) % self.stride != 0:
            return

        rgb_data = self._rgb_annotator.get_data()
        if rgb_data is None:
            return
        if hasattr(rgb_data, "size") and rgb_data.size == 0:
            return

        if isinstance(rgb_data, np.ndarray):
            frame = rgb_data
        else:
            frame = np.frombuffer(rgb_data, dtype=np.uint8).reshape(*rgb_data.shape)

        if frame.ndim != 3 or frame.shape[2] < 3:
            return
        self._frames.append(np.ascontiguousarray(frame[:, :, :3]))

    def save(self, path: str) -> bool:
        if not self._frames:
            print("[WARN] No video frames captured; skip MP4 export.", flush=True)
            return False

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        fps = self.fps / self.stride

        if _save_with_imageio(self._frames, path, fps):
            print(f"[INFO] Play video saved: {path} ({len(self._frames)} frames @ {fps:.2f} fps)", flush=True)
            return True
        if _save_with_cv2(self._frames, path, fps):
            print(f"[INFO] Play video saved: {path} ({len(self._frames)} frames @ {fps:.2f} fps)", flush=True)
            return True

        print("[WARN] Failed to write MP4 (install imageio[ffmpeg] or opencv-python).", flush=True)
        return False


def default_video_path(export_model_dir: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(export_model_dir, "videos", f"play_{ts}.mp4")


def _save_with_imageio(frames: list[np.ndarray], path: str, fps: float) -> bool:
    try:
        import imageio.v3 as iio

        iio.imwrite(path, frames, fps=fps, codec="libx264", pixelformat="yuv420p")
        return True
    except Exception:
        try:
            import imageio

            imageio.mimsave(path, frames, fps=fps)
            return True
        except Exception:
            return False


def _save_with_cv2(frames: list[np.ndarray], path: str, fps: float) -> bool:
    try:
        import cv2
    except Exception:
        return False

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not writer.isOpened():
        return False
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return os.path.isfile(path) and os.path.getsize(path) > 0
