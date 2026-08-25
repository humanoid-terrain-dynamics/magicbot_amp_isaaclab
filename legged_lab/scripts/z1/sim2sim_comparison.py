# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Multi-policy Z1 comparison sim2sim (MuJoCo, CPU).

Runs multiple Z1 AMP policies in lockstep under one shared velocity command, so checkpoints
can be visually compared at the same (vx, vy, wz). Reuses ``MujocoAmpRunner`` from
``_sim2sim_core`` with one runner per policy.

Default mode: one live ``mujoco.viewer`` window per policy, one shared keyboard
(I/K=vx, J/L=vy, U/O=wz, X=stop, R=restart, Space=pause) attached to BOTH windows — a keypress
in any window drives all sims.

``--headless-video out.mp4``: render all panels into one mp4 grid; no viewer, no
keyboard, command fixed to ``--command``.

Usage (from repo root):
     python legged_lab/scripts/z1/sim2sim_comparison.py --policy
  checkpoints/seed005f/model_14900.pt --label seed005f_14900 --policy
  checkpoints/seed005e/model_14600.pt --label seed005e_14600 --command 1.0 0 0 --duration 60
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import mujoco
import numpy as np
import torch

# --- preamble: mirror legged_lab/scripts/z1/sim2sim.py ---
REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT), os.path.dirname(os.path.realpath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _sim2sim_core import (  # noqa: E402
    COMMAND_PROFILES,
    ROBOTS,
    MujocoAmpRunner,
    configure_heading_anchor,
    latest_checkpoint,
)
from legged_lab.scripts.play_video_recorder import _save_with_cv2, _save_with_imageio  # noqa: E402


def _resolve_policy(p: str) -> str:
    """Accept a .pt path or a directory (resolved to newest .pt via latest_checkpoint)."""
    if os.path.isdir(p):
        ck = latest_checkpoint(Path(p))
        if ck is None:
            sys.exit(f"[comparison] ERROR: no .pt under {p}")
        return ck
    if not os.path.isfile(p):
        sys.exit(f"[comparison] ERROR: policy not found: {p}")
    return p


@dataclass(frozen=True)
class PolicyEntry:
    input_path: str
    resolved_path: str
    label: str
    ckpt_name: str
    folder_path: str


def _make_policy_entry(policy_path: str, label: str | None = None) -> PolicyEntry:
    resolved = _resolve_policy(policy_path)
    path = Path(resolved).resolve()
    return PolicyEntry(
        input_path=policy_path,
        resolved_path=str(path),
        label=label or path.stem,
        ckpt_name=path.name,
        folder_path=str(path.parent),
    )


def _collect_policy_entries(args) -> list[PolicyEntry]:
    policies: list[str] = []
    labels: list[str | None] = []

    if args.policyA:
        policies.append(args.policyA)
        labels.append(args.label_A)
    if args.policyB:
        policies.append(args.policyB)
        labels.append(args.label_B)

    policies.extend(args.policies or [])
    labels.extend(args.labels or [])
    labels.extend([None] * max(0, len(policies) - len(labels)))

    if len(policies) < 2:
        sys.exit("[comparison] ERROR: pass at least two --policy entries, or use --policyA and --policyB")
    return [_make_policy_entry(policy, label) for policy, label in zip(policies, labels)]


def _collect_panel_commands(args, num_panels: int) -> list[np.ndarray] | None:
    if args.panel_command is None:
        return None
    if len(args.panel_command) != num_panels:
        sys.exit(
            f"[comparison] ERROR: got {len(args.panel_command)} --panel-command entries for {num_panels} panels"
        )
    return [np.array(cmd, dtype=np.float64) for cmd in args.panel_command]


# --------------------------------------------------------------------------- #
# Command-grid mode: 6 panels (3x2), one per scripted maneuver, each panel runs
# its maneuver continuously for the whole video. Segments (a)/(c) ramp linearly
# over `ramp_s`, the rest step to their target instantly and hold.
# --------------------------------------------------------------------------- #
COMMAND_SEGMENTS: list[dict] = [
    {"name": "a", "desc": "vx 0->2 (1s)",    "start": [0.0, 0.0, 0.0], "end": [2.0, 0.0, 0.0],   "ramp_s": 1.0},
    {"name": "b", "desc": "vy -0.5",          "start": [0.0, -0.5, 0.0], "end": [0.0, -0.5, 0.0], "ramp_s": 0.0},
    {"name": "c", "desc": "wz 0->1.5 (1s)",   "start": [0.0, 0.0, 0.0], "end": [0.0, 0.0, 1.5],   "ramp_s": 1.0},
    {"name": "d", "desc": "vx -1.0",          "start": [-1.0, 0.0, 0.0], "end": [-1.0, 0.0, 0.0], "ramp_s": 0.0},
    {"name": "e", "desc": "vx 1.5 wz 1.0",    "start": [1.5, 0.0, 1.0], "end": [1.5, 0.0, 1.0],   "ramp_s": 0.0},
    {"name": "f", "desc": "vx 1.0",           "start": [1.0, 0.0, 0.0], "end": [1.0, 0.0, 0.0],   "ramp_s": 0.0},
]


def _segment_command(seg: dict, t: float) -> np.ndarray:
    """Command vector for ``seg`` at sim time ``t`` (linear ramp then hold)."""
    start = np.array(seg["start"], dtype=np.float64)
    end = np.array(seg["end"], dtype=np.float64)
    ramp = float(seg.get("ramp_s", 0.0))
    if ramp > 0.0 and t < ramp:
        return start + (end - start) * (float(t) / ramp)
    return end.copy()


def _build_command_grid_entries(policy: str, label: str | None = None) -> list[PolicyEntry]:
    """Expand one policy into 6 panels (one per COMMAND_SEGMENTS maneuver)."""
    resolved = _resolve_policy(policy)
    path = Path(resolved).resolve()
    folder = path.parent.name
    entries = []
    for seg in COMMAND_SEGMENTS:
        entries.append(PolicyEntry(
            input_path=policy,
            resolved_path=resolved,
            label=f"{seg['name']}:{seg['desc']} [{folder}]" if label is None
                  else f"{label} {seg['name']}:{seg['desc']}",
            ckpt_name=path.name,
            folder_path=str(path.parent),
        ))
    return entries


def _sync_shared(runner: MujocoAmpRunner, shared: dict) -> None:
    """Push the shared command + paused flag into a runner so obs + overlay stay consistent."""
    runner.command_vel[:] = shared["cmd"]
    runner._clamp_command()
    runner.paused = bool(shared["paused"])


def _step_one_tick(runner: MujocoAmpRunner, shared: dict, auto_reset: bool, keep_cmd_on_fall: bool,
                   cmd: np.ndarray | None = None) -> None:
    """Advance one runner by one control step. Mirrors ``_sim2sim_core.MujocoAmpRunner.run()``.

    If ``cmd`` is given (vx-sweep mode), drive this runner with its own per-panel command instead
    of the shared ``shared["cmd"]``.
    """
    if cmd is None:
        _sync_shared(runner, shared)
    else:
        runner.command_vel[:] = cmd
        runner._clamp_command()
        runner.paused = bool(shared["paused"])
    runner.obs_history = runner.get_obs()
    with torch.no_grad():
        act = runner.policy(torch.tensor(runner.obs_history, dtype=torch.float32).unsqueeze(0))
    runner.action = act.detach().numpy().ravel()[: runner.num_action]
    runner.action = np.clip(runner.action, -runner.cfg.clip_action, runner.cfg.clip_action)
    for _ in range(runner.cfg.decimation):
        runner.data.qfrc_applied[:] = 0.0
        runner._step_control()
        runner._apply_heading_anchor()
        mujoco.mj_step(runner.model, runner.data)
    runner.episode_step += 1
    runner._update_gait()
    if hasattr(runner, "_vel_accum"):  # drift instrumentation (comparison mode only)
        runner._vel_accum += runner._measured_velocity()
        runner._vel_count += 1
    if auto_reset and runner._is_fallen():
        runner._resets = getattr(runner, "_resets", 0) + 1
        runner._reset_sim_state(clear_command=not keep_cmd_on_fall, reset_step=False)


def _overlay_for(runner: MujocoAmpRunner, entry: PolicyEntry, shared: dict) -> list:  # noqa: ARG001
    return [
        (0, mujoco.mjtGridPos.mjGRID_TOPLEFT,
         f"{runner._fmt_cmd()}  {runner._fmt_measured_velocity()}  {runner._fmt_gait()}",
         f"resets={getattr(runner, '_resets', 0)}"),
        (0, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
         f"{entry.label}: {entry.ckpt_name}",
         entry.folder_path),
    ]


def _fit_text_to_width(text: str, max_width: int, font, scale: float, thickness: int) -> str:
    try:
        import cv2
    except Exception:
        return text

    if cv2.getTextSize(text, font, scale, thickness)[0][0] <= max_width:
        return text
    if max_width <= 0:
        return ""
    ellipsis = "..."
    lo, hi = 0, max(0, len(text) - len(ellipsis))
    best = ellipsis
    while lo <= hi:
        keep = (lo + hi) // 2
        left = keep // 2
        right = keep - left
        candidate = text[:left] + ellipsis + (text[-right:] if right > 0 else "")
        if cv2.getTextSize(candidate, font, scale, thickness)[0][0] <= max_width:
            best = candidate
            lo = keep + 1
        else:
            hi = keep - 1
    return best


def _draw_text_box(frame: np.ndarray, lines: list[str], *, x: int, y: int, anchor: str) -> None:
    try:
        import cv2
    except Exception:
        return

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.42
    thickness = 1
    line_h = 16
    pad_x = 6
    pad_y = 5
    max_text_width = max(1, frame.shape[1] - x - 2 * pad_x - 6)
    fitted = [_fit_text_to_width(line, max_text_width, font, scale, thickness) for line in lines]
    text_widths = [cv2.getTextSize(line, font, scale, thickness)[0][0] for line in fitted]
    box_w = min(frame.shape[1] - x - 2, (max(text_widths) if text_widths else 0) + 2 * pad_x)
    box_h = len(fitted) * line_h + 2 * pad_y
    top = y if anchor == "top" else max(0, y - box_h)
    bottom = min(frame.shape[0] - 1, top + box_h)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, top), (x + box_w, bottom), (0, 0, 0), thickness=-1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0.0, frame)
    for i, line in enumerate(fitted):
        cv2.putText(
            frame,
            line,
            (x + pad_x, top + pad_y + 12 + i * line_h),
            font,
            scale,
            (255, 255, 255),
            thickness,
            lineType=cv2.LINE_AA,
        )


def _draw_panel_overlay(frame: np.ndarray, runner: MujocoAmpRunner, entry: PolicyEntry) -> np.ndarray:
    out = np.ascontiguousarray(frame.copy())
    try:
        import cv2

        h, w = out.shape[:2]
        cv2.line(out, (w // 2, h - 1), (w // 2, max(0, int(h * 0.28))), (255, 0, 0), 3, lineType=cv2.LINE_AA)
    except Exception:
        pass
    _draw_text_box(
        out,
        [runner._fmt_cmd(),
         f"{runner._fmt_measured_velocity()}  {runner._fmt_gait()}  resets={getattr(runner, '_resets', 0)}"],
        x=8,
        y=8,
        anchor="top",
    )
    _draw_text_box(
        out,
        [f"{entry.label}: {entry.ckpt_name}", entry.folder_path],
        x=8,
        y=out.shape[0] - 8,
        anchor="bottom",
    )
    return out


def _grid_shape(n: int, requested_cols: int | None) -> tuple[int, int]:
    min_ratio = 4.0 / 3.0
    max_ratio = 2.0

    def _shape_for_cols(cols: int) -> tuple[int, int]:
        cols = max(1, cols)
        rows = int(math.ceil(n / cols))
        return rows, cols

    def _ratio(rows: int, cols: int) -> float:
        return cols / max(1, rows)

    if requested_cols is not None and requested_cols > 0:
        return _shape_for_cols(min(n, int(requested_cols)))

    candidates: list[tuple[int, int, int, float]] = []
    for rows in range(1, n + 1):
        for cols in range(1, n + 1):
            cells = rows * cols
            if cells < n:
                continue
            ratio = _ratio(rows, cols)
            if min_ratio <= ratio <= max_ratio:
                candidates.append((cells - n, rows, cols, abs(ratio - 1.5)))

    if candidates:
        _, rows, cols, _ = min(candidates)
        return rows, cols

    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    return rows, cols


def _compose_grid(frames: list[np.ndarray], rows: int, cols: int) -> np.ndarray:
    if not frames:
        raise RuntimeError("no frames to compose")
    h, w = frames[0].shape[:2]
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    padded = frames + [blank] * (rows * cols - len(frames))
    grid_rows = []
    for row in range(rows):
        grid_rows.append(np.hstack(padded[row * cols:(row + 1) * cols]))
    return np.ascontiguousarray(np.vstack(grid_rows))


def _update_comparison_camera(runner: MujocoAmpRunner, cam: mujoco.MjvCamera, pelvis_height: float) -> None:
    base = runner._base_position()
    cam.lookat[:] = np.array([base[0], base[1], pelvis_height + 0.15], dtype=np.float64)


def _set_grid_aligned_track(runner: MujocoAmpRunner) -> None:
    """Set ``runner.track_start`` / ``track_end`` for the red progress line on a panel.

    Ported from the XS core's ``MujocoAmpRunner._set_grid_aligned_track`` (the Z1 core does
    not expose it). A 100 m red line along +x through the spawn, hugging the terrain.
    """
    start = np.array(runner._base_position(), dtype=np.float64)
    start[0] -= 10.0
    start[1] = runner.spawn_pos[1]
    start[2] = runner._terrain_height_at(float(start[0]), float(start[1])) + 0.02
    end = start + np.array([100.0, 0.0, 0.0], dtype=np.float64)
    end[2] = runner._terrain_height_at(float(end[0]), float(end[1])) + 0.02
    runner.track_start = start
    runner.track_end = end


def _draw_grid_aligned_track_in_scene(runner: MujocoAmpRunner, scene) -> None:
    if not (hasattr(runner, "track_start") and hasattr(runner, "track_end")):
        _set_grid_aligned_track(runner)
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_LINE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_LINE,
        4.0,
        runner.track_start,
        runner.track_end,
    )
    geom.rgba[:] = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    scene.ngeom += 1


def _render_grid_frame(
    runners: list[MujocoAmpRunner],
    entries: list[PolicyEntry],
    cams,
    renderers,
    rows: int,
    cols: int,
    pelvis_height: float,
) -> np.ndarray:
    panels = []
    for runner, entry, cam, renderer in zip(runners, entries, cams, renderers):
        _update_comparison_camera(runner, cam, pelvis_height)
        renderer.update_scene(runner.data, camera=cam)
        _draw_grid_aligned_track_in_scene(runner, renderer.scene)
        panels.append(_draw_panel_overlay(np.ascontiguousarray(renderer.render()), runner, entry))
    return _compose_grid(panels, rows, cols)


def _runner_result(entry: PolicyEntry, runner: MujocoAmpRunner, min_z: float,
                   command: np.ndarray | None = None) -> dict:
    vel = runner._measured_velocity()
    final_z = runner._pelvis_z()
    res = {
        "label": entry.label,
        "checkpoint": entry.ckpt_name,
        "folder": entry.folder_path,
        "resets": int(getattr(runner, "_resets", 0)),
        "fell": bool(getattr(runner, "_resets", 0) > 0 or final_z < runner.cfg.base_z * 0.6),
        "pelvis_spawn_z": round(float(runner.spawn_pos[2]), 4),
        "fall_threshold_z": round(float(runner.cfg.base_z * 0.6), 4),
        "final_pelvis_z": round(float(final_z), 4),
        "min_pelvis_z": round(float(min_z), 4),
        "measured_velocity": [round(float(v), 4) for v in vel],
    }
    if hasattr(runner, "_vel_accum") and runner._vel_count > 0:
        mean_vel = runner._vel_accum / runner._vel_count
        res["mean_velocity"] = [round(float(v), 4) for v in mean_vel]
        res["mean_samples"] = int(runner._vel_count)
    if command is not None:
        res["command"] = [round(float(v), 4) for v in command]
    return res


def _write_reset_summary(
    out: str,
    runners: list[MujocoAmpRunner],
    entries: list[PolicyEntry],
    min_zs: list[float],
    args,
    frames: int,
    rows: int,
    cols: int,
    commands: list[np.ndarray] | None = None,
) -> None:
    results = [
        _runner_result(entry, runner, min_z, command=(commands[i] if commands is not None else None))
        for i, (entry, runner, min_z) in enumerate(zip(entries, runners, min_zs))
    ]
    summary = {
        "video": str(Path(out).resolve()),
        "command": [float(v) for v in args.command],
        "duration_s": float(args.duration),
        "pelvis_height": round(float(runners[0].spawn_pos[2]), 4),
        "frames": int(frames),
        "fps": float(args.video_fps),
        "layout": {"cols": int(cols), "rows": int(rows)},
        "policies": results,
    }
    if commands is not None:
        summary["vx_sweep"] = [round(float(c[0]), 4) for c in commands]
    sidecar = str(Path(out).with_suffix(".json"))
    Path(sidecar).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[comparison] reset summary: {sidecar}")
    for item in results:
        mean = item.get("mean_velocity")
        mean_str = (f" mean=({mean[0]:+.2f},{mean[1]:+.2f},{mean[2]:+.2f})" if mean else "")
        print(
            f"[comparison]   {item['label']}: resets={item['resets']} fell={item['fell']} "
            f"spawn_z={item['pelvis_spawn_z']:.3f} "
            f"min_z={item['min_pelvis_z']:.3f} final_z={item['final_pelvis_z']:.3f} "
            f"meas=({item['measured_velocity'][0]:+.2f},"
            f"{item['measured_velocity'][1]:+.2f},{item['measured_velocity'][2]:+.2f})"
            f"{mean_str}"
        )


def _make_shared_key_callback(shared: dict):
    import glfw  # mujoco.viewer depends on glfw

    D = 0.2
    keymap = {
        glfw.KEY_I: (0, +D), glfw.KEY_K: (0, -D),
        glfw.KEY_J: (1, -D), glfw.KEY_L: (1, +D),
        glfw.KEY_U: (2, -D), glfw.KEY_O: (2, +D),
        glfw.KEY_X: (-1, 0.0),     # stop
        glfw.KEY_R: (-2, 0.0),     # restart all
        glfw.KEY_SPACE: (-3, 0.0),  # pause all
    }

    def _on_key(key):
        action = keymap.get(int(key))
        if action is None:
            return
        axis, delta = action
        if axis == -1:
            shared["cmd"][:] = 0.0
            shared["stop"] = True
        elif axis == -2:
            shared["reset"] = True
        elif axis == -3:
            shared["paused"] = not shared["paused"]
        else:
            shared["cmd"][axis] += delta
        print(f"\r[comparison] cmd=({shared['cmd'][0]:+.2f},{shared['cmd'][1]:+.2f},{shared['cmd'][2]:+.2f}) "
              f"paused={shared['paused']}                    ", end="", flush=True)

    return _on_key


def _run_live(runners: List[MujocoAmpRunner], entries: list[PolicyEntry], shared: dict, args) -> None:
    import mujoco.viewer as mjviewer

    cb = _make_shared_key_callback(shared)
    viewers = [
        mjviewer.launch_passive(r.model, r.data, key_callback=cb,
                                show_left_ui=False, show_right_ui=False)
        for r in runners
    ]
    print(f"[comparison] {len(runners)} viewer windows open; click any to drive keys.")
    print("[comparison]   I/K=vx  J/L=vy  U/O=wz   X stop   R restart   Space pause")
    dt_control = runners[0].dt_control
    max_steps = max(1, int(args.duration / dt_control))
    t_next = time.perf_counter()
    try:
        while runners[0].episode_step < max_steps:
            if shared["stop"]:
                shared["cmd"][:] = 0.0
                shared["stop"] = False
            if shared["reset"]:
                for r in runners:
                    r._reset_sim_state(clear_command=False, reset_step=True)
                shared["reset"] = False
            for r in runners:                       # sync so overlay/paused tag are correct even when paused
                _sync_shared(r, shared)
            if shared["paused"]:
                for v, r, entry in zip(viewers, runners, entries):
                    if not v.is_running():
                        raise KeyboardInterrupt
                    v.set_texts(_overlay_for(r, entry, shared))
                    v.sync()
                t_next += dt_control
                time.sleep(max(0.0, t_next - time.perf_counter()))
                continue
            for r in runners:
                _step_one_tick(r, shared, args.auto_reset, args.keep_cmd_on_fall)
            for v, r, entry in zip(viewers, runners, entries):
                if not v.is_running():
                    raise KeyboardInterrupt
                v.set_texts(_overlay_for(r, entry, shared))
                v.sync()
            t_next += dt_control
            time.sleep(max(0.0, t_next - time.perf_counter()))
    except KeyboardInterrupt:
        print("\n[comparison] exiting.")
    finally:
        for v in viewers:
            try:
                v.close()
            except Exception:
                pass


def _run_video(runners: List[MujocoAmpRunner], entries: list[PolicyEntry], shared: dict, args,
               runner_cmds: list[np.ndarray] | None = None,
               segment_cmds: list[dict] | None = None,
               burn_in_s: float = 0.0) -> None:
    """Render all panels into one mp4 grid.

    ``runner_cmds`` (vx-sweep): each panel gets one fixed command.
    ``segment_cmds`` (command-grid): panel i's command is ``_segment_command(segment_cmds[i], t)``
    at sim time ``t``, i.e. per-maneuver ramps/holds. Before recording, each panel is warmed up
    for ``burn_in_s`` seconds at its maneuver's start command (phase clock + joints settle, no
    frames saved).
    """
    renderers = [mujoco.Renderer(r.model, height=int(args.video_height), width=int(args.video_width))
                 for r in runners]
    cams = [r._make_follow_camera() for r in runners]
    frames: List[np.ndarray] = []
    dt_control = runners[0].dt_control
    target_frames = max(1, int(args.duration / dt_control))
    rows, cols = _grid_shape(len(runners), args.layout_cols)
    min_zs = [r._pelvis_z() for r in runners]
    pelvis_height = float(runners[0].spawn_pos[2])
    t0 = time.perf_counter()

    def _panel_cmd(i: int, sim_t: float) -> np.ndarray | None:
        if segment_cmds is not None:
            return _segment_command(segment_cmds[i], sim_t)
        return runner_cmds[i] if runner_cmds is not None else None

    # ---- warm-up (command-grid only): each panel at its maneuver start command ----
    if burn_in_s > 0.0 and segment_cmds is not None:
        burn_steps = max(1, int(burn_in_s / dt_control))
        print(f"[comparison] burning in {burn_steps} steps ({burn_in_s:.1f}s) per panel at "
              f"maneuver start commands ...", flush=True)
        for _ in range(burn_steps):
            for i, r in enumerate(runners):
                cmd = _panel_cmd(i, 0.0)
                _step_one_tick(r, shared, args.auto_reset, args.keep_cmd_on_fall, cmd=cmd)
        for i, r in enumerate(runners):
            r._resets = 0
            r._vel_accum = np.zeros(3, dtype=np.float64)
            r._vel_count = 0

    try:
        for i, r in enumerate(runners):
            cmd = _panel_cmd(i, 0.0)
            if cmd is None:
                _sync_shared(r, shared)
            else:
                r.command_vel[:] = cmd
                r._clamp_command()
                r.paused = bool(shared["paused"])
        frames.append(_render_grid_frame(runners, entries, cams, renderers, rows, cols, pelvis_height))
        while len(frames) < target_frames:
            if shared["stop"]:
                shared["cmd"][:] = 0.0
                shared["stop"] = False
            sim_t = len(frames) * dt_control
            for i, r in enumerate(runners):
                _step_one_tick(r, shared, args.auto_reset, args.keep_cmd_on_fall,
                               cmd=_panel_cmd(i, sim_t))
            min_zs = [min(min_z, r._pelvis_z()) for min_z, r in zip(min_zs, runners)]
            frames.append(_render_grid_frame(runners, entries, cams, renderers, rows, cols, pelvis_height))
    finally:
        for rend in renderers:
            rend.close()
    out = args.headless_video
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    ok = (_save_with_imageio(frames, out, float(args.video_fps))
          or _save_with_cv2(frames, out, float(args.video_fps)))
    if not ok:
        raise RuntimeError("failed to write MP4; install imageio[ffmpeg] or opencv-python")
    h, w = frames[0].shape[:2]
    print(f"[comparison] wrote {out}  panels={len(runners)} layout={cols}x{rows} "
          f"frames={len(frames)}  {w}x{h} @ {args.video_fps}fps  "
          f"(render took {time.perf_counter() - t0:.1f}s)")
    _write_reset_summary(out, runners, entries, min_zs, args, len(frames), rows, cols, commands=runner_cmds)


def run_comparison(args, cfg_factory=None) -> None:
    robot = args.robot
    if robot not in ROBOTS:
        sys.exit(f"[comparison] unknown robot '{robot}'; choose from {list(ROBOTS)}")
    runner_cmds: list[np.ndarray] | None = None
    segment_cmds: list[dict] | None = None
    if args.command_grid:
        if not args.headless_video:
            sys.exit("[comparison] --command-grid requires --headless-video (3x2 grid compose).")
        _cands = (list(args.policies or [])
                  + ([args.policyA] if args.policyA else [])
                  + ([args.policyB] if args.policyB else []))
        pols = [p for p in _cands if p]
        if len(pols) != 1:
            sys.exit("[comparison] --command-grid takes exactly one --policy (expanded to 6 panels).")
        entries = _build_command_grid_entries(pols[0], args.labels[0] if args.labels else None)
        segment_cmds = COMMAND_SEGMENTS
        if args.layout_cols is None:
            args.layout_cols = 2
        print(f"[comparison] command-grid: {pols[0]} -> {len(entries)} panels "
              f"({'; '.join(s['desc'] for s in COMMAND_SEGMENTS)})")
    elif args.vx_sweep:
        if not args.headless_video:
            sys.exit("[comparison] --vx-sweep requires --headless-video (grid compose; no live viewer).")
        _cands = (list(args.policies or [])
                  + ([args.policyA] if args.policyA else [])
                  + ([args.policyB] if args.policyB else []))
        pols = [p for p in _cands if p]
        if not pols:
            sys.exit("[comparison] --vx-sweep needs at least one policy.")
        base_entries = [_make_policy_entry(policy) for policy in pols]
        vy, wz = float(args.command[1]), float(args.command[2])
        entries = [
            PolicyEntry(input_path=entry.input_path, resolved_path=entry.resolved_path,
                        label=f"vx={vx:g} {Path(entry.folder_path).name}", ckpt_name=entry.ckpt_name,
                        folder_path=entry.folder_path)
            for vx in args.vx_sweep
            for entry in base_entries
        ]
        runner_cmds = [
            np.array([float(vx), vy, wz], dtype=np.float64)
            for vx in args.vx_sweep
            for _ in base_entries
        ]
        if args.layout_cols is None:
            args.layout_cols = len(base_entries)
        print(f"[comparison] vx-sweep: {len(base_entries)} policies over vx={list(args.vx_sweep)} "
              f"(vy={vy}, wz={wz}) -> {len(entries)} panels")
    else:
        entries = _collect_policy_entries(args)
    panel_cmds = _collect_panel_commands(args, len(entries))
    profile = COMMAND_PROFILES[args.command_profile]

    runners: List[MujocoAmpRunner] = []
    for entry in entries:
        cfg = cfg_factory() if cfg_factory is not None else ROBOTS[robot]()  # fresh mutable cfg per runner
        if args.base_height is not None:
            cfg.base_z = float(args.base_height)    # lower stance, e.g. 1.18 for seed41_pure_RL
        configure_heading_anchor(cfg, lock_heading=args.lock_heading,
                                 heading_k=args.heading_k, heading_d=args.heading_d)
        if args.gait_cycle is not None:
            cfg.gait_cycle = float(args.gait_cycle)
        if args.gait_air_ratio is not None:
            cfg.gait_air_ratio = (float(args.gait_air_ratio), float(args.gait_air_ratio))
        cfg.gait_event_reset = bool(args.event_reset)
        cfg.gait_cycle_adaptive = bool(args.gait_cycle_adaptive)
        if args.step_len is not None:
            cfg.step_len = float(args.step_len)
        if args.gait_cycle_min is not None:
            cfg.gait_cycle_min = float(args.gait_cycle_min)
        if args.gait_cycle_max is not None:
            cfg.gait_cycle_max = float(args.gait_cycle_max)
        r = MujocoAmpRunner(cfg, policy_path=entry.resolved_path, model_path=args.model,
                            terrain=args.terrain, terrain_level=args.terrain_level,
                            terrain_mesh=args.terrain_mesh, terrain_assets=args.terrain_assets)
        if profile is not None:
            r.set_command_ranges(profile)
        r._resets = 0
        r._vel_accum = np.zeros(3, dtype=np.float64)  # drift instrumentation: mean measured velocity
        r._vel_count = 0
        runners.append(r)
        print(f"[comparison] {entry.label}: {entry.resolved_path} ({r.policy_kind}) actor_in={r.actor_in_dim} "
              f"num_action={r.num_action} frame={r.frame_dim}")

    base = runners[0]
    print(f"[comparison] gait_cycle={base.cfg.gait_cycle:.3f}s "
          f"air_ratio={base.cfg.gait_air_ratio} phase_offset={base.cfg.gait_phase_offset} "
          f"low_speed_threshold={base.cfg.low_speed_threshold:.3f} "
          f"event_reset={base.cfg.gait_event_reset} "
          f"adaptive={base.cfg.gait_cycle_adaptive} "
          f"step_len={base.cfg.step_len:.3f} cycle_range=[{base.cfg.gait_cycle_min:.3f},{base.cfg.gait_cycle_max:.3f}]")
    for idx, runner in enumerate(runners[1:], start=1):
        if runner.num_action != base.num_action:
            sys.exit(
                f"[comparison] num_action mismatch policy 0={base.num_action} policy {idx}={runner.num_action}; "
                f"use the same --robot for all policies."
            )
        if runner.cfg.name != base.cfg.name:
            sys.exit("[comparison] robot mismatch between policies.")
        if not np.isclose(runner.spawn_pos[2], base.spawn_pos[2], atol=1e-6):
            sys.exit(
                f"[comparison] pelvis spawn-height mismatch: policy 0={base.spawn_pos[2]:.4f} "
                f"policy {idx}={runner.spawn_pos[2]:.4f}. Use runners from the same _sim2sim_core config."
            )
        if not np.isclose(runner.cfg.base_z, base.cfg.base_z, atol=1e-6):
            sys.exit(
                f"[comparison] pelvis height reference mismatch: policy 0={base.cfg.base_z:.4f} "
                f"policy {idx}={runner.cfg.base_z:.4f}. Use runners from the same _sim2sim_core config."
            )

    shared = {"cmd": np.array(args.command, dtype=np.float64),
              "paused": False, "reset": False, "stop": False}

    if args.headless_video:
        _run_video(runners, entries, shared, args,
                   runner_cmds=(panel_cmds or runner_cmds),
                   segment_cmds=segment_cmds,
                   burn_in_s=float(args.burn_in))
    else:
        _run_live(runners, entries, shared, args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-policy Z1 comparison sim2sim (MuJoCo, CPU).")
    p.add_argument("--policy", dest="policies", action="append", default=None,
                   help="ckpt .pt or dir (newest .pt). Repeat for 2+ panels.")
    p.add_argument("--label", dest="labels", action="append", default=None,
                   help="display label for the matching --policy. Repeat in the same order.")
    p.add_argument("--policyA", default=None, help="legacy: ckpt .pt or dir (newest .pt) for window A")
    p.add_argument("--policyB", default=None, help="legacy: ckpt .pt or dir (newest .pt) for window B")
    p.add_argument("--label-A", default=None, help="display label for A (default: policy stem)")
    p.add_argument("--label-B", default=None, help="display label for B (default: policy stem)")
    p.add_argument("--robot", default="z1", choices=list(ROBOTS))
    p.add_argument("--model", default=None, help="MuJoCo XML (default: Z1 edited XML from the calling entry script)")
    p.add_argument("--command", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("VX", "VY", "WZ"),
                   help="shared velocity command [vx vy wz]")
    p.add_argument("--duration", type=float, default=120.0, help="sim seconds (shared)")
    p.add_argument("--command-profile", choices=list(COMMAND_PROFILES), default="unbounded")
    p.add_argument("--gait-cycle", type=float, default=None,
                   help="Fixed gait cycle (s) applied to every runner. Default: per-robot (Z1 1.0).")
    p.add_argument("--gait-air-ratio", type=float, default=None,
                   help="Air (swing) fraction for both feet. Seed007 uses 0.6; default is per-robot (Z1=0.5).")
    p.add_argument("--event-reset", action="store_true",
                   help="Enable closed-loop event-reset gait on every runner (seed006d).")
    p.add_argument("--gait-cycle-adaptive", action="store_true",
                   help="Command-adaptive stride period on every runner (seed006e/006f): "
                        "gait_cycle = clamp(step_len/speed, gait_cycle_min, gait_cycle_max).")
    p.add_argument("--step-len", type=float, default=None, help="Stride length for --gait-cycle-adaptive (default 0.6).")
    p.add_argument("--gait-cycle-min", type=float, default=None, help="Fastest period for --gait-cycle-adaptive (default 0.4).")
    p.add_argument("--gait-cycle-max", type=float, default=None, help="Slowest/stand period for --gait-cycle-adaptive (default 1.0).")
    p.add_argument("--auto-reset", action="store_true", help="per-runner fall reset (teleport to stand)")
    p.add_argument("--keep-cmd-on-fall", action="store_true", help="with --auto-reset, keep cmd across reset")
    p.add_argument("--terrain", choices=["plane", "gravel"], default="plane")
    p.add_argument("--terrain-level", type=int, default=5)
    p.add_argument("--terrain-mesh", default=None)
    p.add_argument("--terrain-assets", default=None)
    p.add_argument("--lock-heading", action="store_true")
    p.add_argument("--heading-k", type=float, default=0.0)
    p.add_argument("--heading-d", type=float, default=0.0)
    p.add_argument("--headless-video", default=None, help="render all panels to this mp4 (no viewer)")
    p.add_argument("--video-fps", type=float, default=50.0)
    p.add_argument("--video-width", type=int, default=640)
    p.add_argument("--video-height", type=int, default=368)
    p.add_argument("--layout-cols", type=int, default=None,
                   help="number of columns for headless grid output (default: auto square-ish layout)")
    p.add_argument("--vx-sweep", dest="vx_sweep", nargs="+", type=float, default=None,
                   help="render ONE policy across these vx values as a grid (one panel per vx); "
                        "vy/wz are taken from --command. Requires exactly one --policy and "
                        "--headless-video. e.g. --policy ckpt.pt --vx-sweep 0 1 2 3 4 5 6 7 "
                        "--layout-cols 2 --headless-video grid.mp4")
    p.add_argument("--command-grid", action="store_true",
                   help="Render one policy as a 3x2 grid, one panel per scripted maneuver "
                        "(a-f: vx 0->2 / vy -0.5 / wz 0->1.5 / vx -1.0 / vx 1.5 wz 1.0 / vx 1.0). "
                        "Takes exactly one --policy; requires --headless-video.")
    p.add_argument("--burn-in", type=float, default=0.0,
                   help="Seconds to warm up each panel at its maneuver start-command before "
                        "recording begins (only in --command-grid mode).")
    p.add_argument("--panel-command", dest="panel_command", nargs=3, type=float, action="append", default=None,
                   metavar=("VX", "VY", "WZ"),
                   help="per-panel velocity command; repeat once per panel. Use with repeated --policy entries.")
    p.add_argument("--base-height", type=float, default=None,
                   help="Override pelvis spawn + fall-reference height (cfg.base_z). "
                        "Use 1.18 for seed41_pure_RL (lower stance) vs the XS default 1.25.")
    return p


def main() -> None:
    run_comparison(build_parser().parse_args())


if __name__ == "__main__":
    main()
