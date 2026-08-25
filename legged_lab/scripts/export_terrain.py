# Copyright (c) 2025-2026, The Legged Lab / Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Export an IsaacLab training terrain to MuJoCo assets (STL + origins JSON).

Builds the same ``TerrainGenerator`` the env uses (``GRAVEL_TERRAINS_CFG`` / ``ROUGH_TERRAINS_CFG``
from ``legged_lab.terrains``) so the exported mesh is faithful to training, then dumps:

  * ``<cfg>_terrain.stl``     — the merged terrain trimesh (one collision mesh for MuJoCo)
  * ``<cfg>_origins.json``    — per-difficulty-row spawn origins {level: {x,y,z}}

so the CPU sim2sim (``legged_lab/scripts/z1/_sim2sim_core.py``) can pick a difficulty level via
``--terrain-level L`` (row 0 = easiest/flat, row 9 = hardest).

The terrain is narrowed (``num_cols`` reduced, smaller ``border_width``) relative to the training
grid so the STL stays small enough for MuJoCo collision; per-row difficulty and sub-terrain types
are unchanged.

Because ``isaaclab.terrains`` imports USD (``pxr``), this must run under the IsaacSim app
(``AppLauncher``). Run on the A100 (``isaaclab_232`` env), headless on a free device:

    python legged_lab/scripts/export_terrain.py --headless --device cuda:4 \
        --out-dir /data/pan-hh/gravel_terrain --cfg gravel
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import trimesh


def _write_binary_stl(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write a binary STL (one solid, little-endian). Fallback if trimesh.export is unavailable."""
    verts = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    tri = verts[faces]  # (F, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    norm[norm[:, 0] == 0] = 1.0
    n = n / norm
    with open(path, "wb") as f:
        f.write(b"\x00" * 80)
        f.write(struct.pack("<I", len(faces)))
        for ni, tri_i in zip(n, tri):
            f.write(struct.pack("<3f", *ni))
            for v in tri_i:
                f.write(struct.pack("<3f", *v))
            f.write(b"\x00\x00")


def _export_mesh(mesh, stl_path: str) -> str:
    """Try trimesh.export; fall back to a manual binary STL writer."""
    try:
        mesh.export(stl_path)  # trimesh picks STL from the .stl extension
        return "trimesh"
    except Exception as exc:  # pragma: no cover - fallback path
        print(f"[export] trimesh.export failed ({exc!r}); writing binary STL manually.")
        _write_binary_stl(stl_path, mesh.vertices, mesh.faces)
        return "manual"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, help="Output directory (created if missing).")
    parser.add_argument("--cfg", default="gravel", choices=["gravel", "rough"], help="Which terrain preset to export.")
    parser.add_argument("--num-cols", type=int, default=4,
                        help="Cells per difficulty row (variety per level). The full mesh is split "
                             "per-row on export so each STL stays under MuJoCo's 200k-face/mesh limit.")
    parser.add_argument("--border-width", type=float, default=1.0, help="Flat border ring width (m).")
    parser.add_argument("--resolution", type=float, default=None,
                        help="Heightfield cell size (m). Default: the training horizontal_scale "
                             "(0.1m) so slopes/roughness aren't stairstepped. Coarser = faster raster "
                             "but chunkier terrain (harder than training).")

    # AppLauncher args (--headless, --device, ...) — needed so isaaclab.terrains can import pxr/USD.
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app_launcher = AppLauncher(args)
    # isaaclab.terrains imports `from pxr import Usd`, which only resolves after the app launches.

    from legged_lab.terrains.terrain_generator_cfg import GRAVEL_TERRAINS_CFG, ROUGH_TERRAINS_CFG
    from isaaclab.terrains import TerrainGenerator

    src_cfg = GRAVEL_TERRAINS_CFG if args.cfg == "gravel" else ROUGH_TERRAINS_CFG
    cfg = deepcopy(src_cfg)
    cfg.num_cols = args.num_cols
    cfg.border_width = args.border_width
    cfg.use_cache = False

    print(f"[export] cfg={args.cfg} rows={cfg.num_rows} cols={cfg.num_cols} "
          f"size={cfg.size} border={cfg.border_width} sub_terrains={list(cfg.sub_terrains)}", flush=True)
    gen = TerrainGenerator(cfg=cfg)

    # IsaacLab TerrainGenerator exposes the merged mesh + per-cell origins.
    mesh = getattr(gen, "terrain_mesh", None)
    origins = getattr(gen, "terrain_origins", None)
    if mesh is None or origins is None:
        avail = [a for a in dir(gen) if not a.startswith("_")]
        raise RuntimeError(
            f"TerrainGenerator has no terrain_mesh/terrain_origins (mesh={mesh is None}, "
            f"origins={origins is None}). Available attrs: {avail}")

    n_faces = int(len(mesh.faces))
    print(f"[export] full mesh: {n_faces} faces, {len(mesh.vertices)} verts", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Rasterize the mesh into a MuJoCo heightfield (.hfd). A heightfield gives stable box-vs-ground
    # contacts (a contact patch, like a plane), whereas a mesh geom yields wobbly single-point
    # contacts that the policy can't balance on. Grid resolution is coarser than the 0.1m training
    # heightfield to keep the ray-cast cheap (0.25m is plenty for contact).
    res = float(args.resolution) if args.resolution else float(cfg.horizontal_scale)
    xmin, ymin, _ = mesh.bounds[0]
    xmax, ymax, zmax = mesh.bounds[1]
    xs = np.arange(xmin, xmax + res, res)
    ys = np.arange(ymin, ymax + res, res)
    nx, ny = len(xs), len(ys)
    gx, gy = np.meshgrid(xs, ys)  # (ny, nx)
    origins_ray = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, zmax + 2.0)], axis=1)
    dirs = np.tile([0.0, 0.0, -1.0], (origins_ray.shape[0], 1))
    n_rays = origins_ray.shape[0]
    print(f"[export] rasterizing heightfield {ny}x{nx} ({n_rays} rays @ {res:.2f}m)...", flush=True)
    height = np.zeros(n_rays, dtype=np.float64)
    # Use intersects_first (one triangle id per ray) in chunks. intersects_location returns bogus
    # ray indices for large ray counts in trimesh 4.5.x; intersects_first avoids that, and we solve
    # the vertical ray <-> triangle plane for z ourselves.
    chunk = 8192
    all_verts = np.asarray(mesh.vertices)
    all_faces = np.asarray(mesh.faces)
    for i in range(0, n_rays, chunk):
        o = origins_ray[i:i + chunk]
        dr = dirs[i:i + chunk]
        try:
            tri_id = mesh.ray.intersects_first(o, dr)  # (len(o),), -1 if miss
        except Exception as exc:
            print(f"[export] WARNING: ray-cast chunk@{i} failed ({exc!r}).", flush=True)
            continue
        hit = tri_id >= 0
        if not hit.any():
            continue
        f = all_faces[tri_id[hit]]            # (M,3)
        v0 = all_verts[f[:, 0]]; v1 = all_verts[f[:, 1]]; v2 = all_verts[f[:, 2]]
        nrm = np.cross(v1 - v0, v2 - v0)      # (M,3)
        nz = nrm[:, 2]
        ok = np.abs(nz) > 1e-9                # skip near-vertical (wall) triangles
        if not ok.any():
            continue
        oh = o[hit][ok]; v0o = v0[ok]; no = nrm[ok]
        z_hit = v0o[:, 2] - (no[:, 0] * (oh[:, 0] - v0o[:, 0]) + no[:, 1] * (oh[:, 1] - v0o[:, 1])) / no[:, 2]
        gidx = (np.where(hit)[0])[ok] + i     # global ray index
        np.maximum.at(height, gidx, z_hit)    # top surface (ray from above hits highest first)
    height = height.reshape(ny, nx)
    hmax = float(height.max())
    if hmax <= 1e-6:
        hmax = 1.0
    height_norm = (height / hmax).astype(np.float32)
    # .hfd layout: int32 nrow + int32 ncol + nrow*ncol float32 (row-major, MuJoCo scales by size[2]=hmax)
    hfd_path = out_dir / f"{args.cfg}.hfd"
    with open(hfd_path, "wb") as f:
        f.write(struct.pack("<ii", ny, nx))
        f.write(height_norm.tobytes())
    hx = (xmax - xmin) / 2.0
    hy = (ymax - ymin) / 2.0
    cx = (xmax + xmin) / 2.0
    cy = (ymax + ymin) / 2.0
    print(f"[export] HField : {hfd_path}  ({ny}x{nx}, hmax={hmax:.3f}m, extent {2*hx:.0f}x{2*hy:.0f}m, "
          f"center=({cx:.1f},{cy:.1f}))", flush=True)

    # Per-level spawn origins (unchanged world coords; heightfield is placed so its bbox matches the mesh).
    origins = np.asarray(origins)
    mid_col = origins.shape[1] // 2
    levels = {}
    for r in range(origins.shape[0]):
        o = origins[r, mid_col]
        levels[r] = {"x": float(o[0]), "y": float(o[1]), "z": float(o[2])}

    json_path = out_dir / f"{args.cfg}_origins.json"
    json_path.write_text(json.dumps({
        "preset": args.cfg,
        "hfield_hfd": hfd_path.name,
        "hfield_nrow": int(ny),
        "hfield_ncol": int(nx),
        "hfield_size": [round(hx, 4), round(hy, 4), round(hmax, 4), round(res, 4)],
        "hfield_geom_pos": [round(cx, 4), round(cy, 4), 0.0],
        "num_rows": int(origins.shape[0]),
        "num_cols": int(origins.shape[1]),
        "mid_col_used": int(mid_col),
        "difficulty_axis": "row",
        "row_to_difficulty": {str(r): round(r / max(1, origins.shape[0] - 1), 4) for r in range(origins.shape[0])},
        "levels": levels,
        "spawn_note": ("Load the .hfd as a MuJoCo <geom type='hfield'> at geom_pos with the given "
                       "hfield_size; spawn the robot at the chosen level's (x, y) with "
                       "pelvis_z = z + robot.base_z. Level 0 = easiest (near-flat), highest = hardest."),
    }, indent=2))
    print(f"[export] JSON : {json_path}  ({len(levels)} levels)", flush=True)
    print("[export] done.", flush=True)
    # AppLauncher in this IsaacLab version has no clean close(); the process simply exits.
    # Outputs are already flushed above, so a best-effort close (if it existed) is unnecessary.


if __name__ == "__main__":
    main()
