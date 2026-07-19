"""Unified terrain generators for Z1 MuJoCo playback and hfield diagnostics.

This module owns both terrain artifacts that used to live in separate scripts:

* merge-safe standalone MJCF files for ``scripts/z1/sim2sim.py``. These contain
  only ``<worldbody>`` geoms using box/plane primitives because sim2sim grafts
  worldbody children into the robot XML and does not copy ``<asset>``.
* MuJoCo ``.hfd`` heightfield assets plus JSON metadata for consumers that can
  load hfield assets directly, such as the sibling IsaacLab sim2sim tools.

The two formats share the same curriculum constants where practical, but they
serve different MuJoCo loading contracts. The MJCF path stays asset-free for
compatibility; the hfield path keeps the faithful continuous terrain.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

import numpy as np


def _find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "scripts" / "z1").is_dir() and (parent / "training").is_dir():
            return parent
        if (parent / "legged_lab" / "scripts" / "z1").is_dir():
            return parent
    return Path(__file__).resolve().parents[2]


def _default_out_root(repo_root: Path) -> Path:
    if (repo_root / "training").is_dir():
        return repo_root / "training" / "src" / "assets" / "terrains"
    return repo_root / "checkpoints" / "sim2sim_terrain"


REPO_ROOT = _find_repo_root()
DEFAULT_OUT_ROOT = _default_out_root(REPO_ROOT)

# Training ground friction (MJLab Z1):
# see docs/sim2sim_terrain_friction_isaaclab_vs_mjlab.md.
DEFAULT_FRICTION = (0.6, 0.6, 0.6)

MJCF_PRESETS = ("flat", "stairs", "slope", "boxes", "rough")
HFIELD_PRESETS = ("mjlab_gravel",)
PRESETS = MJCF_PRESETS + HFIELD_PRESETS

TerrainPreset = Literal["mjlab_gravel"]


def _fmt_vec(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def add_geom(
    worldbody: ET.Element,
    name: str,
    geom_type: str,
    size,
    pos,
    *,
    friction=DEFAULT_FRICTION,
    rgba=(0.55, 0.57, 0.62, 1.0),
    euler=None,
    contype: int = 1,
    conaffinity: int = 1,
) -> ET.Element:
    """Append a ``<geom>`` with sim2sim merge-compatible defaults."""
    attrib = {
        "name": name,
        "type": geom_type,
        "size": _fmt_vec(size),
        "pos": _fmt_vec(pos),
        "contype": str(contype),
        "conaffinity": str(conaffinity),
        "friction": _fmt_vec(friction),
        "rgba": _fmt_vec(rgba),
    }
    if euler is not None:
        attrib["euler"] = _fmt_vec(euler)
    return ET.SubElement(worldbody, "geom", attrib)


def add_base_plane(worldbody: ET.Element, tx: float, ty: float, friction) -> None:
    """Flat ground at z=0 for the spawn-safe landing platform."""
    add_geom(
        worldbody,
        name="base",
        geom_type="plane",
        size=(tx, ty, 0.1),
        pos=(0.0, 0.0, 0.0),
        friction=friction,
        rgba=(0.32, 0.34, 0.38, 1.0),
    )


def build_flat(worldbody, *, tx, ty, home_clear, friction, rng, **_):
    add_base_plane(worldbody, tx, ty, friction)


def build_stairs(
    worldbody,
    *,
    tx,
    ty,
    home_clear,
    friction,
    steps=5,
    step_width=0.30,
    step_height=0.07,
    **_,
):
    """Ascending box staircase aligned with training step defaults."""
    add_base_plane(worldbody, tx, ty, friction)
    for i in range(steps):
        top_z = (i + 1) * step_height
        cx = home_clear + (i + 0.5) * step_width
        add_geom(
            worldbody,
            name=f"stair_{i}",
            geom_type="box",
            size=(step_width / 2.0, ty, top_z / 2.0),
            pos=(cx, 0.0, top_z / 2.0),
            friction=friction,
            rgba=(0.62, 0.50, 0.36, 1.0),
        )

    plat_w = max(step_width * 2, 0.6)
    plat_top = steps * step_height
    add_geom(
        worldbody,
        name="stair_top",
        geom_type="box",
        size=(plat_w / 2.0, ty, plat_top / 2.0),
        pos=(home_clear + steps * step_width + plat_w / 2.0, 0.0, plat_top / 2.0),
        friction=friction,
        rgba=(0.62, 0.50, 0.36, 1.0),
    )


def build_slope(
    worldbody,
    *,
    tx,
    ty,
    home_clear,
    friction,
    slope="up",
    slope_angle=8.0,
    slope_length=3.0,
    **_,
):
    """Shallow ramp(s) as tilted thin boxes."""
    add_base_plane(worldbody, tx, ty, friction)
    a = math.radians(slope_angle)
    thick = 0.05
    cursor = home_clear

    def _ramp(name, x0, rising: bool):
        ea = -a if rising else a
        cx = x0 + (slope_length / 2.0) * math.cos(a)
        cz = (slope_length / 2.0) * math.sin(a)
        add_geom(
            worldbody,
            name=name,
            geom_type="box",
            size=(slope_length / 2.0, ty, thick / 2.0),
            pos=(cx, 0.0, cz),
            euler=(0.0, ea, 0.0),
            friction=friction,
            rgba=(0.45, 0.55, 0.45, 1.0),
        )

    if slope in ("up", "both"):
        _ramp("slope_up", cursor, rising=True)
        cursor += slope_length * math.cos(a)
    if slope in ("both", "down"):
        plat_h = slope_length * math.sin(a)
        plat_w = max(0.8, slope_length * 0.5)
        add_geom(
            worldbody,
            name="slope_plat",
            geom_type="box",
            size=(plat_w / 2.0, ty, plat_h / 2.0),
            pos=(cursor + plat_w / 2.0, 0.0, plat_h / 2.0),
            friction=friction,
            rgba=(0.45, 0.55, 0.45, 1.0),
        )
        cursor += plat_w
        _ramp("slope_down", cursor, rising=False)


def build_boxes(
    worldbody,
    *,
    tx,
    ty,
    home_clear,
    friction,
    grid_width=0.45,
    box_height=0.10,
    seed=0,
    **_,
):
    """Random grid of low boxes, matching the gravel grid constants."""
    add_base_plane(worldbody, tx, ty, friction)
    rng = np.random.default_rng(seed)
    region_x = tx - home_clear
    nx = max(1, int(region_x // grid_width))
    ny = max(1, int((2.0 * ty) // grid_width))
    idx = 0
    for ix in range(nx):
        for iy in range(ny):
            h = float(rng.uniform(0.0, box_height))
            if h < 0.005:
                continue
            cx = home_clear + (ix + 0.5) * grid_width
            cy = -ty + (iy + 0.5) * grid_width
            add_geom(
                worldbody,
                name=f"box_{idx}",
                geom_type="box",
                size=(grid_width / 2.0 * 0.92, grid_width / 2.0 * 0.92, h / 2.0),
                pos=(cx, cy, h / 2.0),
                friction=friction,
                rgba=(0.50, 0.50, 0.55, 1.0),
            )
            idx += 1


def build_rough(
    worldbody,
    *,
    tx,
    ty,
    home_clear,
    friction,
    cell=0.30,
    noise_range=(-0.02, 0.04),
    seed=0,
    **_,
):
    """Coarse box-grid substitute for a rough hfield."""
    add_base_plane(worldbody, tx, ty, friction)
    rng = np.random.default_rng(seed)
    region_x = tx - home_clear
    nx = max(1, int(region_x // cell))
    ny = max(1, int((2.0 * ty) // cell))
    taper = max(cell, 0.3)
    idx = 0
    for ix in range(nx):
        cx = home_clear + (ix + 0.5) * cell
        edge_dist = cx - home_clear
        w = min(1.0, edge_dist / taper)
        for iy in range(ny):
            h = float(rng.uniform(noise_range[0], noise_range[1])) * w
            h = max(0.0, h)
            if h < 0.004:
                continue
            cy = -ty + (iy + 0.5) * cell
            add_geom(
                worldbody,
                name=f"bump_{idx}",
                geom_type="box",
                size=(cell / 2.0 * 0.96, cell / 2.0 * 0.96, h / 2.0),
                pos=(cx, cy, h / 2.0),
                friction=friction,
                rgba=(0.46, 0.48, 0.52, 1.0),
            )
            idx += 1


PRESET_BUILDERS = {
    "flat": build_flat,
    "stairs": build_stairs,
    "slope": build_slope,
    "boxes": build_boxes,
    "rough": build_rough,
}


def build_worldbody(preset: str, params: dict) -> ET.Element:
    if preset not in PRESET_BUILDERS:
        raise ValueError(f"unsupported MJCF terrain preset: {preset}")
    worldbody = ET.Element("worldbody")
    rng = np.random.default_rng(params.get("seed", 0))
    PRESET_BUILDERS[preset](worldbody, rng=rng, **params)
    return worldbody


def write_xml(worldbody: ET.Element, out_path: Path, preset: str) -> None:
    mujoco_el = ET.Element("mujoco", {"model": f"z1_terrain_{preset}"})
    ET.SubElement(mujoco_el, "compiler", {"angle": "radian", "autolimits": "true"})
    mujoco_el.append(worldbody)
    ET.indent(mujoco_el, space="  ")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ET.tostring(mujoco_el, encoding="unicode"), encoding="utf-8")


def validate_mjcf(path: Path) -> None:
    """Compile with MuJoCo to confirm the standalone MJCF loads."""
    import mujoco

    mujoco.MjModel.from_xml_path(str(path))


def generate_mjcf_terrain(
    out_path: Path,
    *,
    preset: str = "stairs",
    extent: tuple[float, float] = (6.0, 4.0),
    home_clear: float = 1.5,
    friction=DEFAULT_FRICTION,
    seed: int = 0,
    steps: int = 5,
    step_width: float = 0.30,
    step_height: float = 0.07,
    slope: str = "up",
    slope_angle: float = 8.0,
    slope_length: float = 3.0,
    grid_width: float = 0.45,
    box_height: float = 0.10,
    cell: float = 0.30,
    noise_range: tuple[float, float] = (-0.02, 0.04),
    validate: bool = False,
) -> Path:
    """Generate an asset-free standalone terrain MJCF."""
    tx, ty = extent
    params = dict(
        preset=preset,
        tx=float(tx),
        ty=float(ty),
        home_clear=float(home_clear),
        friction=tuple(friction),
        seed=int(seed),
        steps=int(steps),
        step_width=float(step_width),
        step_height=float(step_height),
        slope=slope,
        slope_angle=float(slope_angle),
        slope_length=float(slope_length),
        grid_width=float(grid_width),
        box_height=float(box_height),
        cell=float(cell),
        noise_range=tuple(noise_range),
    )
    worldbody = build_worldbody(preset, params)
    write_xml(worldbody, Path(out_path), preset)
    if validate:
        validate_mjcf(Path(out_path))
    return Path(out_path)


def generate_mjlab_terrain_assets(
    out_dir: Path,
    *,
    preset: TerrainPreset = "mjlab_gravel",
    num_rows: int = 10,
    num_cols: int = 4,
    subterrain_size: tuple[float, float] = (8.0, 8.0),
    border_width: float = 1.0,
    resolution: float = 0.1,
    seed: int = 0,
    overwrite: bool = False,
) -> Path:
    """Generate MuJoCo hfield assets compatible with gravel sim2sim loading."""
    if preset != "mjlab_gravel":
        raise ValueError(f"unsupported hfield terrain preset: {preset}")
    out_dir = Path(out_dir)
    json_path = out_dir / "gravel_origins.json"
    hfd_path = out_dir / "gravel.hfd"
    if not overwrite and json_path.is_file() and hfd_path.is_file():
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))

    sx, sy = subterrain_size
    total_x = num_rows * sx + 2.0 * border_width
    total_y = num_cols * sy + 2.0 * border_width
    ncol = int(round(total_x / resolution)) + 1
    nrow = int(round(total_y / resolution)) + 1
    xs = np.linspace(-total_x / 2.0, total_x / 2.0, ncol)
    ys = np.linspace(-total_y / 2.0, total_y / 2.0, nrow)
    height = np.zeros((nrow, ncol), dtype=np.float64)

    row_x0 = -num_rows * sx / 2.0
    col_y0 = -num_cols * sy / 2.0
    type_names = _curriculum_column_types(num_cols)

    levels: dict[str, dict[str, float]] = {}
    mid_col = num_cols // 2
    for row in range(num_rows):
        difficulty = (row + rng.uniform()) / float(max(1, num_rows))
        for col in range(num_cols):
            x0 = row_x0 + row * sx
            x1 = x0 + sx
            y0 = col_y0 + col * sy
            y1 = y0 + sy
            patch = _make_patch(type_names[col], sx, sy, resolution, difficulty, rng)
            _paste_patch(height, xs, ys, patch, x0, x1, y0, y1)

        origin_x = row_x0 + (row + 0.5) * sx
        origin_y = col_y0 + (mid_col + 0.5) * sy
        origin_z = _sample_height_array(height, xs, ys, origin_x, origin_y)
        levels[str(row)] = {"x": float(origin_x), "y": float(origin_y), "z": float(origin_z)}

    z_min = float(height.min())
    z_max = float(height.max())
    z_span = max(z_max - z_min, 1e-6)
    height_norm = ((height - z_min) / z_span).astype(np.float32)
    with hfd_path.open("wb") as f:
        f.write(struct.pack("<ii", int(nrow), int(ncol)))
        f.write(height_norm.tobytes())

    metadata = {
        "preset": preset,
        "generator": "unified_z1_terrain_generator",
        "source_reference": "magicbot_amp_mjlab/training/src/tasks/amp_loco/mdp/terrain.py",
        "hfield_hfd": hfd_path.name,
        "hfield_nrow": int(nrow),
        "hfield_ncol": int(ncol),
        "hfield_size": [
            round(total_x / 2.0, 4),
            round(total_y / 2.0, 4),
            round(z_span, 4),
            round(resolution, 4),
        ],
        "hfield_geom_pos": [0.0, 0.0, round(z_min, 4)],
        "num_rows": int(num_rows),
        "num_cols": int(num_cols),
        "mid_col_used": int(mid_col),
        "row_to_difficulty": {str(r): round(r / max(1, num_rows - 1), 4) for r in range(num_rows)},
        "column_types": {str(i): name for i, name in enumerate(type_names)},
        "sub_terrains": {
            "random_rough": {"proportion": 0.2, "noise_range": [-0.02, 0.04], "noise_step": 0.02},
            "pyramid_slope_up": {"proportion": 0.3, "slope_range_deg": [0.0, 10.0], "platform_width": 2.0},
            "pyramid_slope_down": {"proportion": 0.3, "slope_range_deg": [0.0, 10.0], "platform_width": 2.0},
            "boxes": {"proportion": 0.2, "grid_width": 0.45, "grid_height_range": [0.0, 0.1]},
        },
        "levels": levels,
    }
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(
        f"[terrain-gen] wrote {hfd_path} + {json_path} | "
        f"hfield={nrow}x{ncol} extent={total_x:.1f}x{total_y:.1f}m "
        f"z=[{z_min:.3f},{z_max:.3f}]"
    )
    return out_dir


def _curriculum_column_types(num_cols: int) -> list[str]:
    names = ["random_rough", "pyramid_slope_up", "pyramid_slope_down", "boxes"]
    proportions = np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float64)
    cdf = np.cumsum(proportions / proportions.sum())
    out = []
    for col in range(num_cols):
        idx = int(np.min(np.where(col / num_cols + 0.001 < cdf)[0]))
        out.append(names[idx])
    return out


def _make_patch(
    terrain_type: str,
    sx: float,
    sy: float,
    res: float,
    difficulty: float,
    rng: np.random.Generator,
) -> np.ndarray:
    nx = int(round(sx / res)) + 1
    ny = int(round(sy / res)) + 1
    x = np.linspace(0.0, sx, nx)
    y = np.linspace(0.0, sy, ny)
    xx, yy = np.meshgrid(x, y)
    if terrain_type == "random_rough":
        patch = _random_rough_patch(ny, nx, difficulty, rng)
    elif terrain_type == "pyramid_slope_up":
        patch = _pyramid_slope_patch(xx, yy, sx, sy, difficulty, inverted=False)
    elif terrain_type == "pyramid_slope_down":
        patch = _pyramid_slope_patch(xx, yy, sx, sy, difficulty, inverted=True)
    elif terrain_type == "boxes":
        patch = _boxes_patch(xx, yy, sx, sy, difficulty, rng)
    else:
        raise ValueError(f"unknown terrain type: {terrain_type}")
    _zero_patch_border(patch, border_px=max(1, int(round(0.25 / res))))
    return patch


def _random_rough_patch(ny: int, nx: int, difficulty: float, rng: np.random.Generator) -> np.ndarray:
    low = -0.02 * difficulty
    high = 0.04 * difficulty
    values = rng.uniform(low, high, size=(ny, nx))
    return np.round(values / 0.02) * 0.02


def _pyramid_slope_patch(
    xx: np.ndarray,
    yy: np.ndarray,
    sx: float,
    sy: float,
    difficulty: float,
    *,
    inverted: bool,
) -> np.ndarray:
    slope = math.tan(math.radians(10.0)) * difficulty
    platform_half = 2.0 / 2.0
    cx = sx / 2.0
    cy = sy / 2.0
    dx = np.maximum(np.abs(xx - cx) - platform_half, 0.0)
    dy = np.maximum(np.abs(yy - cy) - platform_half, 0.0)
    dist = np.maximum(dx, dy)
    max_dist = max(min(sx, sy) / 2.0 - platform_half, 1e-6)
    h = slope * np.maximum(max_dist - dist, 0.0)
    return -h if inverted else h


def _boxes_patch(
    xx: np.ndarray,
    yy: np.ndarray,
    sx: float,
    sy: float,
    difficulty: float,
    rng: np.random.Generator,
) -> np.ndarray:
    grid_width = 0.45
    gx = np.floor(xx / grid_width).astype(int)
    gy = np.floor(yy / grid_width).astype(int)
    heights = rng.uniform(0.0, 0.1 * difficulty, size=(gx.max() + 1, gy.max() + 1))
    patch = heights[gx, gy]
    platform = 2.0 / 2.0
    center_mask = (np.abs(xx - sx / 2.0) <= platform) & (np.abs(yy - sy / 2.0) <= platform)
    patch[center_mask] = 0.0
    return patch


def _zero_patch_border(patch: np.ndarray, border_px: int) -> None:
    if border_px <= 0:
        return
    patch[:border_px, :] = 0.0
    patch[-border_px:, :] = 0.0
    patch[:, :border_px] = 0.0
    patch[:, -border_px:] = 0.0


def _paste_patch(
    target: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    patch: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> None:
    ix = np.where((xs >= x0) & (xs <= x1))[0]
    iy = np.where((ys >= y0) & (ys <= y1))[0]
    if len(ix) == 0 or len(iy) == 0:
        return
    py = np.linspace(0, patch.shape[0] - 1, len(iy)).round().astype(int)
    px = np.linspace(0, patch.shape[1] - 1, len(ix)).round().astype(int)
    target[np.ix_(iy, ix)] = patch[np.ix_(py, px)]


def _sample_height_array(height: np.ndarray, xs: np.ndarray, ys: np.ndarray, x: float, y: float) -> float:
    col = float(np.clip(np.interp(x, xs, np.arange(len(xs))), 0.0, len(xs) - 1))
    row = float(np.clip(np.interp(y, ys, np.arange(len(ys))), 0.0, len(ys) - 1))
    c0 = int(np.floor(col))
    r0 = int(np.floor(row))
    c1 = min(c0 + 1, len(xs) - 1)
    r1 = min(r0 + 1, len(ys) - 1)
    dc = col - c0
    dr = row - r0
    h0 = (1.0 - dc) * height[r0, c0] + dc * height[r0, c1]
    h1 = (1.0 - dc) * height[r1, c0] + dc * height[r1, c1]
    return float((1.0 - dr) * h0 + dr * h1)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--format",
        choices=("mjcf", "hfield", "both"),
        default="mjcf",
        help="Output format. 'mjcf' writes merge-safe box/plane MJCF terrain.",
    )
    parser.add_argument("--preset", choices=PRESETS, default="stairs")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output MJCF path for --format mjcf, or output directory for --format hfield. "
            "Defaults under training/src/assets/terrains."
        ),
    )
    parser.add_argument("--list", action="store_true", help="Print available presets and exit.")
    parser.add_argument("--validate", action="store_true", default=True, help="Compile generated MJCF with MuJoCo.")
    parser.add_argument("--no-validate", dest="validate", action="store_false")

    layout = parser.add_argument_group("mjcf layout")
    layout.add_argument("--extent", type=float, nargs=2, default=(6.0, 4.0), metavar=("TX", "TY"))
    layout.add_argument("--home-clear", type=float, default=1.5)
    layout.add_argument("--friction", type=float, nargs=3, default=DEFAULT_FRICTION, metavar=("SLIDE", "TORS", "ROLL"))

    stairs = parser.add_argument_group("mjcf stairs")
    stairs.add_argument("--steps", type=int, default=5)
    stairs.add_argument("--step-width", type=float, default=0.30)
    stairs.add_argument("--step-height", type=float, default=0.07)

    slopes = parser.add_argument_group("mjcf slope")
    slopes.add_argument("--slope", choices=("up", "down", "both"), default="up")
    slopes.add_argument("--slope-angle", type=float, default=8.0)
    slopes.add_argument("--slope-length", type=float, default=3.0)

    boxes = parser.add_argument_group("mjcf boxes")
    boxes.add_argument("--grid-width", type=float, default=0.45)
    boxes.add_argument("--box-height", type=float, default=0.10)

    rough = parser.add_argument_group("mjcf rough")
    rough.add_argument("--cell", type=float, default=0.30)
    rough.add_argument("--noise-range", type=float, nargs=2, default=(-0.02, 0.04))

    hfield = parser.add_argument_group("hfield")
    hfield.add_argument("--num-rows", type=int, default=10)
    hfield.add_argument("--num-cols", type=int, default=4)
    hfield.add_argument("--subterrain-size", type=float, nargs=2, default=(8.0, 8.0), metavar=("SX", "SY"))
    hfield.add_argument("--border-width", type=float, default=1.0)
    hfield.add_argument("--resolution", type=float, default=0.1)
    hfield.add_argument("--overwrite", action="store_true")

    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def _default_mjcf_out(preset: str) -> Path:
    return DEFAULT_OUT_ROOT / preset / f"{preset}.xml"


def _default_hfield_out() -> Path:
    return DEFAULT_OUT_ROOT / "mjlab_gravel"


def _run_mjcf(args: argparse.Namespace, preset: str, out_path: Path) -> int:
    worldbody = build_worldbody(
        preset,
        dict(
            preset=preset,
            tx=float(args.extent[0]),
            ty=float(args.extent[1]),
            home_clear=float(args.home_clear),
            friction=tuple(args.friction),
            seed=int(args.seed),
            steps=int(args.steps),
            step_width=float(args.step_width),
            step_height=float(args.step_height),
            slope=args.slope,
            slope_angle=float(args.slope_angle),
            slope_length=float(args.slope_length),
            grid_width=float(args.grid_width),
            box_height=float(args.box_height),
            cell=float(args.cell),
            noise_range=tuple(args.noise_range),
        ),
    )
    write_xml(worldbody, out_path, preset)
    print(f"[terrain-gen:mjcf] preset={preset} -> {out_path}")
    print(
        f"  base plane at z=0 over origin, {len(worldbody.findall('geom'))} geom(s), "
        f"extent=({args.extent[0]},{args.extent[1]}) home_clear={args.home_clear}"
    )
    if args.validate:
        try:
            validate_mjcf(out_path)
            print("  validate: OK (mujoco compiled)")
        except Exception as exc:  # noqa: BLE001
            print(f"  validate: FAILED -> {exc}", file=sys.stderr)
            return 1
    return 0


def _run_hfield(args: argparse.Namespace, out_dir: Path) -> int:
    try:
        generate_mjlab_terrain_assets(
            out_dir,
            preset="mjlab_gravel",
            num_rows=int(args.num_rows),
            num_cols=int(args.num_cols),
            subterrain_size=tuple(args.subterrain_size),
            border_width=float(args.border_width),
            resolution=float(args.resolution),
            seed=int(args.seed),
            overwrite=bool(args.overwrite),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[terrain-gen:hfield] FAILED -> {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list:
        print("MJCF presets: " + ", ".join(MJCF_PRESETS))
        print("Hfield presets: " + ", ".join(HFIELD_PRESETS))
        return 0

    if args.format == "mjcf":
        if args.preset not in MJCF_PRESETS:
            raise ValueError(f"--format mjcf requires one of: {', '.join(MJCF_PRESETS)}")
        return _run_mjcf(args, args.preset, args.out or _default_mjcf_out(args.preset))

    if args.format == "hfield":
        if args.preset not in HFIELD_PRESETS:
            args.preset = "mjlab_gravel"
        return _run_hfield(args, args.out or _default_hfield_out())

    # both: write the requested MJCF preset plus the faithful gravel hfield.
    mjcf_preset = args.preset if args.preset in MJCF_PRESETS else "rough"
    out_root = args.out or DEFAULT_OUT_ROOT
    rc = _run_mjcf(args, mjcf_preset, out_root / mjcf_preset / f"{mjcf_preset}.xml")
    if rc != 0:
        return rc
    return _run_hfield(args, out_root / "mjlab_gravel")


if __name__ == "__main__":
    raise SystemExit(main())
