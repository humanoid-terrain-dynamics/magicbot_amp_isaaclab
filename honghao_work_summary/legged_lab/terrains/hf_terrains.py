# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.

"""Height-field terrains with curriculum-aware parameters."""

from __future__ import annotations

import dataclasses

import numpy as np
from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain
from isaaclab.terrains.height_field.hf_terrains_cfg import HfRandomUniformTerrainCfg


def random_uniform_terrain_curriculum(difficulty: float, cfg: HfRandomUniformTerrainCfg) -> np.ndarray:
    """Random uniform rough terrain whose noise amplitude scales with ``difficulty``.

    At ``difficulty=0`` the tile is flat; at ``difficulty=1`` the full ``noise_range`` is used.
    Isaac Lab's built-in ``random_uniform_terrain`` ignores ``difficulty``.
    """
    d = float(np.clip(difficulty, 0.0, 1.0))
    lo, hi = cfg.noise_range
    scaled_cfg = dataclasses.replace(cfg, noise_range=(lo * d, hi * d))
    return random_uniform_terrain(difficulty, scaled_cfg)
