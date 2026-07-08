# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.

from isaaclab.terrains.height_field.hf_terrains_cfg import HfRandomUniformTerrainCfg
from isaaclab.utils import configclass

from legged_lab.terrains.hf_terrains import random_uniform_terrain_curriculum


@configclass
class HfRandomUniformTerrainCurriculumCfg(HfRandomUniformTerrainCfg):
    """Random uniform height noise with amplitude scaled by terrain curriculum difficulty."""

    function = random_uniform_terrain_curriculum
