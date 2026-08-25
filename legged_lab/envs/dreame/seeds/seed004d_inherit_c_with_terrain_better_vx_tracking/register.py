# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for the seed004d Z1 omni-run terrain better-vx tracking experiment."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed004d_inherit_c_with_terrain_better_vx_tracking.z1_omni_terrain_inherit_c_better_vx_tracking_cfg import (
    Seed004dZ1OmniTerrainInheritCBetterVxTrackingAgentCfg,
    Seed004dZ1OmniTerrainInheritCBetterVxTrackingEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed004d_inherit_c_with_terrain_better_vx_tracking"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed004dZ1OmniTerrainInheritCBetterVxTrackingEnvCfg(),
    Seed004dZ1OmniTerrainInheritCBetterVxTrackingAgentCfg(),
)
