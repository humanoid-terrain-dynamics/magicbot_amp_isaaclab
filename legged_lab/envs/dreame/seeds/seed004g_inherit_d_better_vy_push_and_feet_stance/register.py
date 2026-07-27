# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for the seed004g Z1 omni-run terrain better-vy + push + feet stance experiment."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from .z1_omni_terrain_inherit_d_better_vy_push_feet_stance_cfg import (
    Seed004gZ1OmniTerrainInheritDBetterVyPushFeetStanceAgentCfg,
    Seed004gZ1OmniTerrainInheritDBetterVyPushFeetStanceEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed004g_inherit_d_better_vy_push_and_feet_stance"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed004gZ1OmniTerrainInheritDBetterVyPushFeetStanceEnvCfg(),
    Seed004gZ1OmniTerrainInheritDBetterVyPushFeetStanceAgentCfg(),
)
