# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for the seed004f Z1 omni-run terrain better-vy + feet stance experiment."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from .z1_omni_terrain_inherit_d_better_vy_feet_stance_cfg import (
    Seed004fZ1OmniTerrainInheritDBetterVyFeetStanceAgentCfg,
    Seed004fZ1OmniTerrainInheritDBetterVyFeetStanceEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed004f_inherit_d_better_vy_feet_stance_constraint"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed004fZ1OmniTerrainInheritDBetterVyFeetStanceEnvCfg(),
    Seed004fZ1OmniTerrainInheritDBetterVyFeetStanceAgentCfg(),
)
