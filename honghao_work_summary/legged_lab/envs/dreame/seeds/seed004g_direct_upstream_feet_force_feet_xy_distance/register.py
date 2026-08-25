# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for the seed004g direct-upstream feet-force experiment."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed004g_direct_upstream_feet_force_feet_xy_distance.z1_omni_direct_upstream_feet_force_feet_xy_distance_cfg import (
    Seed004gZ1OmniDirectUpstreamFeetForceFeetXYDistanceAgentCfg,
    Seed004gZ1OmniDirectUpstreamFeetForceFeetXYDistanceEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed004g_direct_upstream_feet_force_feet_xy_distance"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed004gZ1OmniDirectUpstreamFeetForceFeetXYDistanceEnvCfg(),
    Seed004gZ1OmniDirectUpstreamFeetForceFeetXYDistanceAgentCfg(),
)
