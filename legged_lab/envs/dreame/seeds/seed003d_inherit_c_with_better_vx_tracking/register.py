# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for the seed003d Z1 omni-run better-vx tracking experiment."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed003d_inherit_c_with_better_vx_tracking.z1_omni_inherit_c_better_vx_tracking_cfg import (
    Seed003dZ1OmniInheritCBetterVxTrackingAgentCfg,
    Seed003dZ1OmniInheritCBetterVxTrackingEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed003d_inherit_c_with_better_vx_tracking"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed003dZ1OmniInheritCBetterVxTrackingEnvCfg(),
    Seed003dZ1OmniInheritCBetterVxTrackingAgentCfg(),
)
