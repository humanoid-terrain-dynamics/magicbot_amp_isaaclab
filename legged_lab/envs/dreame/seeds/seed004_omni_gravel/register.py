# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for seed004 Z1 omni-run gravel terrain experiments."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed004_omni_gravel.z1_omni_gravel_cfg import (
    Seed004Z1OmniGravelAgentCfg,
    Seed004Z1OmniGravelEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed004_omni_gravel"

task_registry.register(TASK_NAME, DreameEnv, Seed004Z1OmniGravelEnvCfg(), Seed004Z1OmniGravelAgentCfg())
