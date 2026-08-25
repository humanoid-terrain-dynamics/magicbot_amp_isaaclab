# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for seed003 Z1 omni-run idle-prior boost experiments."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed003_omni_idle20_prior23.z1_omni_idle20_prior23_cfg import (
    Seed003Z1OmniIdle20Prior23AgentCfg,
    Seed003Z1OmniIdle20Prior23EnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed003_idle20_prior23"

task_registry.register(TASK_NAME, DreameEnv, Seed003Z1OmniIdle20Prior23EnvCfg(), Seed003Z1OmniIdle20Prior23AgentCfg())
