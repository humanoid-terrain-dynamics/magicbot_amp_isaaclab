# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved. SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for seed013 XS stand-ratio 0.1 ablation."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed013_xs_stand10.xs_stand10_cfg import (
    Seed013Stand10AgentCfg,
    Seed013Stand10EnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "xs_run_seed013_stand10"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed013Stand10EnvCfg(),
    Seed013Stand10AgentCfg(),
)
