# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved. SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for seed012 XS stand-ratio 0.2 ablation."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed012_xs_stand20.xs_stand20_cfg import (
    Seed012Stand20AgentCfg,
    Seed012Stand20EnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "xs_run_seed012_stand20"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed012Stand20EnvCfg(),
    Seed012Stand20AgentCfg(),
)
