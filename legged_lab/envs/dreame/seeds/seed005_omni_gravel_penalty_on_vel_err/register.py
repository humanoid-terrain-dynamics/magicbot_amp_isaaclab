# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for seed005 Z1 omni gravel velocity-error penalty experiments."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed005_omni_gravel_penalty_on_vel_err.z1_omni_gravel_penalty_on_vel_err_cfg import (
    Seed005Z1OmniGravelPenaltyOnVelErrAgentCfg,
    Seed005Z1OmniGravelPenaltyOnVelErrEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed005_omni_gravel_penalty_on_vel_err"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed005Z1OmniGravelPenaltyOnVelErrEnvCfg(),
    Seed005Z1OmniGravelPenaltyOnVelErrAgentCfg(),
)
