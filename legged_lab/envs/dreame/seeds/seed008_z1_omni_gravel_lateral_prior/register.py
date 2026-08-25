# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for seed008 Z1 omni gravel lateral-prior experiments."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed008_z1_omni_gravel_lateral_prior.z1_omni_gravel_lateral_prior_cfg import (
    Seed008Z1OmniGravelLateralPriorAgentCfg,
    Seed008Z1OmniGravelLateralPriorEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed008_z1_omni_gravel_lateral_prior"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed008Z1OmniGravelLateralPriorEnvCfg(),
    Seed008Z1OmniGravelLateralPriorAgentCfg(),
)
