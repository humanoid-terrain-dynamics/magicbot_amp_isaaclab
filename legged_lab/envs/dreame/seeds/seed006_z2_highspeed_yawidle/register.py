# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Registration for seed006 Z2 high-speed + yaw/lateral-constraint variant."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed006_z2_highspeed_yawidle.z2_highspeed_yawidle_cfg import (
    Seed006Z2HighspeedYawidleAgentCfg,
    Seed006Z2HighspeedYawidleEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "z2_walk_seed006_highspeed_yawidle"
task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed006Z2HighspeedYawidleEnvCfg(),
    Seed006Z2HighspeedYawidleAgentCfg(),
)
