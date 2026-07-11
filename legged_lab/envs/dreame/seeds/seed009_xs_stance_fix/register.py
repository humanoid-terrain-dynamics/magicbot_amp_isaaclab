# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved. SPDX-License-Identifier: BSD-3-Clause

"""Optional registration for seed009 XS stance-fix experiment.

Register on the A100 (or locally) via ``--extra_task_register``::

    python legged_lab/scripts/train.py \
        --task=xs_run_seed009_stance_fix \
        --extra_task_register=legged_lab.envs.dreame.seeds.seed009_xs_stance_fix.register \
        --headless --num_envs=4096 --device cuda:0
"""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed009_xs_stance_fix.xs_stance_fix_cfg import (
    Seed009XSStanceFixAgentCfg,
    Seed009XSStanceFixEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "xs_run_seed009_stance_fix"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed009XSStanceFixEnvCfg(),
    Seed009XSStanceFixAgentCfg(),
)
