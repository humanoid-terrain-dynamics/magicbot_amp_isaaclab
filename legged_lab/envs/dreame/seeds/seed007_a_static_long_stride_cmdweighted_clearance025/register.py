"""Optional registration for the seed007_a foot-clearance target-height ablation."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from .z1_omni_static_long_stride_cmdweighted_clearance025_cfg import (
    Seed007AStaticLongStrideCmdweightedClearance025AgentCfg,
    Seed007AStaticLongStrideCmdweightedClearance025EnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed007_a_cmdweighted_clearance025"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed007AStaticLongStrideCmdweightedClearance025EnvCfg(),
    Seed007AStaticLongStrideCmdweightedClearance025AgentCfg(),
)
