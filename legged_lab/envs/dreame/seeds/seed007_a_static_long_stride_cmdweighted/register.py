"""Optional registration for the seed007_a Z1 omni-run fixed-long-stride + cmdweighted ablation."""

from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.seeds.seed007_static_long_stride_cmdweighted.z1_omni_static_long_stride_cmdweighted_cfg import (
    Seed007AZ1OmniStaticLongStrideCmdweightedAgentCfg,
    Seed007AZ1OmniStaticLongStrideCmdweightedEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

TASK_NAME = "walk_z1_omni_run_seed007_a_cmdweighted"

task_registry.register(
    TASK_NAME,
    DreameEnv,
    Seed007AZ1OmniStaticLongStrideCmdweightedEnvCfg(),
    Seed007AZ1OmniStaticLongStrideCmdweightedAgentCfg(),
)
