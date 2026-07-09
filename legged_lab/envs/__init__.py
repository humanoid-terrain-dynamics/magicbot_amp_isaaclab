# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.

"""Task registry for the clean Z1/Z2 IsaacLab AMP training package."""

from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.base.base_env_config import BaseAgentCfg, BaseEnvCfg
from legged_lab.envs.dreame.dreame_env import DreameEnv
from legged_lab.envs.dreame.walk_z1_omni_run_cfg import (
    DreameZ1OmniRunAgentCfg,
    DreameZ1OmniRunFlatEnvCfg,
)
from legged_lab.envs.dreame.walk_z1_transfer_cfg import (
    DreameZ1TransferWalkAgentCfg,
    DreameZ1TransferWalkFlatEnvCfg,
)
from legged_lab.envs.dreame.walk_z1_transfer_vx6_cfg import (
    DreameZ1TransferVx6WalkAgentCfg,
    DreameZ1TransferVx6WalkFlatEnvCfg,
)
from legged_lab.envs.dreame.xs_run_cfg import (
    DreameXSOmniRunAgentCfg,
    DreameXSOmniRunFlatEnvCfg,
)
from legged_lab.envs.dreame.z2_walk_cfg import (
    DreameZ2WalkAgentCfg,
    DreameZ2WalkFlatEnvCfg,
)
from legged_lab.utils.task_registry import task_registry

task_registry.register("walk_z1_transfer", DreameEnv, DreameZ1TransferWalkFlatEnvCfg(), DreameZ1TransferWalkAgentCfg())
task_registry.register(
    "walk_z1_transfer_vx6", DreameEnv, DreameZ1TransferVx6WalkFlatEnvCfg(), DreameZ1TransferVx6WalkAgentCfg()
)
task_registry.register("walk_z1_omni_run", DreameEnv, DreameZ1OmniRunFlatEnvCfg(), DreameZ1OmniRunAgentCfg())
task_registry.register("z2_walk", DreameEnv, DreameZ2WalkFlatEnvCfg(), DreameZ2WalkAgentCfg())
task_registry.register("xs_run", DreameEnv, DreameXSOmniRunFlatEnvCfg(), DreameXSOmniRunAgentCfg())
