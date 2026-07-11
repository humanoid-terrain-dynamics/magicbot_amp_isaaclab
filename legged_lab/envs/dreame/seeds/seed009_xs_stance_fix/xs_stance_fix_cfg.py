# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved. SPDX-License-Identifier: BSD-3-Clause

"""Seed009 XS stance-fix variant: positive stand/balance reward.

Inherits the base XS run config (``xs_run_cfg``). The base already carries the init-pose
bug fix in the asset (``legged_lab/assets/dreame_lite/xs.py``: z 1.0->1.08 so the knee no
longer penetrates the floor at reset, plus a re-posed flat-foot stance with the CoM over
the sole). That alone stops the ep_len~1.6 instant-termination flatline but still leaves no
positive reward for a standing/recovering policy, because every positive term in the base
``XSRewardCfg`` is velocity-tracking and gives ~0 at zero command.

This seed adds ONE term on top of the base reward:

  * ``stand_upright = +1.0`` (``mdp.upright_exp``, std 0.3) -- a positive, *ungated* reward
    for keeping the base upright (counterpart to ``flat_orientation_l2``). It gives a
    standing/falling policy a gradient toward staying upright at any command, letting the
    policy bootstrap the active balance that passive PD cannot provide (a 60 kg humanoid on
    an ~8.5 cm foot is an inverted pendulum; zero-action PD holds the fixed pose only ~1.3 s).

Ablation vs base ``xs_run`` (pose-fixed, no stand reward) isolates the contribution of the
stand reward to escaping the flatline. See memory ``xs-run-convergence-failure`` and
``magicbot-XS/sanity_stance.py`` for the physics diagnosis.
"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

import legged_lab.mdp as mdp
from legged_lab.envs.dreame.xs_run_cfg import (
    DreameXSOmniRunAgentCfg,
    DreameXSOmniRunFlatEnvCfg,
    XSRewardCfg,
)


@configclass
class Seed009XSStanceFixRewardCfg(XSRewardCfg):
    # --------------------- stand / balance (positive, ungated) -------------
    # See module docstring. Counterpart to flat_orientation_l2; gives a standing/recovering
    # policy a positive gradient toward staying upright at any command (base reward gives ~0
    # at zero command). The policy must learn the active balance PD cannot provide.
    stand_upright = RewTerm(func=mdp.upright_exp, weight=1.0, params={"std": 0.3})


@configclass
class Seed009XSStanceFixEnvCfg(DreameXSOmniRunFlatEnvCfg):
    reward = Seed009XSStanceFixRewardCfg()


@configclass
class Seed009XSStanceFixAgentCfg(DreameXSOmniRunAgentCfg):
    seed = 9
    experiment_name = "xs_run_seed009_stance_fix"
    neptune_project = "xs_run_seed009_stance_fix"
    wandb_project = "xs_run_seed009_stance_fix"
