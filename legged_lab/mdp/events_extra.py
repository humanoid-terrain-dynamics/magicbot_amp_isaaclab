# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Extra domain-randomization event funcs not guaranteed to exist in the user's Isaac Lab version."""

from __future__ import annotations

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils


def randomize_rigid_body_inertia(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    inertias_range: tuple[float, float],
) -> None:
    """Scale each body's inertia tensor by a uniform factor in ``inertias_range`` (per env, per body).

    Mirrors Isaac Lab style used inside mass randomization with inertia scaling.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    lo, hi = float(inertias_range[0]), float(inertias_range[1])

    inertias = asset.root_physx_view.get_inertias()
    device = inertias.device
    dtype = inertias.dtype

    env_e = env_ids.to(device=device, dtype=torch.long)
    body_e = body_ids.to(device=device, dtype=torch.long)

    ratios = math_utils.sample_uniform(lo, hi, (len(env_ids), len(body_ids)), device=device).to(dtype=dtype)

    inertias[env_e[:, None], body_e] = asset.data.default_inertia[env_e[:, None], body_e] * ratios[..., None]
    asset.root_physx_view.set_inertias(inertias, env_ids)


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    position_offset_range: tuple[float, float],
) -> None:
    """Randomize default joint targets with additive offsets around nominal defaults."""
    asset: Articulation = env.scene[asset_cfg.name]
    device = asset.data.default_joint_pos.device

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=device, dtype=torch.long)

    if asset_cfg.joint_ids == slice(None):
        joint_ids = torch.arange(asset.num_joints, device=device, dtype=torch.long)
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, device=device, dtype=torch.long)

    # Cache the nominal defaults once to prevent randomization drift across resets.
    if not hasattr(env, "_joint_default_pos_nominal"):
        env._joint_default_pos_nominal = asset.data.default_joint_pos.clone()

    lo, hi = float(position_offset_range[0]), float(position_offset_range[1])
    offsets = math_utils.sample_uniform(lo, hi, (len(env_ids), len(joint_ids)), device=device).to(
        dtype=asset.data.default_joint_pos.dtype
    )

    new_default = asset.data.default_joint_pos.clone()
    nominal_default = env._joint_default_pos_nominal
    new_default[env_ids[:, None], joint_ids] = nominal_default[env_ids[:, None], joint_ids] + offsets
    asset.data.default_joint_pos = new_default
