from __future__ import annotations

from typing import Optional, Tuple

import torch


def _build_joint_mirror(env) -> Tuple[torch.Tensor, torch.Tensor]:
    # Prefer per-task policy joint order (e.g. Z2 has 31 DoF); fallback to legacy Z1 list.
    names = env.cfg.robot.urdf_joint_names if env.cfg.robot.urdf_joint_names else env.URDF_JOINT_NAMES
    name_to_idx = {name: i for i, name in enumerate(names)}
    mirror_indices = []
    mirror_signs = []
    for name in names:
        if name.startswith("left_"):
            mirror_name = "right_" + name[len("left_") :]
        elif name.startswith("right_"):
            mirror_name = "left_" + name[len("right_") :]
        else:
            mirror_name = name
        mirror_indices.append(name_to_idx[mirror_name])
        sign = -1.0 if ("_roll_" in name or "_yaw_" in name) else 1.0
        mirror_signs.append(sign)
    return (
        torch.tensor(mirror_indices, device=env.device, dtype=torch.long),
        torch.tensor(mirror_signs, device=env.device, dtype=torch.float),
    )


def _mirror_actor_frame(frame_obs: torch.Tensor, env) -> torch.Tensor:
    num_actions = env.num_actions
    mirrored = frame_obs.clone()

    # [ang_vel(3), gravity(3), command(3), joint_pos(A), joint_vel(A), action(A), sin(2), cos(2), phase_ratio(2)]
    mirrored[:, 0] = -frame_obs[:, 0]
    mirrored[:, 1] = frame_obs[:, 1]
    mirrored[:, 2] = -frame_obs[:, 2]

    mirrored[:, 3] = frame_obs[:, 3]
    mirrored[:, 4] = -frame_obs[:, 4]
    mirrored[:, 5] = frame_obs[:, 5]

    mirrored[:, 6] = frame_obs[:, 6]
    mirrored[:, 7] = -frame_obs[:, 7]
    mirrored[:, 8] = -frame_obs[:, 8]

    joint_mirror_idx, joint_signs = _build_joint_mirror(env)
    jp_s = 9
    jv_s = jp_s + num_actions
    ac_s = jv_s + num_actions
    sin_s = ac_s + num_actions
    cos_s = sin_s + 2
    ratio_s = cos_s + 2

    mirrored[:, jp_s : jp_s + num_actions] = frame_obs[:, jp_s : jp_s + num_actions][:, joint_mirror_idx] * joint_signs
    mirrored[:, jv_s : jv_s + num_actions] = frame_obs[:, jv_s : jv_s + num_actions][:, joint_mirror_idx] * joint_signs
    mirrored[:, ac_s : ac_s + num_actions] = frame_obs[:, ac_s : ac_s + num_actions][:, joint_mirror_idx] * joint_signs

    mirrored[:, sin_s : sin_s + 2] = frame_obs[:, sin_s : sin_s + 2][:, [1, 0]]
    mirrored[:, cos_s : cos_s + 2] = frame_obs[:, cos_s : cos_s + 2][:, [1, 0]]
    mirrored[:, ratio_s : ratio_s + 2] = frame_obs[:, ratio_s : ratio_s + 2][:, [1, 0]]
    return mirrored


def _mirror_height_scan(height_scan: torch.Tensor, env) -> torch.Tensor:
    grid_shape = getattr(env, "_height_scan_grid_shape", None)
    if grid_shape is None:
        return height_scan
    nx, ny = grid_shape
    grid = height_scan.view(height_scan.shape[0], nx, ny)
    grid = torch.flip(grid, dims=[1])
    return grid.reshape(height_scan.shape[0], -1)


def _mirror_obs(obs: torch.Tensor, env, obs_type: str) -> torch.Tensor:
    if obs_type == "policy":
        frame_dim = 9 + 3 * env.num_actions + 6
        history_len = env.cfg.robot.actor_obs_history_length
    elif obs_type == "critic":
        frame_dim = 9 + 3 * env.num_actions + 6 + 3 + 2
        history_len = env.cfg.robot.critic_obs_history_length
    else:
        raise ValueError(f"Unsupported obs_type: {obs_type}")

    base_dim = frame_dim * history_len
    obs_hist = obs[:, :base_dim].view(obs.shape[0], history_len, frame_dim)
    obs_extra = obs[:, base_dim:] if obs.shape[1] > base_dim else None

    mirrored_hist = obs_hist.clone()
    for i in range(history_len):
        mirrored_hist[:, i, : 9 + 3 * env.num_actions + 6] = _mirror_actor_frame(
            obs_hist[:, i, : 9 + 3 * env.num_actions + 6], env
        )
        if obs_type == "critic":
            root_lin_vel_start = 9 + 3 * env.num_actions + 6
            feet_contact_start = root_lin_vel_start + 3
            mirrored_hist[:, i, root_lin_vel_start + 0] = obs_hist[:, i, root_lin_vel_start + 0]
            mirrored_hist[:, i, root_lin_vel_start + 1] = -obs_hist[:, i, root_lin_vel_start + 1]
            mirrored_hist[:, i, root_lin_vel_start + 2] = obs_hist[:, i, root_lin_vel_start + 2]
            mirrored_hist[:, i, feet_contact_start : feet_contact_start + 2] = obs_hist[
                :, i, feet_contact_start : feet_contact_start + 2
            ][:, [1, 0]].float()

    mirrored = mirrored_hist.reshape(obs.shape[0], base_dim)
    if obs_extra is not None:
        extra_mirrored = obs_extra
        if obs_type == "critic" and getattr(env, "_num_height_scan_rays", 0) > 0:
            n_hs = int(env._num_height_scan_rays)
            extra_mirrored = obs_extra.clone()
            extra_mirrored[:, :n_hs] = _mirror_height_scan(obs_extra[:, :n_hs], env)
        mirrored = torch.cat([mirrored, extra_mirrored], dim=-1)
    return torch.nan_to_num(mirrored, nan=0.0, posinf=1e6, neginf=-1e6)


@torch.no_grad()
def get_symmetric_states(
    obs: Optional[torch.Tensor] = None,
    actions: Optional[torch.Tensor] = None,
    env=None,
    obs_type: str = "policy",
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    mirrored_obs = _mirror_obs(obs, env, obs_type) if obs is not None else None
    mirrored_actions = None
    if actions is not None:
        joint_mirror_idx, joint_signs = _build_joint_mirror(env)
        mirrored_actions = actions[:, joint_mirror_idx] * joint_signs
        mirrored_actions = torch.nan_to_num(mirrored_actions, nan=0.0, posinf=1e6, neginf=-1e6)
    out_obs = None
    out_actions = None
    if obs is not None:
        out_obs = torch.cat([obs, mirrored_obs], dim=0)
    if actions is not None:
        out_actions = torch.cat([actions, mirrored_actions], dim=0)
    return out_obs, out_actions
