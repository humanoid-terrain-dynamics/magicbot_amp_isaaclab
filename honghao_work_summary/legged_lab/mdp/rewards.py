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
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from legged_lab.envs.base.base_env import BaseEnv
    from legged_lab.envs.dreame.dreame_env import DreameEnv

##  把世界坐标速度转到机器人朝向坐标系
def track_lin_vel_xy_yaw_frame_exp(
    env: BaseEnv | DreameEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.sum(torch.square(env.command_generator.command[:, :2] - vel_yaw[:, :2]), dim=1)
    return torch.exp(-lin_vel_error / std**2)


def track_lin_vel_xy_yaw_frame_exp_cmd_weighted(
    env: BaseEnv | DreameEnv,
    std: float,
    ref_cmd_norm: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """与 ``track_lin_vel_xy_yaw_frame_exp`` 相同误差核，再乘以 ``min(||cmd_xy||/ref_cmd_norm, 1)``。

    命令接近 0,站立采样,时该项接近 0,避免「不动却拿满线速度跟踪分」,命令越大,跟踪好的回报越高。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_xy = env.command_generator.command[:, :2]
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    lin_vel_error = torch.sum(torch.square(cmd_xy - vel_yaw[:, :2]), dim=1)
    exp_r = torch.exp(-lin_vel_error / std**2)
    cmd_norm = torch.norm(cmd_xy, dim=1)
    w = torch.clamp(cmd_norm / ref_cmd_norm, max=1.0)
    return exp_r * w

def track_lin_vel_xy_yaw_frame_exp_cmd_weighted_rel_err_gated(
    env: BaseEnv | DreameEnv,
    std: float,
    ref_cmd_norm: float,
    gate: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """cmd-weighted + Method C composite xy-velocity tracking (``_a`` seeds only).

    Method C (see ``AAAtmp/confict_gait_cyle/Method_C_err_n_clamp.md``) replaces the
    absolute-error kernel with a *relative* error so the reward is dimensionless in speed:
    ``rel_err = ||cmd_xy - vel_xy|| / max(||cmd_xy||, eps)``, plus a hard command gate
    ``1[||cmd_xy|| > gate]`` that zeroes the whole term while standing (no more
    "stand-still still earns track reward" free-rider). On top of that, the cmd-weighted
    soft scale ``min(||cmd_xy||/ref_cmd_norm, 1)`` keeps the reward growing with command
    magnitude:

        r = exp(-rel_err^2 / std^2) * 1[||cmd_xy|| > gate] * min(||cmd_xy||/ref_cmd_norm, 1)

    Only the ``_a`` tracking row uses this; the upstream ``track_lin_vel_xy_yaw_frame_exp``
    is left untouched as the control.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_xy = env.command_generator.command[:, :2]
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    vel_xy = vel_yaw[:, :2]
    rel_err = torch.norm(cmd_xy - vel_xy, dim=1) / torch.clamp(torch.norm(cmd_xy, dim=1), min=1e-6)
    exp_r = torch.exp(-rel_err**2 / std**2)
    cmd_norm = torch.norm(cmd_xy, dim=1)
    active = (cmd_norm > gate).float()
    w = torch.clamp(cmd_norm / ref_cmd_norm, max=1.0)
    return exp_r * active * w


def track_lin_vel_x_yaw_frame_exp_rel_err_gated(
    env: BaseEnv | DreameEnv,
    std: float,
    ref_cmd_norm: float,
    gate: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Method C forward (x) velocity tracking, independent from lateral (``_b`` seeds only).

    Split of ``track_lin_vel_xy_yaw_frame_exp_rel_err_gated``: per-axis relative error
    ``|cmd_x - vel_x| / max(|cmd_x|, eps)`` (so each axis's kernel is dimensionless in
    that axis's speed), a per-axis hard gate ``1[|cmd_x| > gate]``, and the cmd-weighted
    soft scale ``min(|cmd_x|/ref_cmd_norm, 1)``. Used by the ``_b`` split x/y row.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_x = env.command_generator.command[:, 0]
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    vel_x = vel_yaw[:, 0]
    rel_err = torch.abs(cmd_x - vel_x) / torch.clamp(torch.abs(cmd_x), min=1e-6)
    exp_r = torch.exp(-rel_err**2 / std**2)
    active = (torch.abs(cmd_x) > gate).float()
    w = torch.clamp(torch.abs(cmd_x) / ref_cmd_norm, max=1.0)
    return exp_r * active * w


def track_lin_vel_y_yaw_frame_exp_rel_err_gated(
    env: BaseEnv | DreameEnv,
    std: float,
    ref_cmd_norm: float,
    gate: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Method C lateral (y) velocity tracking, independent from forward (``_b`` seeds only).

    Mirror of ``track_lin_vel_x_yaw_frame_exp_rel_err_gated`` on the y axis.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_y = env.command_generator.command[:, 1]
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    vel_y = vel_yaw[:, 1]
    rel_err = torch.abs(cmd_y - vel_y) / torch.clamp(torch.abs(cmd_y), min=1e-6)
    exp_r = torch.exp(-rel_err**2 / std**2)
    active = (torch.abs(cmd_y) > gate).float()
    w = torch.clamp(torch.abs(cmd_y) / ref_cmd_norm, max=1.0)
    return exp_r * active * w


##  跟踪绕z轴的角速度（转向）
def track_ang_vel_z_world_exp(
    env: BaseEnv | DreameEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_generator.command[:, 2] - asset.data.root_ang_vel_w[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def track_lin_vel_x_yaw_frame_exp(
    env: BaseEnv | DreameEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Track commanded body-frame forward velocity independently from lateral velocity."""
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    error = torch.square(env.command_generator.command[:, 0] - vel_yaw[:, 0])
    return torch.exp(-error / std**2)


def track_lin_vel_y_yaw_frame_exp(
    env: BaseEnv | DreameEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Track commanded body-frame lateral velocity independently from forward velocity."""
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    error = torch.square(env.command_generator.command[:, 1] - vel_yaw[:, 1])
    return torch.exp(-error / std**2)


def heading_alignment_exp(
    env: BaseEnv | DreameEnv,
    std: float = 0.35,
    cmd_threshold: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward heading-target alignment for non-trivial translational commands."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd_xy = env.command_generator.command[:, :2]
    cmd_norm = torch.norm(cmd_xy, dim=1)
    if hasattr(env.command_generator, "heading_target") and hasattr(asset.data, "heading_w"):
        heading_error = math_utils.wrap_to_pi(env.command_generator.heading_target - asset.data.heading_w)
        if hasattr(env.command_generator, "is_heading_env"):
            active_heading = env.command_generator.is_heading_env.float()
        else:
            active_heading = torch.ones_like(cmd_norm)
        return torch.exp(-torch.square(heading_error) / std**2) * (cmd_norm > cmd_threshold).float() * active_heading

    yaw_rate = asset.data.root_ang_vel_w[:, 2]
    return torch.exp(-torch.square(yaw_rate) / std**2) * (cmd_norm > cmd_threshold).float()


def lin_vel_x_command_error_l2(
    env: BaseEnv | DreameEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_abs_error: float | None = None,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    err = env.command_generator.command[:, 0] - vel_yaw[:, 0]
    if max_abs_error is not None:
        err = torch.clamp(err, min=-float(max_abs_error), max=float(max_abs_error))
    return torch.square(err)


def lin_vel_y_command_error_l2(
    env: BaseEnv | DreameEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_abs_error: float | None = None,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = math_utils.quat_rotate_inverse(
        math_utils.yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3]
    )
    err = env.command_generator.command[:, 1] - vel_yaw[:, 1]
    if max_abs_error is not None:
        err = torch.clamp(err, min=-float(max_abs_error), max=float(max_abs_error))
    return torch.square(err)


def ang_vel_z_command_error_l2(
    env: BaseEnv | DreameEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_abs_error: float | None = None,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    err = env.command_generator.command[:, 2] - asset.data.root_ang_vel_w[:, 2]
    if max_abs_error is not None:
        err = torch.clamp(err, min=-float(max_abs_error), max=float(max_abs_error))
    return torch.square(err)

##  惩罚 竖直方向速度
def lin_vel_z_l2(
    env: BaseEnv | DreameEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_abs_vel: float | None = None,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    vz = asset.data.root_lin_vel_b[:, 2]
    if max_abs_vel is not None:
        vmax = float(max_abs_vel)
        vz = torch.clamp(vz, min=-vmax, max=vmax)
    return torch.square(vz)

##  惩罚 roll / pitch 角速度,防止身体晃动（左右/前后翻）
def ang_vel_xy_l2(env: BaseEnv | DreameEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]) / 0.25, dim=1)

##  惩罚能量消耗,所有关节
def energy(env: BaseEnv | DreameEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    reward = torch.norm(torch.abs(asset.data.applied_torque * asset.data.joint_vel), dim=-1)
    return reward


def joint_torque_limit_excess_l2(
    env: BaseEnv | DreameEnv,
    torque_limit: float,
    torque_limits: dict[str, float] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize torque magnitude only when it exceeds ``torque_limit``.

    The penalty is a squared hinge on normalized excess:
    ``sum((max(|tau|-limit, 0) / limit)^2)``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # Prefer controller-side torque command if available.
    torque_src = asset.data.computed_torque
    tau = torch.abs(torque_src[:, asset_cfg.joint_ids])

    # Build per-joint limits from URDF-like groups if provided.
    if torque_limits:
        limit_per_joint = torch.full(
            (len(asset_cfg.joint_ids),),
            max(float(torque_limit), 1e-6),
            device=tau.device,
            dtype=tau.dtype,
        )
        for joint_expr, lim in torque_limits.items():
            joint_ids, _ = asset.find_joints(name_keys=[joint_expr], preserve_order=False)
            if len(joint_ids) == 0:
                continue
            joint_ids_t = torch.tensor(joint_ids, device=tau.device, dtype=torch.long)
            target_ids_t = torch.tensor(asset_cfg.joint_ids, device=tau.device, dtype=torch.long)
            match = target_ids_t[:, None] == joint_ids_t[None, :]
            limit_per_joint = torch.where(match.any(dim=1), torch.full_like(limit_per_joint, max(float(lim), 1e-6)), limit_per_joint)
        limit = limit_per_joint.unsqueeze(0)
    else:
        limit = max(float(torque_limit), 1e-6)

    excess = torch.clamp(tau - limit, min=0.0) / limit
    return torch.sum(torch.square(excess), dim=1)

##  惩罚关节加速度
def joint_acc_l2(env: BaseEnv | DreameEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def feet_lin_acc_z_l2(
    env: BaseEnv | DreameEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cmd_threshold: float = 0.0,
) -> torch.Tensor:
    """Penalize large foot vertical linear acceleration in world frame."""
    asset: Articulation = env.scene[asset_cfg.name]
    feet_az = asset.data.body_lin_acc_w[:, asset_cfg.body_ids, 2]
    penalty = torch.sum(torch.square(feet_az), dim=1)
    if cmd_threshold > 0.0:
        cmd_mag = torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(
            env.command_generator.command[:, 2]
        )
        penalty = penalty * (cmd_mag > cmd_threshold).float()
    return penalty

##  惩罚动作变化速度
def action_rate_l2(env: BaseEnv | DreameEnv) -> torch.Tensor:
    return torch.sum(
        torch.square(
            env.action_buffer._circular_buffer.buffer[:, -1, :] - env.action_buffer._circular_buffer.buffer[:, -2, :]
        ),
        dim=1,
    )

##  不该接触的部位接触地面
def undesired_contacts(env: BaseEnv | DreameEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=1)

##  检测是否“腾空”
def fly(env: BaseEnv | DreameEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=-1) < 0.5

##  通过重力方向保持 base“竖直”
def flat_orientation_l2(
    env: BaseEnv | DreameEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(abs(asset.data.projected_gravity_b[:, :2]), dim=1)


def upright_exp(
    env: BaseEnv | DreameEnv, std: float = 0.3, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Positive reward for keeping the base upright (counterpart to ``flat_orientation_l2``).

    Returns ``exp(-|projected_gravity_xy|^2 / std^2)``: ~1 when upright, decaying toward 0
    as the base tilts. It is intentionally *not* gated on the command magnitude, so a
    standing / recovering / falling policy still earns a positive gradient toward staying
    upright — unlike the velocity-tracking terms, which give ~0 at zero command. Use this
    to let a heavy humanoid bootstrap active balance that passive PD cannot provide.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    tilt = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    return torch.exp(-tilt / std**2)


def com_over_feet_exp(
    env: BaseEnv | DreameEnv,
    std: float = 0.12,
    foot_offset_x: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["left_ankle_pitch_link", "right_ankle_pitch_link"]),
) -> torch.Tensor:
    """Positive reward for keeping the CoM (root/pelvis horizontal position) over the foot
    support center -- the horizontal-balance signal.

    The support center is the mean of the two ankle positions pushed forward by
    ``foot_offset_x`` along the base heading to approximate mid-sole: the ankle joint sits
    behind mid-foot (sole center is roughly forward of the ankle), so using the ankle point
    directly would bias the policy to lean backward. Returns
    ``exp(-||root_xy - foot_center_xy||^2 / std^2)``: ~1 when the pelvis is over the feet,
    decaying as the CoM drifts off the support polygon.

    Complements ``upright_exp`` (orientation) and ``root_height_below_threshold_l2``
    (vertical): a heavy humanoid can be upright and tall yet already tipping, because its CoM
    has moved off the support. ``std`` ~ foot half-length (0.12 m). Distances are in the world
    frame, which is yaw-invariant in magnitude (a pure horizontal distance), so no body-frame
    rotation of the error is needed -- only the heading is used to place the forward offset.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    root_xy = asset.data.root_pos_w[:, :2]
    ankle_xy = asset.data.body_pos_w[:, asset_cfg.body_ids, :2].mean(dim=1)  # (N, 2)
    # Base forward direction in world frame, from the yaw-only quaternion.
    yaw_q = math_utils.yaw_quat(asset.data.root_quat_w)
    fwd_unit = torch.tensor([1.0, 0.0, 0.0], device=yaw_q.device, dtype=yaw_q.dtype)
    fwd_unit = fwd_unit.repeat(yaw_q.shape[0], 1)
    forward_w = math_utils.quat_apply(yaw_q, fwd_unit)[:, :2]  # (N, 2)
    foot_center = ankle_xy + foot_offset_x * forward_w
    err = torch.sum(torch.square(root_xy - foot_center), dim=1)
    return torch.exp(-err / std**2)


def root_height_below_threshold_l2(
    env: BaseEnv | DreameEnv,
    min_height: float = 0.68,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize base/root height dropping below a minimum clearance above local ground.

    On uneven terrains, use ``height_scanner`` to estimate local ground height and compare
    root clearance (root_z - ground_z) with ``min_height``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    root_z = torch.nan_to_num(asset.data.root_pos_w[:, 2], nan=0.0, posinf=1e6, neginf=-1e6)
    height_scanner = env.scene.sensors.get("height_scanner", None)
    if height_scanner is not None:
        ground_heights = height_scanner.data.ray_hits_w[..., 2]
        finite_mask = torch.isfinite(ground_heights)
        # Replace invalid hits so quantile ignores them (sent to high tail).
        safe_ground_heights = torch.where(
            finite_mask, ground_heights, torch.full_like(ground_heights, float("inf"))
        )
        # Use a lower quantile to avoid over-estimating ground due to nearby obstacles.
        ground_z = torch.quantile(safe_ground_heights, 0.2, dim=1)
        # If one env has no finite ray hit at all, fall back to flat-ground z=0.
        has_any_finite = finite_mask.any(dim=1)
        ground_z = torch.where(has_any_finite, ground_z, torch.zeros_like(root_z))
    else:
        # Fallback for environments without scanner (e.g. flat world z=0).
        ground_z = torch.zeros_like(root_z)

    ground_z = torch.nan_to_num(ground_z, nan=0.0, posinf=1e6, neginf=-1e6)
    clearance = torch.nan_to_num(root_z - ground_z, nan=0.0, posinf=1e6, neginf=-1e6)
    # Cap penalty input to keep this term numerically tame even on broken states.
    height_error = torch.clamp(min_height - clearance, min=0.0, max=10.0)
    return torch.square(height_error)

##  约束某个 body link（pelvis）姿态
def body_orientation_l2(
    env: BaseEnv | DreameEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_orientation = math_utils.quat_rotate_inverse(
        asset.data.body_quat_w[:, asset_cfg.body_ids[0], :], asset.data.GRAVITY_VEC_W
    )
    return torch.sum(abs(body_orientation[:, :2]), dim=1)

##  惩罚非正常结束
def is_terminated(env: BaseEnv | DreameEnv) -> torch.Tensor:
    """Penalize terminated episodes that don't correspond to episodic timeouts."""
    return env.reset_buf * ~env.time_out_buf

##  奖励 单脚支撑 + 摆动时间
def feet_air_time_positive_biped(
    env: BaseEnv | DreameEnv, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # no reward for zero command
    reward *= (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > 0.1
    return reward

##  惩罚脚在地面滑动
def feet_slide(
    env: BaseEnv | DreameEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def feet_contact_yaw_twist_l2(
    env: BaseEnv | DreameEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_threshold: float = 5.0,
    cmd_threshold: float = 0.0,
) -> torch.Tensor:
    """Penalize foot yaw angular velocity during stance/contact (use with negative RewTerm weight).

    Reduces "twisting" on the ground by penalizing world-frame ``body_ang_vel_w[..., 2]`` per foot
    only when contact force exceeds ``contact_threshold``.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    contacts = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > contact_threshold
    foot_yaw_rate = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, 2]
    penalty = torch.sum(torch.square(foot_yaw_rate) * contacts.float(), dim=1)
    if cmd_threshold > 0.0:
        cmd_mag = torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(
            env.command_generator.command[:, 2]
        )
        penalty = penalty * (cmd_mag > cmd_threshold).float()
    return penalty

##  惩罚身体承受过大冲击力
def body_force(
    env: BaseEnv | DreameEnv, sensor_cfg: SceneEntityCfg, threshold: float = 500, max_reward: float = 400
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    reward = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].norm(dim=-1)
    reward[reward <= threshold] = 0
    reward[reward > threshold] -= threshold
    reward = reward.clamp(min=0, max=max_reward)
    return reward

##  在静止时让关节 回到默认姿态default_joint_pos
def joint_deviation_l1(env: BaseEnv | DreameEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    # print("joint_deviation_l1 default_joint_pos = ",asset.data.default_joint_pos[:, asset_cfg.joint_ids])
    # print("joint_deviation_l1 asset_cfg.joint_ids = ",asset_cfg.joint_ids)
    # print("joint_deviation_l1 asset.data.default_joint_pos = ",asset.data.default_joint_pos)
    zero_flag = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) < 0.1
    return torch.sum(torch.abs(angle), dim=1) * zero_flag

def joint_default_anytime(env: BaseEnv | DreameEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(angle), dim=1)


def head_joint_default_l2(
    env: BaseEnv | DreameEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot",
        joint_names=["head_pitch_joint", "head_yaw_joint"],
    ),
) -> torch.Tensor:
    """Penalize head joint deviation from the default pose."""
    asset: Articulation = env.scene[asset_cfg.name]
    if len(asset_cfg.joint_ids) == 0:
        return torch.zeros(env.num_envs, device=env.device)
    pos_err = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(pos_err), dim=1) + 0.05 * torch.sum(torch.square(vel), dim=1)

##  在静止时让关节 别乱动
def joint_default_when_still(env: BaseEnv | DreameEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    zero_flag = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) < 0.1
    return torch.sum(torch.square(angle) * 40.0, dim=1) * zero_flag


##  检测脚是否“撞击/绊倒”,某只脚受到的xy水平冲击力，远大于竖直支撑力z
def feet_stumble(env: BaseEnv | DreameEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return torch.any(
        torch.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
        > 5 * torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]),
        dim=1,
    )


def soft_landing_reward(
    env: BaseEnv | DreameEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma: float = 0.2,
    min_descent_speed: float = 0.02,
) -> torch.Tensor:
    """Reward lower downward foot speed during swing descent (before contact).

    Only scores feet that are airborne and actually falling (``downward_speed > min_descent_speed``).
    Ascent / apex / stance get zero so the term does not pay for lifting or standing still.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    feet_vz = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
    downward_speed = torch.clamp(-feet_vz, min=0.0)
    swing_mask = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] <= 0.0
    descending_mask = downward_speed > min_descent_speed
    active_mask = swing_mask & descending_mask
    landing_reward = torch.exp(-torch.square(downward_speed / sigma)) * active_mask.float()
    return torch.sum(landing_reward, dim=1)


def _resolve_toe_heel_body_ids(
    env: BaseEnv | DreameEnv,
    toe_asset_cfg: SceneEntityCfg | None,
    heel_asset_cfg: SceneEntityCfg | None,
) -> tuple[list[int], list[int]] | None:
    if (
        toe_asset_cfg is not None
        and heel_asset_cfg is not None
        and len(toe_asset_cfg.body_ids) > 0
        and len(heel_asset_cfg.body_ids) > 0
    ):
        return list(toe_asset_cfg.body_ids), list(heel_asset_cfg.body_ids)
    if isinstance(env, DreameEnv) and env.foot_toe_body_ids and env.foot_heel_body_ids:
        return env.foot_toe_body_ids, env.foot_heel_body_ids
    return None


def _foot_sole_downward_speed(
    asset: Articulation,
    toe_body_ids: list[int],
    heel_body_ids: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-foot toe/heel downward speed and their max (N, num_feet)."""
    toe_vz = asset.data.body_lin_vel_w[:, toe_body_ids, 2]
    heel_vz = asset.data.body_lin_vel_w[:, heel_body_ids, 2]
    toe_down = torch.clamp(-toe_vz, min=0.0)
    heel_down = torch.clamp(-heel_vz, min=0.0)
    combined_down = torch.maximum(toe_down, heel_down)
    return toe_down, heel_down, combined_down


def _downward_speed_penalty(downward_speed: torch.Tensor, sigma: float) -> torch.Tensor:
    return 1.0 - torch.exp(-torch.square(downward_speed / sigma))


def _update_sole_peak_buffers(
    env: BaseEnv | DreameEnv,
    swing_mask: torch.Tensor,
    contact_time: torch.Tensor,
    toe_down: torch.Tensor,
    heel_down: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Track per-foot peak toe/heel downward speed since contact began."""
    toe_peak_name = "_feet_peak_toe_downward_speed"
    heel_peak_name = "_feet_peak_heel_downward_speed"
    if (not hasattr(env, toe_peak_name)) or getattr(env, toe_peak_name).shape != toe_down.shape:
        setattr(env, toe_peak_name, torch.zeros_like(toe_down))
        setattr(env, heel_peak_name, torch.zeros_like(heel_down))
    toe_peak = getattr(env, toe_peak_name)
    heel_peak = getattr(env, heel_peak_name)
    in_contact = contact_time > 0.0
    toe_peak = torch.where(swing_mask, torch.zeros_like(toe_peak), toe_peak)
    heel_peak = torch.where(swing_mask, torch.zeros_like(heel_peak), heel_peak)
    toe_peak = torch.where(in_contact, torch.maximum(toe_peak, toe_down), toe_peak)
    heel_peak = torch.where(in_contact, torch.maximum(heel_peak, heel_down), heel_peak)
    setattr(env, toe_peak_name, toe_peak)
    setattr(env, heel_peak_name, heel_peak)
    return toe_peak, heel_peak


def touchdown_vertical_speed_reward(
    env: BaseEnv | DreameEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    toe_asset_cfg: SceneEntityCfg | None = None,
    heel_asset_cfg: SceneEntityCfg | None = None,
    sigma: float = 0.2,
    post_touchdown_time: float = 0.06,
    use_peak_downward_speed: bool = True,
    min_contact_force: float = 0.0,
    penalize_swing_descent: bool = True,
    swing_descent_min_speed: float = 0.015,
    swing_penalty_scale: float = 0.6,
    partial_contact_margin: float = 0.012,
    partial_contact_scale: float = 1.5,
) -> torch.Tensor:
    """Penalize sole toe/heel downward speed during swing descent and touchdown.

    Three phases:
    1) Swing descent (airborne): penalize fast toe/heel drop before contact.
    2) Touchdown window: penalize instantaneous toe/heel downward speed.
    3) Optional peak + partial-contact terms while the foot is rolling onto the ground.

    Partial contact only applies when the heel is still clearly above the toe during
    landing (toe poke while heel is in the air). It does not require the heel to stay
    higher than the toe after full-foot contact.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)[:, sensor_cfg.body_ids]
    in_landing_window = first_contact | (
        (contact_time > 0.0) & (contact_time <= post_touchdown_time)
    )
    contact_force = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1)
    if min_contact_force > 0.0:
        in_landing_window = in_landing_window & (contact_force > min_contact_force)

    sole_ids = _resolve_toe_heel_body_ids(env, toe_asset_cfg, heel_asset_cfg)
    swing_mask = contact_time <= 0.0
    if sole_ids is not None:
        toe_body_ids, heel_body_ids = sole_ids
        toe_down, heel_down, combined_down = _foot_sole_downward_speed(asset, toe_body_ids, heel_body_ids)
        toe_z = asset.data.body_pos_w[:, toe_body_ids, 2]
        heel_z = asset.data.body_pos_w[:, heel_body_ids, 2]
        heel_above_toe = (heel_z - toe_z - partial_contact_margin).clamp(min=0.0)

        toe_pen = _downward_speed_penalty(toe_down, sigma)
        heel_pen = _downward_speed_penalty(heel_down, sigma)

        descending = torch.maximum(toe_down, heel_down) > swing_descent_min_speed
        swing_penalty = (
            swing_penalty_scale * (toe_pen + heel_pen) * swing_mask.float() * descending.float()
            if penalize_swing_descent
            else torch.zeros_like(toe_pen)
        )

        landing_penalty = (toe_pen + heel_pen) * in_landing_window.float()

        if use_peak_downward_speed:
            toe_peak, heel_peak = _update_sole_peak_buffers(env, swing_mask, contact_time, toe_down, heel_down)
            peak_penalty = (
                _downward_speed_penalty(toe_peak, sigma) + _downward_speed_penalty(heel_peak, sigma)
            ) * in_landing_window.float()
        else:
            peak_penalty = torch.zeros_like(toe_pen)

        # Toe poke while heel is still up: penalize toe speed and remaining heel height gap.
        partial_mask = in_landing_window & (heel_above_toe > 0.0)
        gap_ratio = (heel_above_toe / partial_contact_margin).clamp(max=1.0)
        partial_penalty = partial_contact_scale * (toe_pen + gap_ratio) * partial_mask.float()
    else:
        feet_vz = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
        downward_speed = torch.clamp(-feet_vz, min=0.0)
        pen = _downward_speed_penalty(downward_speed, sigma)
        descending = downward_speed > swing_descent_min_speed
        swing_penalty = swing_penalty_scale * pen * swing_mask.float() * descending.float()
        landing_penalty = pen * in_landing_window.float()
        if use_peak_downward_speed:
            peak_buf_name = "_feet_touchdown_peak_downward_speed"
            if (not hasattr(env, peak_buf_name)) or getattr(env, peak_buf_name).shape != downward_speed.shape:
                setattr(env, peak_buf_name, torch.zeros_like(downward_speed))
            peak = getattr(env, peak_buf_name)
            peak = torch.where(swing_mask, torch.zeros_like(peak), peak)
            peak = torch.where(contact_time > 0.0, torch.maximum(peak, downward_speed), peak)
            setattr(env, peak_buf_name, peak)
            peak_penalty = _downward_speed_penalty(peak, sigma) * in_landing_window.float()
        else:
            peak_penalty = torch.zeros_like(pen)
        partial_penalty = torch.zeros_like(pen)

    return torch.sum(swing_penalty + landing_penalty + peak_penalty + partial_penalty, dim=1)


def touchdown_foot_flat_l2(
    env: BaseEnv | DreameEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ankle_pitch_cfg: SceneEntityCfg | None = None,
    ankle_pitch_scale: float = 0.5,
) -> torch.Tensor:
    """Penalize non-flat foot orientation at first contact (use with negative RewTerm weight).

    Toe-first landings tilt the foot relative to gravity; a flat foot has gravity mostly
    along the foot z axis (small xy components in the foot frame). Optionally adds
    ankle_pitch deviation from default on the same first-contact frames.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)[:, sensor_cfg.body_ids]
    foot_quat = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
    gravity_w = asset.data.GRAVITY_VEC_W.unsqueeze(1).expand(-1, foot_quat.shape[1], -1)
    gravity_in_foot = math_utils.quat_rotate_inverse(foot_quat, gravity_w)
    tilt_penalty = torch.sum(torch.square(gravity_in_foot[..., :2]), dim=-1)

    penalty = tilt_penalty
    if ankle_pitch_cfg is not None and len(ankle_pitch_cfg.joint_ids) > 0:
        pitch_err = asset.data.joint_pos[:, ankle_pitch_cfg.joint_ids] - asset.data.default_joint_pos[
            :, ankle_pitch_cfg.joint_ids
        ]
        penalty = penalty + ankle_pitch_scale * torch.square(pitch_err)

    return torch.sum(penalty * first_contact.float(), dim=1)

##  惩罚双脚太近
def feet_too_near_humanoid(
    env: BaseEnv | DreameEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), threshold: float = 0.2
) -> torch.Tensor:
    assert len(asset_cfg.body_ids) == 2
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)

def compute_feet_y_distance_parts(
    env: DreameEnv, target_y_sep: float = 0.12
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Body-frame foot lateral coords and |left_y - right_y - target| (per env)."""
    leftfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[0], :] - env.robot.data.root_link_pos_w[:, :]
    rightfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[1], :] - env.robot.data.root_link_pos_w[:, :]
    root_quat = env.robot.data.root_link_quat_w[:, :]
    leftfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(root_quat), leftfoot)
    rightfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(root_quat), rightfoot)
    y_sep = leftfoot_b[:, 1] - rightfoot_b[:, 1]
    y_distance_b = torch.abs(torch.clamp(y_sep - target_y_sep, max=0.0))
    return y_distance_b, leftfoot_b[:, 1], rightfoot_b[:, 1], y_sep


def compute_feet_y_distance_b(env: DreameEnv, target_y_sep: float = 0.12) -> torch.Tensor:
    """|left_y - right_y - target| in root frame (same term as ``feet_y_distance`` reward)."""
    y_distance_b, _, _, _ = compute_feet_y_distance_parts(env, target_y_sep)
    return y_distance_b


def compute_feet_downward_speed_parts(env: DreameEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """World-frame foot vz and downward speed max(-vz, 0) per foot (same as soft_landing / touchdown)."""
    feet_vz = env.robot.data.body_lin_vel_w[:, env.feet_body_ids, 2]
    downward_speed = torch.clamp(-feet_vz, min=0.0)
    return feet_vz, downward_speed


def compute_touchdown_downward_speed_parts(
    env: DreameEnv,
    post_touchdown_time: float = 0.06,
    partial_contact_margin: float = 0.012,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """landing_window, swing_mask, toe_down, heel_down, toe_peak, heel_peak, heel_above_toe(m)."""
    contact_sensor: ContactSensor = env.scene.sensors["contact_sensor"]
    contact_time = contact_sensor.data.current_contact_time[:, env.feet_cfg.body_ids]
    first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)[:, env.feet_cfg.body_ids]
    in_landing_window = first_contact | (
        (contact_time > 0.0) & (contact_time <= post_touchdown_time)
    )
    swing_mask = contact_time <= 0.0
    if env.foot_toe_body_ids and env.foot_heel_body_ids:
        toe_down, heel_down, _ = _foot_sole_downward_speed(
            env.robot, env.foot_toe_body_ids, env.foot_heel_body_ids
        )
        toe_z = env.robot.data.body_pos_w[:, env.foot_toe_body_ids, 2]
        heel_z = env.robot.data.body_pos_w[:, env.foot_heel_body_ids, 2]
        heel_above_toe = (heel_z - toe_z - partial_contact_margin).clamp(min=0.0)
        toe_peak = getattr(env, "_feet_peak_toe_downward_speed", toe_down)
        heel_peak = getattr(env, "_feet_peak_heel_downward_speed", heel_down)
    else:
        feet_vz = env.robot.data.body_lin_vel_w[:, env.feet_body_ids, 2]
        combined_down = torch.clamp(-feet_vz, min=0.0)
        toe_down = combined_down
        heel_down = combined_down
        heel_above_toe = torch.zeros_like(combined_down)
        toe_peak = getattr(env, "_feet_touchdown_peak_downward_speed", combined_down)
        heel_peak = toe_peak
    return in_landing_window, swing_mask, toe_down, heel_down, toe_peak, heel_peak, heel_above_toe


##  约束双脚横向距离
def feet_y_distance(env: DreameEnv) -> torch.Tensor:
    """Penalize foot y-distance when the commanded y-velocity is low, to maintain a reasonable spacing."""
    y_distance_b = compute_feet_y_distance_b(env, 0.2)
    y_vel_flag = torch.abs(env.command_generator.command[:, 1]) < 0.1
    return y_distance_b * y_vel_flag


def feet_y_distance_two_sided(
    env: DreameEnv,
    target_y_sep: float = 0.20,
    y_sep_min: float = 0.12,
    y_sep_max: float = 0.30,
    cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """Two-sided lateral foot-spacing penalty (seed007_b/c).

    Penalize the body-frame foot separation ``y_sep = left_y - right_y`` whenever it
    falls OUTSIDE the band [y_sep_min, y_sep_max] — too narrow (feet shuffle/cross) or
    too wide (unhealthy wide stance). The original ``feet_y_distance`` only penalizes
    the too-narrow side (``clamp(y_sep - target, max=0)``). Gated exactly like it on a
    small |cmd_vy| so it never fights an active lateral command.
    """
    _, _, _, y_sep = compute_feet_y_distance_parts(env, target_y_sep)
    y_vel_flag = torch.abs(env.command_generator.command[:, 1]) < cmd_threshold
    narrow = torch.clamp(y_sep_min - y_sep, min=0.0)  # too close
    wide = torch.clamp(y_sep - y_sep_max, min=0.0)  # too far
    return (narrow + wide) * y_vel_flag.float()


def feet_x_distance(env: DreameEnv, cmd_threshold: float = 0.05) -> torch.Tensor:
    """Penalize left/right foot fore-aft offset only for near-zero stand commands."""
    leftfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[0], :] - env.robot.data.root_link_pos_w[:, :]
    rightfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[1], :] - env.robot.data.root_link_pos_w[:, :]
    root_quat = env.robot.data.root_link_quat_w[:, :]
    leftfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(root_quat), leftfoot)
    rightfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(root_quat), rightfoot)
    x_offset = torch.abs(leftfoot_b[:, 0] - rightfoot_b[:, 0])
    stand_cmd = torch.norm(env.command_generator.command[:, :3], dim=1) < cmd_threshold
    return x_offset * stand_cmd.float()


def lateral_feet_y_distance(env: DreameEnv, target_y_sep: float = 0.20, cmd_threshold: float = 0.25) -> torch.Tensor:
    """Penalize lateral foot spacing collapse during non-trivial lateral commands."""
    y_distance_b = compute_feet_y_distance_b(env, target_y_sep)
    lateral_cmd = torch.abs(env.command_generator.command[:, 1]) > cmd_threshold
    return y_distance_b * lateral_cmd.float()


def lateral_outer_foot_lead_reward(
    env: DreameEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cmd_threshold: float = 0.25,
    max_lateral_cmd: float = 1.5,
    min_inner_contact_time: float = 0.02,
    min_outer_lateral_vel: float = 0.05,
    vel_sigma: float = 0.25,
    min_y_sep: float = 0.12,
    sep_margin: float = 0.06,
) -> torch.Tensor:
    """Reward lateral stepping with the outside foot swinging first.

    Positive y command means leftward body-frame motion, so the left foot is outside.
    Negative y command means rightward motion, so the right foot is outside.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    foot_body_ids = asset_cfg.body_ids[:2]
    contact_body_ids = sensor_cfg.body_ids[:2]
    rel_vel_w = asset.data.body_lin_vel_w[:, foot_body_ids, :] - asset.data.root_lin_vel_w[:, None, :]
    root_quat = asset.data.root_link_quat_w[:, None, :].expand(-1, len(foot_body_ids), -1).reshape(-1, 4)
    rel_vel_b = math_utils.quat_apply(
        math_utils.quat_conjugate(root_quat), rel_vel_w.reshape(-1, 3)
    ).reshape(env.num_envs, len(foot_body_ids), 3)

    contact_time = contact_sensor.data.current_contact_time[:, contact_body_ids]
    swing = contact_time <= 0.0
    contact = contact_time > min_inner_contact_time

    vy_cmd = env.command_generator.command[:, 1]
    moving_left = vy_cmd > cmd_threshold
    moving_right = vy_cmd < -cmd_threshold
    active = moving_left | moving_right

    # left foot is index 0, right foot is index 1 throughout the Z1 configs.
    outer_swing = torch.where(moving_left, swing[:, 0], swing[:, 1])
    inner_contact = torch.where(moving_left, contact[:, 1], contact[:, 0])
    outer_lateral_vel = torch.where(moving_left, rel_vel_b[:, 0, 1], -rel_vel_b[:, 1, 1])

    vel_deficit = torch.clamp(min_outer_lateral_vel - outer_lateral_vel, min=0.0)
    vel_score = torch.exp(-torch.square(vel_deficit) / (vel_sigma**2))

    _, _, _, y_sep = compute_feet_y_distance_parts(env, min_y_sep)
    sep_score = torch.clamp((y_sep - min_y_sep) / max(sep_margin, 1.0e-6), min=0.0, max=1.0)
    cmd_scale = torch.clamp(
        (torch.abs(vy_cmd) - cmd_threshold) / max(max_lateral_cmd - cmd_threshold, 1.0e-6),
        min=0.0,
        max=1.0,
    )

    return outer_swing.float() * inner_contact.float() * vel_score * sep_score * cmd_scale * active.float()


def stride_length_symmetry(env: DreameEnv, cmd_threshold: float = 0.2) -> torch.Tensor:
    """Penalize asymmetric left/right stride length in the body frame."""
    leftfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[0], :] - env.robot.data.root_link_pos_w[:, :]
    rightfoot = env.robot.data.body_pos_w[:, env.feet_body_ids[1], :] - env.robot.data.root_link_pos_w[:, :]
    root_quat = env.robot.data.root_link_quat_w[:, :]
    leftfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(root_quat), leftfoot)
    rightfoot_b = math_utils.quat_apply(math_utils.quat_conjugate(root_quat), rightfoot)

    # Use forward (x) displacement magnitude as a proxy for stride length.
    stride_asym = torch.abs(torch.abs(leftfoot_b[:, 0]) - torch.abs(rightfoot_b[:, 0]))
    cmd_active = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > cmd_threshold
    return stride_asym * cmd_active

# Regularization Reward
def ankle_torque(env: DreameEnv) -> torch.Tensor:
    """Penalize large torques on the ankle joints."""
    return torch.sum(torch.square(env.robot.data.applied_torque[:, env.ankle_joint_ids]), dim=1)


def ankle_action(env: DreameEnv) -> torch.Tensor:
    """Penalize ankle joint actions."""
    return torch.sum(torch.abs(env.action[:, env.ankle_joint_ids]), dim=1)


def hip_roll_action(env: DreameEnv) -> torch.Tensor:
    """Penalize hip roll joint actions."""
    return torch.sum(torch.abs(env.action[:, [env.left_leg_ids[1], env.right_leg_ids[1]]]), dim=1)


def hip_yaw_action(env: DreameEnv) -> torch.Tensor:
    """Penalize hip yaw joint actions."""
    return torch.sum(torch.abs(env.action[:, [env.left_leg_ids[2], env.right_leg_ids[2]]]), dim=1)

# Periodic gait-based reward function生成步态周期信号
def gait_clock(phase, air_ratio, delta_t):
    """
    Generate periodic gait clock signals for foot swing and stance phases.

    This function constructs two phase-dependent signals:
    - `I_frc`: active during swing phase (used for penalizing ground force)
    - `I_spd`: active during stance phase (used for penalizing foot speed)

    Transitions between swing and stance are smoothed within a margin of `delta_t`
    to create differentiable transitions.

    Parameters
    ----------
    phase : torch.Tensor
        Normalized gait phase in [0, 1], shape: [num_envs].
    air_ratio : torch.Tensor
        Proportion of the gait cycle spent in swing phase, shape: [num_envs].
    delta_t : float
        Transition width around phase boundaries for smooth interpolation.

    Returns
    -------
    I_frc : torch.Tensor
        Gait-based swing-phase clock signal, range [0, 1], shape: [num_envs].
    I_spd : torch.Tensor
        Gait-based stance-phase clock signal, range [0, 1], shape: [num_envs].

    Notes
    -----
    - The transitions at the boundaries (e.g., swing→stance) are linear interpolations.
    - Used in reward shaping to associate expected behavior with gait phases.
    """
    swing_flag = (phase >= delta_t) & (phase <= (air_ratio - delta_t))
    stand_flag = (phase >= (air_ratio + delta_t)) & (phase <= (1 - delta_t))

    trans_flag1 = phase < delta_t
    trans_flag2 = (phase > (air_ratio - delta_t)) & (phase < (air_ratio + delta_t))
    trans_flag3 = phase > (1 - delta_t)

    I_frc = (
        1.0 * swing_flag
        + (0.5 + phase / (2 * delta_t)) * trans_flag1
        - (phase - air_ratio - delta_t) / (2.0 * delta_t) * trans_flag2
        + 0.0 * stand_flag
        + (phase - 1 + delta_t) / (2 * delta_t) * trans_flag3
    )
    I_spd = 1.0 - I_frc
    return I_frc, I_spd

##  摆动期：脚不能有力（不能踩地）
def gait_feet_frc_perio(env: DreameEnv, delta_t: float = 0.02, cmd_threshold: float = 0.1) -> torch.Tensor:
    """Penalize foot force during the swing phase of the gait."""
    left_frc_swing_mask = gait_clock(env.gait_phase[:, 0], env.phase_ratio[:, 0], delta_t)[0]
    right_frc_swing_mask = gait_clock(env.gait_phase[:, 1], env.phase_ratio[:, 1], delta_t)[0]
    left_frc_score = left_frc_swing_mask * (torch.exp(-200 * torch.square(env.avg_feet_force_per_step[:, 0])))
    right_frc_score = right_frc_swing_mask * (torch.exp(-200 * torch.square(env.avg_feet_force_per_step[:, 1])))
    reward = left_frc_score + right_frc_score
    cmd_active = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > cmd_threshold
    return reward * cmd_active

##  支撑期：脚速度要小
def gait_feet_spd_perio(env: DreameEnv, delta_t: float = 0.02, cmd_threshold: float = 0.1) -> torch.Tensor:
    """Penalize foot speed during the support phase of the gait."""
    left_spd_support_mask = gait_clock(env.gait_phase[:, 0], env.phase_ratio[:, 0], delta_t)[1]
    right_spd_support_mask = gait_clock(env.gait_phase[:, 1], env.phase_ratio[:, 1], delta_t)[1]
    left_spd_score = left_spd_support_mask * (torch.exp(-100 * torch.square(env.avg_feet_speed_per_step[:, 0])))
    right_spd_score = right_spd_support_mask * (torch.exp(-100 * torch.square(env.avg_feet_speed_per_step[:, 1])))
    reward = left_spd_score + right_spd_score
    cmd_active = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > cmd_threshold
    return reward * cmd_active

##  支撑期：脚要有力
def gait_feet_frc_support_perio(env: DreameEnv, delta_t: float = 0.02, cmd_threshold: float = 0.1) -> torch.Tensor:
    """Reward that promotes proper support force during stance (support) phase."""
    left_frc_support_mask = gait_clock(env.gait_phase[:, 0], env.phase_ratio[:, 0], delta_t)[1]
    right_frc_support_mask = gait_clock(env.gait_phase[:, 1], env.phase_ratio[:, 1], delta_t)[1]
    left_frc_score = left_frc_support_mask * (1 - torch.exp(-10 * torch.square(env.avg_feet_force_per_step[:, 0])))
    right_frc_score = right_frc_support_mask * (1 - torch.exp(-10 * torch.square(env.avg_feet_force_per_step[:, 1])))
    reward = left_frc_score + right_frc_score
    cmd_active = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > cmd_threshold
    return reward * cmd_active


def gait_feet_contact_number(
    env: DreameEnv,
    sensor_cfg: SceneEntityCfg,
    contact_threshold: float = 5.0,
    match_reward: float = 1.0,
    mismatch_penalty: float = 0.3,
    stance_phase_threshold: float = 0.5,
    cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward foot contact matching gait phase: stance when phase > threshold, swing otherwise."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > contact_threshold
    stance_mask = env.gait_phase[:, : contact.shape[1]] > stance_phase_threshold
    reward = torch.where(contact == stance_mask, match_reward, -mismatch_penalty)
    reward = torch.mean(reward.float(), dim=1)
    cmd_active = (
        torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    ) > cmd_threshold
    return reward * cmd_active.float()


#====================================================20260403========================================
## 摆动脚离地高度= foot - height scanner平均
def feet_clearance_swing_reward(
    env: DreameEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 0.20,
    sigma: float = 0.03,
    peak_vel_sigma: float = 0.08,
    cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward swing clearance using the max height reached in current swing.

    Instead of checking only the instantaneous foot height, this keeps a per-foot
    running maximum during swing and scores that peak against ``target_height``.
    This better matches "reach target at apex once" behavior.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    feet_pos_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]  # (N, num_feet)
    feet_vel_z = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2]  # (N, num_feet)

    height_scanner = env.scene.sensors.get("height_scanner")
    ground_heights = height_scanner.data.ray_hits_w[..., 2]  # (N, num_rays)
    ground_height_mean = ground_heights.mean(dim=1, keepdim=True)  # (N, 1)

    feet_height = feet_pos_z - ground_height_mean  # (N, num_feet)

    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    swing_mask = contact_time <= 0.0  # bool, (N, num_feet)

    # Keep per-foot running peak height during each swing.
    # On contact, reset peak tracker to current stance height.
    if (not hasattr(env, "_feet_swing_peak_height")) or env._feet_swing_peak_height.shape != feet_height.shape:
        env._feet_swing_peak_height = feet_height.clone()
    env._feet_swing_peak_height = torch.where(
        swing_mask,
        torch.maximum(env._feet_swing_peak_height, feet_height),
        feet_height,
    )

    peak_height = env._feet_swing_peak_height
    height_error = peak_height - target_height
    height_reward = torch.exp(-torch.square(height_error) / (sigma**2))
    reward_per_foot = swing_mask.float() * height_reward

    reward_sum = torch.sum(reward_per_foot, dim=1)
    cmd_mag = torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    cmd_active = cmd_mag > cmd_threshold
    return reward_sum.reshape(env.num_envs) * cmd_active.float()


def phase_swing_foot_trajectory_reward(
    env: DreameEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    delta_t: float = 0.03,
    stance_height: float = 0.02,
    apex_height: float = 0.11,
    sigma: float = 0.04,
    cmd_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward foot height against a smooth phase-dependent swing trajectory."""
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
    height_scanner = env.scene.sensors.get("height_scanner", None)
    if height_scanner is not None:
        ground_heights = height_scanner.data.ray_hits_w[..., 2]
        ground_height = torch.quantile(ground_heights, 0.2, dim=1, keepdim=True)
    else:
        ground_height = torch.zeros((env.num_envs, 1), device=feet_pos_z.device, dtype=feet_pos_z.dtype)
    feet_height = feet_pos_z - ground_height

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    swing_by_contact = contact_time <= 0.0

    targets = []
    weights = []
    for i in range(feet_height.shape[1]):
        phase = env.gait_phase[:, i]
        air_ratio = torch.clamp(env.phase_ratio[:, i], min=1.0e-6)
        swing_weight = gait_clock(phase, air_ratio, delta_t)[0]
        swing_progress = torch.clamp(phase / air_ratio, min=0.0, max=1.0)
        target = stance_height + apex_height * torch.sin(math.pi * swing_progress)
        targets.append(target)
        weights.append(swing_weight * swing_by_contact[:, i].float())

    target_height = torch.stack(targets, dim=1)
    swing_weight = torch.stack(weights, dim=1)
    height_reward = torch.exp(-torch.square(feet_height - target_height) / sigma**2)
    cmd_mag = torch.norm(env.command_generator.command[:, :2], dim=1) + torch.abs(env.command_generator.command[:, 2])
    return torch.sum(height_reward * swing_weight, dim=1) * (cmd_mag > cmd_threshold).float()


##  test
def feet_early_lift_reward(
    env: DreameEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    delta_t: float = 0.02,
    early_ratio: float = 0.35,        # swing 前 35%
    extract_height: float = 0.15,     # 尽快达到的脱困高度
    target_upward_vel: float = 0.20,  # early swing 期希望有一定向上速度
    sigma_h: float = 0.02,
    sigma_v: float = 0.10,
    w_height: float = 0.7,
    w_vel: float = 0.3,
) -> torch.Tensor:
    """Reward early foot lifting in early swing phase.

    组合两部分：
    1) early swing 时脚尽快达到 extract_height
    2) early swing 时脚具有足够向上速度
    """
    asset = env.scene[asset_cfg.name]
    feet_ids = asset_cfg.body_ids
    num_feet = len(feet_ids)

    # -----------------------
    # 1) 脚的位置和速度
    # -----------------------
    feet_pos_z = asset.data.body_pos_w[:, feet_ids, 2]        # (N, F)
    feet_vel_z = asset.data.body_lin_vel_w[:, feet_ids, 2]    # (N, F)

    # -----------------------
    # 2) 地面高度
    # -----------------------
    height_scanner = env.scene.sensors.get("height_scanner", None)
    if height_scanner is None:
        raise RuntimeError(
            "Missing `height_scanner` in `env.scene.sensors`. "
            "Enable it via `env_cfg.scene.height_scanner.enable_height_scan = True` "
            "(e.g. in `legged_lab/envs/dreame/walk_cfg.py`)."
        )
    ground_heights = height_scanner.data.ray_hits_w[..., 2]   # (N, R)
    ground_height = torch.quantile(ground_heights, 0.2, dim=1, keepdim=True)  # (N,1)

    feet_height = feet_pos_z - ground_height   # (N, F)

    # -----------------------
    # 3) early swing mask
    # -----------------------
    early_masks = []
    for i in range(num_feet):
        phase = env.gait_phase[:, i]
        air_ratio = env.phase_ratio[:, i]

        swing_weight = gait_clock(phase, air_ratio, delta_t)[0]

        early_flag = (
            (phase >= delta_t) &
            (phase <= (early_ratio * air_ratio))
        ).float()

        early_mask = swing_weight * early_flag
        early_masks.append(early_mask)

    early_mask = torch.stack(early_masks, dim=1)   # (N, F)

    # -----------------------
    # 4) 高度项：尽快接近 extract_height
    # -----------------------
    height_error = feet_height - extract_height
    height_reward = torch.exp(-torch.square(height_error) / (sigma_h ** 2))

    # -----------------------
    # 5) 向上速度项：鼓励脚及时往上拔
    #    只惩罚“不够向上”，不会鼓励无限大速度
    # -----------------------
    vel_deficit = torch.clamp(target_upward_vel - feet_vel_z, min=0.0)
    vel_reward = torch.exp(-torch.square(vel_deficit) / (sigma_v ** 2))

    # -----------------------
    # 6) 合成
    # -----------------------
    reward = (w_height * height_reward + w_vel * vel_reward) * early_mask
    reward_sum = torch.sum(reward, dim=1)
    return reward_sum.reshape(env.num_envs)


def torque_speed_constraint(
    env: BaseEnv | DreameEnv,
    gear_ratios: dict[str, float],
    motor_torque_inst_max: float = 3.6,
    motor_torque_cont_rated: float = 1.21,
    rpm_constant_torque: float = 3000.0,
    rpm_cutoff: float = 6000.0,
    inst_penalty_weight: float = 100.0,
    cont_penalty_weight: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """TN (torque-speed) motor constraint penalty.

    Converts joint-side torque/velocity to motor-side using per-joint gear ratios,
    then penalizes excess over the instantaneous and continuous (speed-dependent)
    torque limits.  The continuous limit follows a constant-power curve:

        T_cont(n) = T_rated                 for n <= rpm_constant_torque
        T_cont(n) = T_rated * rpm_const / n for rpm_const < n <= rpm_cutoff
        T_cont(n) = 0                        for n > rpm_cutoff

    Loss per joint = inst_w * max(|tau_motor| - inst_max, 0)
                   + cont_w * max(|tau_motor| - T_cont(n), 0)

    Returns the sum across joints (mean would under-penalize multi-joint violations).

    NOTE: motor specs and gear ratios are parameterized via kwargs for easy tuning.
    Replace the default values with actual actuator data before training.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]  # rad/s
    joint_torque = asset.data.computed_torque[:, asset_cfg.joint_ids]  # N·m

    # Resolve per-joint gear ratios (fallback to 1.0 if no pattern matches).
    gear = torch.ones(len(asset_cfg.joint_ids), device=joint_vel.device, dtype=joint_vel.dtype)
    for joint_expr, ratio in gear_ratios.items():
        joint_ids, _ = asset.find_joints(name_keys=[joint_expr], preserve_order=False)
        if len(joint_ids) == 0:
            continue
        joint_ids_t = torch.tensor(joint_ids, device=gear.device, dtype=torch.long)
        target_ids_t = torch.tensor(asset_cfg.joint_ids, device=gear.device, dtype=torch.long)
        match = target_ids_t[:, None] == joint_ids_t[None, :]
        gear = torch.where(match.any(dim=1), torch.full_like(gear, float(ratio)), gear)

    gear_b = gear.unsqueeze(0)  # (1, num_joints)

    # Joint → motor side conversion.
    n_rpm = torch.abs(joint_vel) * (60.0 / (2.0 * math.pi)) * gear_b  # motor RPM
    tau_motor = torch.abs(joint_torque) / gear_b  # motor torque (N·m)

    # Continuous speed-dependent limit (constant-power curve).
    t_cont = torch.where(
        n_rpm <= rpm_constant_torque,
        torch.full_like(tau_motor, motor_torque_cont_rated),
        torch.where(
            n_rpm <= rpm_cutoff,
            motor_torque_cont_rated * rpm_constant_torque / torch.clamp(n_rpm, min=1e-6),
            torch.zeros_like(tau_motor),
        ),
    )

    inst_excess = torch.clamp(tau_motor - motor_torque_inst_max, min=0.0)
    cont_excess = torch.clamp(tau_motor - t_cont, min=0.0)

    loss = inst_penalty_weight * inst_excess + cont_penalty_weight * cont_excess
    return torch.sum(loss, dim=1)
