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

import logging
from collections.abc import Sequence

import isaaclab.utils.math as math_utils
import torch
from isaaclab.sensors.ray_caster import RayCaster as BaseRayCaster
from isaaclab.sensors.ray_caster.ray_cast_utils import obtain_world_pose_from_view
from isaaclab.utils.math import quat_apply, quat_apply_yaw

logger = logging.getLogger(__name__)


class RayCaster(BaseRayCaster):
    def reset(self, env_ids: Sequence[int] | None = None):
        # reset the timers and counters
        super().reset(env_ids)
        # resolve None
        if env_ids is None:
            env_ids = slice(None)
        # resample the drift
        self.drift[env_ids, 0] = self.drift[env_ids, 0].uniform_(*self.cfg.drift_range)
        self.drift[env_ids, 1] = self.drift[env_ids, 1].uniform_(*self.cfg.drift_range)
        self.drift[env_ids, 2] = self.drift[env_ids, 2].uniform_(
            *(self.cfg.drift_range[0] * 0.1, self.cfg.drift_range[1] * 0.1)
        )

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        # IsaacLab's ray-caster pose path may index CPU/foreign-device PhysX views,
        # so normalize env_ids to CPU to keep render-only play on non-default GPUs working.
        if isinstance(env_ids, torch.Tensor) and env_ids.device.type != "cpu":
            env_ids = env_ids.to(device="cpu", dtype=torch.long)
        super()._update_buffers_impl(env_ids)

    def _update_ray_infos(self, env_ids: Sequence[int]):
        # Keep indexing generic PhysX views on CPU ids, then move returned poses onto
        # the ray-caster device so sensor offsets / buffers stay device-consistent.
        if isinstance(env_ids, torch.Tensor) and env_ids.device.type != "cpu":
            env_ids = env_ids.to(device="cpu", dtype=torch.long)

        pos_w, quat_w = obtain_world_pose_from_view(self._view, env_ids)
        sensor_device = self._offset[0].device
        if pos_w.device != sensor_device:
            pos_w = pos_w.to(sensor_device)
            quat_w = quat_w.to(sensor_device)

        pos_w, quat_w = math_utils.combine_frame_transforms(
            pos_w, quat_w, self._offset[0][env_ids], self._offset[1][env_ids]
        )
        pos_w += self.drift[env_ids]
        self._data.pos_w[env_ids] = pos_w
        self._data.quat_w[env_ids] = quat_w

        if self.cfg.attach_yaw_only is not None:
            msg = (
                "Raycaster attribute 'attach_yaw_only' property will be deprecated in a future release."
                " Please use the parameter 'ray_alignment' instead."
            )
            if self.cfg.attach_yaw_only:
                self.cfg.ray_alignment = "yaw"
                msg += " Setting ray_alignment to 'yaw'."
            else:
                self.cfg.ray_alignment = "base"
                msg += " Setting ray_alignment to 'base'."
            logger.warning(msg)

        if self.cfg.ray_alignment == "world":
            pos_w[:, 0:2] += self.ray_cast_drift[env_ids, 0:2]
            ray_starts_w = self.ray_starts[env_ids]
            ray_starts_w += pos_w.unsqueeze(1)
            ray_directions_w = self.ray_directions[env_ids]
        elif self.cfg.ray_alignment == "yaw":
            pos_w[:, 0:2] += quat_apply_yaw(quat_w, self.ray_cast_drift[env_ids])[:, 0:2]
            ray_starts_w = quat_apply_yaw(quat_w.repeat(1, self.num_rays), self.ray_starts[env_ids])
            ray_starts_w += pos_w.unsqueeze(1)
            ray_directions_w = self.ray_directions[env_ids]
        elif self.cfg.ray_alignment == "base":
            pos_w[:, 0:2] += quat_apply(quat_w, self.ray_cast_drift[env_ids])[:, 0:2]
            ray_starts_w = quat_apply(quat_w.repeat(1, self.num_rays), self.ray_starts[env_ids])
            ray_starts_w += pos_w.unsqueeze(1)
            ray_directions_w = quat_apply(quat_w.repeat(1, self.num_rays), self.ray_directions[env_ids])
        else:
            raise RuntimeError(f"Unsupported ray_alignment type: {self.cfg.ray_alignment}.")

        self._ray_starts_w[env_ids] = ray_starts_w
        self._ray_directions_w[env_ids] = ray_directions_w
