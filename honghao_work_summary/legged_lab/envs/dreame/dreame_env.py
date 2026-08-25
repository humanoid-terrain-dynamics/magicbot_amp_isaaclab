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
# Copyright (c) 2025-2026, The Dreame-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the Dreame-Lab Project,
# and is distributed under the BSD-3-Clause license.

from __future__ import annotations

import inspect
import math
import os
from pathlib import Path

import isaaclab.sim as sim_utils
import isaacsim.core.utils.torch as torch_utils  # type: ignore
import numpy as np
import torch
from isaaclab.assets.articulation import Articulation
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import EventManager, RewardManager
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.sensors.camera import TiledCamera
from isaaclab.sim import PhysxCfg, SimulationContext
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer
from isaaclab.utils.math import quat_apply, quat_conjugate
from scipy.spatial.transform import Rotation

from legged_lab.envs.dreame.walk_cfg import DreameWalkFlatEnvCfg
from legged_lab.utils.env_utils.scene import SceneCfg
from rsl_rl.env import VecEnv
from rsl_rl.utils import AMPLoaderDisplay

class DreameEnv(VecEnv):
    URDF_JOINT_NAMES = [
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_yaw_joint",
    ]

    @staticmethod
    def _resolve_isaaclab_log_dir() -> str:
        """Use a repo-local writable log dir instead of IsaacLab's /tmp default."""
        env_log_dir = os.environ.get("ISAACLAB_LOG_DIR")
        if env_log_dir:
            log_dir = Path(env_log_dir).expanduser().resolve()
        else:
            repo_root = Path(__file__).resolve().parents[3]
            log_dir = repo_root / "logs" / "isaaclab"
        log_dir.mkdir(parents=True, exist_ok=True)
        return str(log_dir)

    @staticmethod
    def _resolve_isaaclab_save_logs_to_file() -> bool:
        """Disable IsaacLab file logging by default to avoid shared /tmp permission issues."""
        env_value = os.environ.get("ISAACLAB_SAVE_LOGS_TO_FILE")
        if env_value is None:
            return False
        return env_value.strip().lower() in {"1", "true", "yes", "on"}

    def __init__(
        self,
        cfg: DreameWalkFlatEnvCfg,
        headless,
    ):
        self.cfg: DreameWalkFlatEnvCfg

        self.cfg = cfg
        self.headless = headless
        self.device = self.cfg.device
        self.physics_dt = self.cfg.sim.dt
        self.step_dt = self.cfg.sim.decimation * self.cfg.sim.dt
        self.num_envs = self.cfg.scene.num_envs
        self.seed(cfg.scene.seed)

        sim_cfg_kwargs = dict(
            device=cfg.device,
            dt=cfg.sim.dt,
            render_interval=cfg.sim.decimation,
            physx=PhysxCfg(
                gpu_max_rigid_patch_count=cfg.sim.physx.gpu_max_rigid_patch_count,
                gpu_max_rigid_contact_count=cfg.sim.physx.gpu_max_rigid_contact_count,
                gpu_collision_stack_size=cfg.sim.physx.gpu_collision_stack_size,
                gpu_total_aggregate_pairs_capacity=cfg.sim.physx.gpu_total_aggregate_pairs_capacity,
                gpu_temp_buffer_capacity=cfg.sim.physx.gpu_temp_buffer_capacity,
                gpu_heap_capacity=cfg.sim.physx.gpu_heap_capacity,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=0.3,
                dynamic_friction=0.3,
            ),
        )
        if "save_logs_to_file" in inspect.signature(sim_utils.SimulationCfg).parameters:
            sim_cfg_kwargs["save_logs_to_file"] = self._resolve_isaaclab_save_logs_to_file()
            sim_cfg_kwargs["log_dir"] = self._resolve_isaaclab_log_dir()
        sim_cfg = sim_utils.SimulationCfg(**sim_cfg_kwargs)
        self.sim = SimulationContext(sim_cfg)

        scene_cfg = SceneCfg(config=cfg.scene, physics_dt=self.physics_dt, step_dt=self.step_dt)

        self.scene = InteractiveScene(scene_cfg)

        if getattr(self.cfg.robot, "filter_upper_lower_self_collision", False):
            from legged_lab.utils.z1_collision_filters import apply_z1_upper_lower_filtered_pairs_pre_sim

            n_pairs = apply_z1_upper_lower_filtered_pairs_pre_sim()
            if n_pairs > 0:
                print(f"[Z1] Upper/lower self-collision filters (pre-sim): {n_pairs} pair(s).")

        self.sim.reset()

        self.robot: Articulation = self.scene["robot"]
        self.contact_sensor: ContactSensor = self.scene.sensors["contact_sensor"]

        if self.cfg.scene.height_scanner.enable_height_scan:
            self.height_scanner: RayCaster = self.scene.sensors["height_scanner"]

        # Instantiate LiDAR and Depth Camera Sensors if enabled
        if self.cfg.scene.lidar.enable_lidar:
            self.lidar: RayCaster = self.scene.sensors["lidar"]
        if self.cfg.scene.depth_camera.enable_depth_camera:
            self.depth_camera: TiledCamera = self.scene.sensors["depth_camera"]

        command_cfg = UniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=self.cfg.commands.resampling_time_range,
            # Specialized command groups are partitioned and applied below so that
            # their configured shares do not overlap in UniformVelocityCommand.
            rel_standing_envs=(
                0.0
                if getattr(self.cfg.commands, "rel_lateral_envs", 0.0) > 0.0
                else self.cfg.commands.rel_standing_envs
            ),
            rel_heading_envs=self.cfg.commands.rel_heading_envs,
            heading_command=self.cfg.commands.heading_command,
            heading_control_stiffness=self.cfg.commands.heading_control_stiffness,
            debug_vis=self.cfg.commands.debug_vis,
            ranges=self.cfg.commands.ranges,
        )
        self.command_generator = UniformVelocityCommand(cfg=command_cfg, env=self)
        self._lin_vel_x_curriculum_init_max = float(self.cfg.commands.ranges.lin_vel_x[1])
        self.reward_manager = RewardManager(self.cfg.reward, self)
        self._init_reward_weight_curriculum()

        self.init_buffers()

        env_ids = torch.arange(self.num_envs, device=self.device)
        self.event_manager = EventManager(self.cfg.domain_rand.events, self)
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
        self.reset(env_ids)

        self.amp_loader_display = AMPLoaderDisplay(
            motion_files=self.cfg.amp_motion_files_display, device=self.device, time_between_frames=self.physics_dt
        )
        self.motion_len = self.amp_loader_display.trajectory_num_frames[0]

    def init_buffers(self):
        self.extras = {}
        self._cmd_tracking_bad_time = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)

        self.max_episode_length_s = self.cfg.scene.max_episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.step_dt)
        # self.num_actions = self.robot.data.default_joint_pos.shape[1]
        policy_joint_names = (
            self.cfg.robot.urdf_joint_names if self.cfg.robot.urdf_joint_names else self.URDF_JOINT_NAMES
        )
        self.urdf_joint_ids, _ = self.robot.find_joints(
            name_keys=policy_joint_names,
            preserve_order=True,
        )
        self.num_actions = len(self.urdf_joint_ids)
        self.clip_actions = self.cfg.normalization.clip_actions
        self.clip_obs = self.cfg.normalization.clip_observations

        self.action_scale = self.cfg.robot.action_scale
        self.action_buffer = DelayBuffer(
            self.cfg.domain_rand.action_delay.params["max_delay"], self.num_envs, device=self.device
        )
        self.action_buffer.compute(
            torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        )
        if self.cfg.domain_rand.action_delay.enable:
            time_lags = torch.randint(
                low=self.cfg.domain_rand.action_delay.params["min_delay"],
                high=self.cfg.domain_rand.action_delay.params["max_delay"] + 1,
                size=(self.num_envs,),
                dtype=torch.int,
                device=self.device,
            )
            self.action_buffer.set_time_lag(time_lags, torch.arange(self.num_envs, device=self.device))

        self._init_joint_obs_delay_buffers()

        self.robot_cfg = SceneEntityCfg(name="robot")
        self.robot_cfg.resolve(self.scene)
        self.termination_contact_cfg = SceneEntityCfg(
            name="contact_sensor", body_names=self.cfg.robot.terminate_contacts_body_names
        )
        self.termination_contact_cfg.resolve(self.scene)
        self.feet_cfg = SceneEntityCfg(name="contact_sensor", body_names=self.cfg.robot.feet_body_names)
        self.feet_cfg.resolve(self.scene)

        #TODO
        _feet_body_names = (
            self.cfg.robot.feet_body_names
            if self.cfg.robot.feet_body_names
            else ["left_ankle_roll_link", "right_ankle_roll_link"]
        )
        self.feet_body_ids, _ = self.robot.find_bodies(name_keys=_feet_body_names, preserve_order=True)
        _hand_body_names = (
            self.cfg.robot.hand_body_names
            if self.cfg.robot.hand_body_names
            else ["left_wrist_yaw_link", "right_wrist_yaw_link"]
        )
        self.hand_body_ids, _ = self.robot.find_bodies(name_keys=_hand_body_names, preserve_order=True)
        _elbow_body_names = (
            self.cfg.robot.elbow_body_names
            if self.cfg.robot.elbow_body_names
            else ["left_elbow_link", "right_elbow_link"]
        )
        self.elbow_body_ids, _ = self.robot.find_bodies(name_keys=_elbow_body_names, preserve_order=True)
        _knee_body_names = (
            self.cfg.robot.knee_body_names
            if self.cfg.robot.knee_body_names
            else ["left_knee_link", "right_knee_link"]
        )
        self.knee_body_ids, _ = self.robot.find_bodies(name_keys=_knee_body_names, preserve_order=True)
        # Z1 uses a single head body. None auto-detects it; [] disables head tracking.
        self.head_body_ids: list[int] = []
        _head_body_names_cfg = self.cfg.robot.head_body_names
        if _head_body_names_cfg is not None:
            if len(_head_body_names_cfg) > 0:
                self.head_body_ids, _ = self.robot.find_bodies(
                    name_keys=_head_body_names_cfg, preserve_order=True
                )
        else:
            for _head_body_name in ("head_link",):
                if _head_body_name in self.robot.body_names:
                    self.head_body_ids, _ = self.robot.find_bodies(
                        name_keys=[_head_body_name], preserve_order=True
                    )
                    break
        _left_leg_names = (
            self.cfg.robot.left_leg_joint_names
            if self.cfg.robot.left_leg_joint_names
            else [
                "left_hip_pitch_joint",
                "left_hip_roll_joint",
                "left_hip_yaw_joint",
                "left_knee_joint",
                "left_ankle_pitch_joint",
                "left_ankle_roll_joint",
            ]
        )
        _right_leg_names = (
            self.cfg.robot.right_leg_joint_names
            if self.cfg.robot.right_leg_joint_names
            else [
                "right_hip_pitch_joint",
                "right_hip_roll_joint",
                "right_hip_yaw_joint",
                "right_knee_joint",
                "right_ankle_pitch_joint",
                "right_ankle_roll_joint",
            ]
        )
        self.left_leg_ids, _ = self.robot.find_joints(name_keys=_left_leg_names, preserve_order=True)
        self.right_leg_ids, _ = self.robot.find_joints(name_keys=_right_leg_names, preserve_order=True)
        waist_joint_names = (
            self.cfg.robot.waist_joint_names
            if self.cfg.robot.waist_joint_names
            else ["waist_yaw_joint"]
        )
        left_arm_joint_names = (
            self.cfg.robot.left_arm_joint_names
            if self.cfg.robot.left_arm_joint_names
            else [
                "left_shoulder_pitch_joint",
                "left_shoulder_roll_joint",
                "left_shoulder_yaw_joint",
                "left_elbow_joint",
                "left_wrist_yaw_joint",
            ]
        )
        right_arm_joint_names = (
            self.cfg.robot.right_arm_joint_names
            if self.cfg.robot.right_arm_joint_names
            else [
                "right_shoulder_pitch_joint",
                "right_shoulder_roll_joint",
                "right_shoulder_yaw_joint",
                "right_elbow_joint",
                "right_wrist_yaw_joint",
            ]
        )
        self.waist_ids, _ = self.robot.find_joints(name_keys=waist_joint_names, preserve_order=True)
        self.left_arm_ids, _ = self.robot.find_joints(name_keys=left_arm_joint_names, preserve_order=True)
        self.right_arm_ids, _ = self.robot.find_joints(name_keys=right_arm_joint_names, preserve_order=True)
        self.head_ids: list[int] = []
        _head_joint_names = ["head_pitch_joint", "head_yaw_joint"]
        if all(n in self.robot.joint_names for n in _head_joint_names):
            self.head_ids, _ = self.robot.find_joints(name_keys=_head_joint_names, preserve_order=True)
        self._amp_vel_dt = float(self.step_dt)
        n_head = len(self.head_ids)
        self._amp_prev_head_pos = torch.zeros(self.num_envs, max(n_head, 1), device=self.device)
        self._amp_prev_head_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        _ankle_joint_names = (
            self.cfg.robot.ankle_joint_names
            if self.cfg.robot.ankle_joint_names
            else [
                "left_ankle_pitch_joint",
                "right_ankle_pitch_joint",
                "left_ankle_roll_joint",
                "right_ankle_roll_joint",
            ]
        )
        self.ankle_joint_ids, _ = self.robot.find_joints(name_keys=_ankle_joint_names, preserve_order=True)

        # Optional: explicit AMP end-effector body IDs for seed experiments.
        self._amp_ee_body_ids: list[int] = []
        if self.cfg.robot.amp_end_effector_body_names:
            self._amp_ee_body_ids, _ = self.robot.find_bodies(
                name_keys=self.cfg.robot.amp_end_effector_body_names, preserve_order=True
            )

        self.obs_scales = self.cfg.normalization.obs_scales
        self.add_noise = self.cfg.noise.add_noise

        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.sim_step_counter = 0
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        # Init gait parameter
        self.gait_phase = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
        self.gait_cycle = torch.full(
            (self.num_envs,), self.cfg.gait.gait_cycle, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.phase_ratio = torch.tensor(
            [self.cfg.gait.gait_air_ratio_l, self.cfg.gait.gait_air_ratio_r], dtype=torch.float, device=self.device
        ).repeat(self.num_envs, 1)
        self.phase_offset = torch.tensor(
            [self.cfg.gait.gait_phase_offset_l, self.cfg.gait.gait_phase_offset_r],
            dtype=torch.float,
            device=self.device,
        ).repeat(self.num_envs, 1)
        self.action = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_force_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_speed_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.imu_ang_vel_bias = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self.imu_gravity_bias = torch.zeros(self.num_envs, 3, dtype=torch.float, device=self.device, requires_grad=False)
        self._init_specialized_command_masks()
        self.init_obs_buffer()

    def visualize_motion(self, time, traj_idx: int = 0):
        """
        Update the robot simulation state based on the AMP motion capture data at a given time.

        This function sets the joint positions and velocities, root position and orientation,
        and linear/angular velocities according to the AMP motion frame at the specified time,
        then steps the simulation and updates the scene.

        Args:
            time (float): The time (in seconds) at which to fetch the AMP motion frame.

        Returns:
            None
        """
        visual_motion_frame = self.amp_loader_display.get_full_frame_at_time(traj_idx, time)
        # print("--------------------------visual_motion_frame =",visual_motion_frame.shape)
        device = self.device

        dof_pos = torch.zeros((self.num_envs, self.robot.num_joints), device=device)
        dof_vel = torch.zeros((self.num_envs, self.robot.num_joints), device=device)
        num_dof = len(self.urdf_joint_ids)
        dof_pos_start = 6
        dof_pos_end = dof_pos_start + num_dof
        root_lin_vel_start = dof_pos_end
        root_lin_vel_end = root_lin_vel_start + 3
        root_ang_vel_start = root_lin_vel_end
        root_ang_vel_end = root_ang_vel_start + 3
        dof_vel_start = root_ang_vel_end
        dof_vel_end = dof_vel_start + num_dof

        expected_frame_dim = 6 + num_dof + 3 + 3 + num_dof
        if visual_motion_frame.shape[0] < expected_frame_dim:
            raise ValueError(
                f"AMP visualization frame is too short: got {visual_motion_frame.shape[0]}, expected >= {expected_frame_dim}"
            )

        dof_pos[:, self.urdf_joint_ids] = visual_motion_frame[dof_pos_start:dof_pos_end]
        dof_vel[:, self.urdf_joint_ids] = visual_motion_frame[dof_vel_start:dof_vel_end]

        self.robot.write_joint_position_to_sim(dof_pos)
        self.robot.write_joint_velocity_to_sim(dof_vel)

        env_ids = torch.arange(self.num_envs, device=device)

        root_pos = visual_motion_frame[:3].clone()
        root_pos[2] += 0.3

        euler = visual_motion_frame[3:6].cpu().numpy()
        quat_xyzw = Rotation.from_euler("XYZ", euler, degrees=False).as_quat()  # [x, y, z, w]
        quat_wxyz = torch.tensor(
            [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=torch.float32, device=device
        )

        lin_vel = visual_motion_frame[root_lin_vel_start:root_lin_vel_end].clone()
        ang_vel = visual_motion_frame[root_ang_vel_start:root_ang_vel_end].clone()

        # root state: [x, y, z, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz]
        root_state = torch.zeros((self.num_envs, 13), device=device)
        root_state[:, 0:3] = torch.tile(root_pos.unsqueeze(0), (self.num_envs, 1))
        root_state[:, 3:7] = torch.tile(quat_wxyz.unsqueeze(0), (self.num_envs, 1))
        root_state[:, 7:10] = torch.tile(lin_vel.unsqueeze(0), (self.num_envs, 1))
        root_state[:, 10:13] = torch.tile(ang_vel.unsqueeze(0), (self.num_envs, 1))

        self.robot.write_root_state_to_sim(root_state, env_ids)
        self.sim.render()
        self.sim.step()
        self.scene.update(dt=self.step_dt)

        return self.get_amp_obs_for_expert_trans()

    def _get_height_scan_obs(self) -> torch.Tensor | None:
        """Relative ground height grid (pelvis z - ray hit z - offset), critic-only privileged obs."""
        if not getattr(self.cfg.scene.height_scanner, "enable_height_scan", False):
            return None
        if not hasattr(self, "height_scanner"):
            return None
        return (
            self.height_scanner.data.pos_w[:, 2].unsqueeze(1)
            - self.height_scanner.data.ray_hits_w[..., 2]
            - self.cfg.normalization.height_scan_offset
        ) * self.obs_scales.height_scan

    def compute_current_observations(self):
        robot = self.robot
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        ang_vel = robot.data.root_ang_vel_b + self.imu_ang_vel_bias
        projected_gravity = robot.data.projected_gravity_b + self.imu_gravity_bias
        command = self.command_generator.command
        # joint_pos = robot.data.joint_pos - robot.data.default_joint_pos
        # joint_vel = robot.data.joint_vel - robot.data.default_joint_vel
        joint_pos, joint_vel = self._get_delayed_joint_pos_vel_rel()
        action = self.action_buffer._circular_buffer.buffer[:, -1, :]
        root_lin_vel = robot.data.root_lin_vel_b
        feet_contact = torch.max(torch.norm(net_contact_forces[:, :, self.feet_cfg.body_ids], dim=-1), dim=1)[0] > 0.5

        current_actor_obs = torch.cat(
            [
                ang_vel * self.obs_scales.ang_vel,  # 3
                projected_gravity * self.obs_scales.projected_gravity,  # 3
                command * self.obs_scales.commands,  # 3
                joint_pos * self.obs_scales.joint_pos,  # 20
                joint_vel * self.obs_scales.joint_vel,  # 20
                action * self.obs_scales.actions,  # 20
                torch.sin(2 * torch.pi * self.gait_phase),  # 2
                torch.cos(2 * torch.pi * self.gait_phase),  # 2
                self.phase_ratio,  # 2
            ],
            dim=-1,
        )
        current_critic_obs = torch.cat([current_actor_obs, root_lin_vel * self.obs_scales.lin_vel, feet_contact], dim=-1)

        return current_actor_obs, current_critic_obs

    def compute_observations(self):
        current_actor_obs, current_critic_obs = self.compute_current_observations()
        if self.add_noise:
            current_actor_obs += (2 * torch.rand_like(current_actor_obs) - 1) * self.noise_scale_vec

        self.actor_obs_buffer.append(current_actor_obs)
        self.critic_obs_buffer.append(current_critic_obs)

        actor_obs = self.actor_obs_buffer.buffer.reshape(self.num_envs, -1)
        critic_obs = self.critic_obs_buffer.buffer.reshape(self.num_envs, -1)
        height_scan = self._get_height_scan_obs()
        if height_scan is not None:
            critic_obs = torch.cat([critic_obs, height_scan], dim=-1)

        if self.cfg.scene.depth_camera.enable_depth_camera:
            depth_image = self.depth_camera.data.output["distance_to_image_plane"]

            # (num_envs, height, width, 1) --> (num_envs, height * width)
            flattened_depth = depth_image.view(self.num_envs, -1)

            # Append the flattened depth data to the end of the actor and critic observation vectors.
            actor_obs = torch.cat([actor_obs, flattened_depth], dim=-1)
            critic_obs = torch.cat([critic_obs, flattened_depth], dim=-1)

        actor_obs = torch.clip(actor_obs, -self.clip_obs, self.clip_obs)
        critic_obs = torch.clip(critic_obs, -self.clip_obs, self.clip_obs)

        return actor_obs, critic_obs

    def reset(self, env_ids):
        if len(env_ids) == 0:
            return

        # Reset buffer
        self.avg_feet_force_per_step[env_ids] = 0.0
        self.avg_feet_speed_per_step[env_ids] = 0.0

        self.extras["log"] = dict()
        if getattr(self.cfg, "enable_reset_cause_logging", False) and hasattr(self, "_last_reset_cause_log"):
            self.extras["log"].update(self._last_reset_cause_log)
        self._update_command_curriculum(env_ids)
        if self.cfg.scene.terrain_generator is not None:
            if self.cfg.scene.terrain_generator.curriculum:
                terrain_levels = self.update_terrain_levels(env_ids)
                self.extras["log"].update(terrain_levels)

        self.scene.reset(env_ids)
        self._randomize_imu_offset(env_ids)
        if "reset" in self.event_manager.available_modes:
            self.event_manager.apply(
                mode="reset",
                env_ids=env_ids,
                dt=self.step_dt,
                global_env_step_count=self.sim_step_counter // self.cfg.sim.decimation,
            )

        reward_extras = self.reward_manager.reset(env_ids)
        self.extras["log"].update(reward_extras)
        self.extras["time_outs"] = self.time_out_buf

        self.command_generator.reset(env_ids)
        self._apply_specialized_command_masks()
        self._cmd_tracking_bad_time[env_ids] = 0.0
        self.actor_obs_buffer.reset(env_ids)
        self.critic_obs_buffer.reset(env_ids)
        self.action_buffer.reset(env_ids)
        if getattr(self, "_joint_obs_delay_enabled", False):
            self._sample_joint_obs_delay_steps(env_ids)
            self._prime_joint_obs_delay_buffer(env_ids)
        self.episode_length_buf[env_ids] = 0

        self.scene.write_data_to_sim()
        self.sim.forward()
        self._align_root_height_to_terrain(env_ids)
        self._amp_prev_head_valid[env_ids] = False

    def set_amp_vel_dt(self, dt: float) -> None:
        """Set 螖t for AMP head joint-vel finite difference (export uses FrameDuration)."""
        self._amp_vel_dt = max(float(dt), 1e-6)

    def reset_amp_obs_vel_state(self, vel_dt: float | None = None) -> None:
        """Invalidate AMP head-vel history (call before expert export loops)."""
        if vel_dt is not None:
            self.set_amp_vel_dt(vel_dt)
        self._amp_prev_head_valid[:] = False

    def _get_head_amp_dof_vel(self, head_pos: torch.Tensor) -> torch.Tensor:
        """Head joint vel via pos finite difference at ``_amp_vel_dt`` (matches expert FrameDuration)."""
        if head_pos.shape[-1] == 0:
            return head_pos
        dt = max(float(self._amp_vel_dt), 1e-6)
        sim_vel = self.robot.data.joint_vel[:, self.head_ids]
        invalid = ~self._amp_prev_head_valid
        head_vel = torch.empty_like(head_pos)
        if torch.any(invalid):
            head_vel[invalid] = sim_vel[invalid]
        if torch.any(self._amp_prev_head_valid):
            valid = self._amp_prev_head_valid
            head_vel[valid] = (head_pos[valid] - self._amp_prev_head_pos[valid, : head_pos.shape[-1]]) / dt
        self._amp_prev_head_pos[:, : head_pos.shape[-1]].copy_(head_pos)
        self._amp_prev_head_valid[:] = True
        return head_vel

    def _align_root_height_to_terrain(self, env_ids: torch.Tensor) -> None:
        """Adjust root z on reset to keep a consistent clearance above local terrain."""
        if not getattr(self.cfg.scene.height_scanner, "enable_height_scan", False):
            return
        height_scanner = self.scene.sensors.get("height_scanner", None)
        if height_scanner is None:
            return

        # Ensure sensor buffers are up-to-date after reset/event application.
        self.scene.update(dt=0.0)
        ground_heights = height_scanner.data.ray_hits_w[env_ids, ..., 2]
        ground_z = torch.quantile(ground_heights, 0.2, dim=1)

        root_state = self.robot.data.root_state_w[env_ids].clone()
        current_clearance = root_state[:, 2] - ground_z

        # Use configured init-state z as desired clearance above local ground.
        init_pos = getattr(self.cfg.scene.robot.init_state, "pos", (0.0, 0.0, 0.75))
        target_clearance = float(init_pos[2])
        root_state[:, 2] += target_clearance - current_clearance

        self.robot.write_root_state_to_sim(root_state, env_ids)
        self.scene.write_data_to_sim()
        self.sim.forward()

    def _randomize_imu_offset(self, env_ids: torch.Tensor) -> None:
        imu_cfg = getattr(self.cfg.domain_rand, "imu_offset", None)
        if imu_cfg is None or not getattr(imu_cfg, "enable", False):
            self.imu_ang_vel_bias[env_ids] = 0.0
            self.imu_gravity_bias[env_ids] = 0.0
            return

        ang_lo, ang_hi = imu_cfg.ang_vel_bias_range
        grav_lo, grav_hi = imu_cfg.gravity_bias_range
        self.imu_ang_vel_bias[env_ids] = torch.empty((len(env_ids), 3), device=self.device).uniform_(ang_lo, ang_hi)
        self.imu_gravity_bias[env_ids] = torch.empty((len(env_ids), 3), device=self.device).uniform_(grav_lo, grav_hi)

    def step(self, actions: torch.Tensor):
        delayed_actions = self.action_buffer.compute(actions)
        self.action = torch.clip(delayed_actions, -self.clip_actions, self.clip_actions).to(self.device)

        # processed_actions = self.action * self.action_scale + self.robot.data.default_joint_pos
        processed_actions = self.robot.data.default_joint_pos.clone()
        processed_actions[:, self.urdf_joint_ids] = (
            self.action * self.action_scale + self.robot.data.default_joint_pos[:, self.urdf_joint_ids]
        )
        # print("self.robot.data.default_joint_pos= ",self.robot.data.default_joint_pos)
        # print("self.action_scale= ",self.action_scale)
        # print("self.action= ",self.action)
        self.avg_feet_force_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_speed_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        for _ in range(self.cfg.sim.decimation):
            self.sim_step_counter += 1
            self.robot.set_joint_position_target(processed_actions)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt)

            self.avg_feet_force_per_step += torch.norm(
                self.contact_sensor.data.net_forces_w[:, self.feet_cfg.body_ids, :3], dim=-1
            )
            self.avg_feet_speed_per_step += torch.norm(self.robot.data.body_lin_vel_w[:, self.feet_body_ids, :2], dim=-1)

        self.avg_feet_force_per_step /= self.cfg.sim.decimation
        self.avg_feet_speed_per_step /= self.cfg.sim.decimation

        self._record_joint_obs_ring_if_enabled()

        if not self.headless:
            self.sim.render()

        self.episode_length_buf += 1
        self._calculate_gait_para()

        self.command_generator.compute(self.step_dt)
        self._apply_specialized_command_masks()
        self._update_push_curriculum()
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)

        self.reset_buf, self.time_out_buf = self.check_reset()
        reward_buf = self.reward_manager.compute(self.step_dt)
        self.reset_env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset(self.reset_env_ids)

        actor_obs, critic_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs}
        self._update_reward_weight_curriculum()
        self._log_command_curriculum_status()

        return actor_obs, reward_buf, self.reset_buf, self.extras

    def _update_command_curriculum(self, env_ids: torch.Tensor) -> None:
        if not getattr(self.cfg.commands, "enable_lin_vel_x_curriculum", False):
            return
        final_max = getattr(self.cfg.commands, "lin_vel_x_final_max", None)
        if final_max is None:
            return
        if env_ids.numel() == 0:
            return

        term_name = getattr(self.cfg.commands, "lin_vel_x_curriculum_reward_term", "track_lin_vel_xy_exp")
        if term_name not in self.reward_manager._episode_sums:
            return

        threshold_ratio = float(getattr(self.cfg.commands, "lin_vel_x_curriculum_threshold_ratio", 0.8))
        increment = float(getattr(self.cfg.commands, "lin_vel_x_curriculum_increment", 0.1))

        try:
            term_idx = self.reward_manager._term_names.index(term_name)
            term_weight = float(self.reward_manager._term_cfgs[term_idx].weight)
        except ValueError:
            return

        tracking_mean = torch.mean(self.reward_manager._episode_sums[term_name][env_ids]).item()
        criterion_lhs = tracking_mean / float(self.max_episode_length_s)
        criterion_rhs = threshold_ratio * term_weight

        if criterion_lhs <= criterion_rhs:
            return

        cur_min, cur_max = self.cfg.commands.ranges.lin_vel_x
        new_max = min(float(final_max), float(cur_max) + increment)
        self.cfg.commands.ranges.lin_vel_x = (cur_min, new_max)
        self.command_generator.cfg.ranges.lin_vel_x = (cur_min, new_max)
        self.extras["log"]["Curriculum/lin_vel_x_command_max"] = float(new_max)
        self.extras["log"]["Curriculum/lin_vel_x_trigger_lhs"] = float(criterion_lhs)
        self.extras["log"]["Curriculum/lin_vel_x_trigger_rhs"] = float(criterion_rhs)

    def _init_reward_weight_curriculum(self) -> None:
        self._reward_curriculum_enabled = bool(getattr(self.cfg, "enable_reward_weight_curriculum", False))
        self._reward_curriculum_steps = int(max(1, getattr(self.cfg, "reward_weight_curriculum_steps", 1)))
        self._reward_curriculum_targets = dict(getattr(self.cfg, "reward_weight_curriculum_targets", {}))
        self._reward_curriculum_start_weights: dict[str, float] = {}
        if not self._reward_curriculum_enabled or not self._reward_curriculum_targets:
            return
        for term_name in self._reward_curriculum_targets.keys():
            if term_name not in self.reward_manager._term_names:
                continue
            term_idx = self.reward_manager._term_names.index(term_name)
            self._reward_curriculum_start_weights[term_name] = float(self.reward_manager._term_cfgs[term_idx].weight)

    def _update_reward_weight_curriculum(self) -> None:
        if not getattr(self, "_reward_curriculum_enabled", False):
            return
        if not self._reward_curriculum_start_weights:
            return

        progress = min(1.0, float(self.sim_step_counter) / float(self._reward_curriculum_steps))
        if "log" not in self.extras:
            self.extras["log"] = {}
        self.extras["log"]["Curriculum/reward_weight_progress"] = float(progress)

        for term_name, start_weight in self._reward_curriculum_start_weights.items():
            if term_name not in self.reward_manager._term_names:
                continue
            term_idx = self.reward_manager._term_names.index(term_name)
            end_weight = float(self._reward_curriculum_targets[term_name])
            new_weight = start_weight + (end_weight - start_weight) * progress
            self.reward_manager._term_cfgs[term_idx].weight = float(new_weight)
            self.extras["log"][f"Curriculum/reward_weight/{term_name}"] = float(new_weight)

    def _update_push_curriculum(self) -> None:
        """Linearly increase interval-push severity for configs that opt in."""
        if not getattr(self.cfg, "enable_push_curriculum", False):
            return

        steps = int(max(1, getattr(self.cfg, "push_curriculum_steps", 1)))
        progress = min(1.0, float(self.sim_step_counter) / float(steps))
        velocity_start = float(getattr(self.cfg, "push_curriculum_velocity_max_start", 1.0))
        velocity_end = float(getattr(self.cfg, "push_curriculum_velocity_max_end", velocity_start))
        interval_start = getattr(self.cfg, "push_curriculum_interval_start", (10.0, 15.0))
        interval_end = getattr(self.cfg, "push_curriculum_interval_end", interval_start)

        velocity_max = velocity_start + (velocity_end - velocity_start) * progress
        interval = tuple(
            float(start) + (float(end) - float(start)) * progress
            for start, end in zip(interval_start, interval_end, strict=True)
        )
        push_event = self.cfg.domain_rand.events.push_robot
        push_event.params["velocity_range"] = {"x": (-velocity_max, velocity_max), "y": (-velocity_max, velocity_max)}
        push_event.interval_range_s = interval

        if "log" not in self.extras:
            self.extras["log"] = {}
        self.extras["log"]["Curriculum/push_progress"] = progress
        self.extras["log"]["Curriculum/push_velocity_max"] = velocity_max
        self.extras["log"]["Curriculum/push_interval_min_s"] = interval[0]
        self.extras["log"]["Curriculum/push_interval_max_s"] = interval[1]

    def _log_command_curriculum_status(self) -> None:
        if not getattr(self.cfg.commands, "enable_lin_vel_x_curriculum", False):
            return
        if "log" not in self.extras:
            self.extras["log"] = {}

        cur_min, cur_max = self.cfg.commands.ranges.lin_vel_x
        self.extras["log"]["Curriculum/lin_vel_x_command_max"] = float(cur_max)
        final_max = getattr(self.cfg.commands, "lin_vel_x_final_max", None)
        if final_max is not None:
            self.extras["log"]["Curriculum/lin_vel_x_target_max"] = float(final_max)

        term_name = getattr(self.cfg.commands, "lin_vel_x_curriculum_reward_term", "track_lin_vel_xy_exp")
        if term_name not in self.reward_manager._episode_sums:
            return

        threshold_ratio = float(getattr(self.cfg.commands, "lin_vel_x_curriculum_threshold_ratio", 0.8))
        try:
            term_idx = self.reward_manager._term_names.index(term_name)
            term_weight = float(self.reward_manager._term_cfgs[term_idx].weight)
        except ValueError:
            return

        tracking_mean = torch.mean(self.reward_manager._episode_sums[term_name]).item()
        criterion_lhs = tracking_mean / float(self.max_episode_length_s)
        criterion_rhs = threshold_ratio * term_weight
        self.extras["log"]["Curriculum/lin_vel_x_trigger_lhs"] = float(criterion_lhs)
        self.extras["log"]["Curriculum/lin_vel_x_trigger_rhs"] = float(criterion_rhs)

    def check_reset(self):
        net_contact_forces = self.contact_sensor.data.net_forces_w_history

        contact_termination = torch.any(
            torch.max(
                torch.norm(
                    net_contact_forces[:, :, self.termination_contact_cfg.body_ids],
                    dim=-1,
                ),
                dim=1,
            )[0]
            > 1.0,
            dim=1,
        )
        time_out_buf = self.episode_length_buf >= self.max_episode_length

        # TODO
        # fallen_by_height = self.robot.data.root_pos_w[:, 2] < 0.2 #娌¤€冭檻鍦板舰楂樺害锛屾厧鐢?        # reset_buf |= fallen_by_height

        # Terminate when the base tilt exceeds the configured orientation threshold.
        g_b = self.robot.data.projected_gravity_b  # (N, 3)
        tilt = torch.acos(torch.clamp(-g_b[:, 2], -1.0, 1.0))
        _tilt_threshold = float(getattr(self.cfg, "tilt_threshold_rad", 0.3 * np.pi))
        bad_orientation = tilt >= _tilt_threshold
        cmd_bad_tracking = self._check_command_tracking_failure()
        reset_buf = contact_termination | bad_orientation | cmd_bad_tracking
        fallen_by_height = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        # Optional: terminate when base height drops below threshold (fall/collapse).
        if getattr(self.cfg, "enable_base_height_termination", False):
            _height_threshold = float(getattr(self.cfg, "base_height_threshold", 0.3))
            fallen_by_height = self.robot.data.root_pos_w[:, 2] < _height_threshold
            reset_buf |= fallen_by_height

        reset_buf |= time_out_buf
        if getattr(self.cfg, "enable_reset_cause_logging", False):
            reset_count = torch.clamp(reset_buf.float().sum(), min=1.0)
            reset_mask = reset_buf.float()
            self._last_reset_cause_log = {
                "ResetCause/contact_all": float(contact_termination.float().mean().item()),
                "ResetCause/tilt_all": float(bad_orientation.float().mean().item()),
                "ResetCause/cmd_tracking_all": float(cmd_bad_tracking.float().mean().item()),
                "ResetCause/base_height_all": float(fallen_by_height.float().mean().item()),
                "ResetCause/time_out_all": float(time_out_buf.float().mean().item()),
                "ResetCause/contact_of_resets": float(
                    (contact_termination.float() * reset_mask).sum().div(reset_count).item()
                ),
                "ResetCause/tilt_of_resets": float(
                    (bad_orientation.float() * reset_mask).sum().div(reset_count).item()
                ),
                "ResetCause/cmd_tracking_of_resets": float(
                    (cmd_bad_tracking.float() * reset_mask).sum().div(reset_count).item()
                ),
                "ResetCause/base_height_of_resets": float(
                    (fallen_by_height.float() * reset_mask).sum().div(reset_count).item()
                ),
                "ResetCause/time_out_of_resets": float(
                    (time_out_buf.float() * reset_mask).sum().div(reset_count).item()
                ),
            }
        return reset_buf, time_out_buf

    def _check_command_tracking_failure(self) -> torch.Tensor:
        if not getattr(self.cfg, "enable_cmd_tracking_termination", False):
            return torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        cmd = self.command_generator.command
        act_lin = self.robot.data.root_lin_vel_b[:, :2]
        act_yaw = self.robot.data.root_ang_vel_b[:, 2]

        lin_err = torch.norm(act_lin - cmd[:, :2], dim=-1)
        yaw_err = torch.abs(act_yaw - cmd[:, 2])

        lin_cmd_mag = torch.norm(cmd[:, :2], dim=-1)
        yaw_cmd_mag = torch.abs(cmd[:, 2])

        min_lin_cmd = float(getattr(self.cfg, "cmd_tracking_min_lin_cmd", 0.2))
        min_yaw_cmd = float(getattr(self.cfg, "cmd_tracking_min_yaw_cmd", 0.3))
        lin_err_th = float(getattr(self.cfg, "cmd_tracking_lin_err_threshold", 0.8))
        yaw_err_th = float(getattr(self.cfg, "cmd_tracking_yaw_err_threshold", 1.0))
        fail_time_s = float(getattr(self.cfg, "cmd_tracking_fail_time_s", 3.0))

        track_required = (lin_cmd_mag > min_lin_cmd) | (yaw_cmd_mag > min_yaw_cmd)
        tracking_bad = track_required & ((lin_err > lin_err_th) | (yaw_err > yaw_err_th))

        self._cmd_tracking_bad_time = torch.where(
            tracking_bad,
            self._cmd_tracking_bad_time + self.step_dt,
            torch.zeros_like(self._cmd_tracking_bad_time),
        )
        return self._cmd_tracking_bad_time >= fail_time_s

    def init_obs_buffer(self):
        if self.add_noise:
            actor_obs, _ = self.compute_current_observations()
            noise_vec = torch.zeros_like(actor_obs[0])
            noise_scales = self.cfg.noise.noise_scales
            #TODO
            noise_vec[:3] = noise_scales.lin_vel * self.obs_scales.lin_vel
            noise_vec[3:6] = noise_scales.ang_vel * self.obs_scales.ang_vel
            noise_vec[6:9] = noise_scales.projected_gravity * self.obs_scales.projected_gravity
            noise_vec[9:12] = 0
            noise_vec[12 : 12 + self.num_actions] = noise_scales.joint_pos * self.obs_scales.joint_pos
            noise_vec[12 + self.num_actions : 12 + self.num_actions * 2] = (
                noise_scales.joint_vel * self.obs_scales.joint_vel
            )
            noise_vec[12 + self.num_actions * 2 : 12 + self.num_actions * 3] = 0.0
            noise_vec[12 + self.num_actions * 3 : 18 + self.num_actions * 3] = 0.0
            self.noise_scale_vec = noise_vec

        self._num_height_scan_rays = 0
        self._height_scan_grid_shape: tuple[int, int] | None = None
        height_scan = self._get_height_scan_obs()
        if height_scan is not None:
            self._num_height_scan_rays = int(height_scan.shape[1])
            res = float(self.cfg.scene.height_scanner.resolution)
            nx = int(round(self.cfg.scene.height_scanner.size[0] / res)) + 1
            ny = int(round(self.cfg.scene.height_scanner.size[1] / res)) + 1
            if nx * ny == self._num_height_scan_rays:
                self._height_scan_grid_shape = (nx, ny)

        self.actor_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.actor_obs_history_length, batch_size=self.num_envs, device=self.device
        )
        self.critic_obs_buffer = CircularBuffer(
            max_len=self.cfg.robot.critic_obs_history_length, batch_size=self.num_envs, device=self.device
        )

    def update_terrain_levels(self, env_ids):
        distance = torch.norm(self.robot.data.root_pos_w[env_ids, :2] - self.scene.env_origins[env_ids, :2], dim=1)
        move_up = distance > self.scene.terrain.cfg.terrain_generator.size[0] / 2
        move_down = (
            distance < torch.norm(self.command_generator.command[env_ids, :2], dim=1) * self.max_episode_length_s * 0.5
        )
        move_down *= ~move_up
        self.scene.terrain.update_env_origins(env_ids, move_up, move_down)
        extras = {}
        extras["Curriculum/terrain_levels"] = torch.mean(self.scene.terrain.terrain_levels.float())
        return extras

    def get_observations(self):
        actor_obs, critic_obs = self.compute_observations()
        self.extras["observations"] = {"critic": critic_obs}
        return actor_obs, self.extras

    def get_amp_obs_for_expert_trans(self):
        """Gets amp obs from policy"""
        root_pos_w = self.robot.data.root_link_pos_w
        root_quat_w = self.robot.data.root_link_quat_w
        root_quat_inv = quat_conjugate(root_quat_w)
        # Torso orientation (roll, pitch) in base/world convention from root quaternion (wxyz).
        qw, qx, qy, qz = root_quat_w[:, 0], root_quat_w[:, 1], root_quat_w[:, 2], root_quat_w[:, 3]
        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        torso_roll = torch.atan2(sinr_cosp, cosr_cosp).unsqueeze(-1)
        sinp = 2.0 * (qw * qy - qz * qx)
        torso_pitch = torch.asin(torch.clamp(sinp, -1.0, 1.0)).unsqueeze(-1)
        torso_rp = torch.cat([torso_roll, torso_pitch], dim=-1)
        torso_ang_vel_xy = self.robot.data.root_ang_vel_b[:, :2]

        def _body_pos_in_base(body_id: int) -> torch.Tensor:
            body_pos_rel_w = self.robot.data.body_pos_w[:, body_id, :] - root_pos_w
            return quat_apply(root_quat_inv, body_pos_rel_w)

        left_foot_pos = _body_pos_in_base(self.feet_body_ids[0])
        right_foot_pos = _body_pos_in_base(self.feet_body_ids[1])
        left_knee_pos = _body_pos_in_base(self.knee_body_ids[0])
        right_knee_pos = _body_pos_in_base(self.knee_body_ids[1])

        if getattr(self.cfg.robot, "amp_leg_only", False):
            self.left_leg_dof_pos = self.robot.data.joint_pos[:, self.left_leg_ids]
            self.right_leg_dof_pos = self.robot.data.joint_pos[:, self.right_leg_ids]
            self.left_leg_dof_vel = self.robot.data.joint_vel[:, self.left_leg_ids]
            self.right_leg_dof_vel = self.robot.data.joint_vel[:, self.right_leg_ids]
            return torch.cat(
                (
                    self.right_leg_dof_pos,
                    self.left_leg_dof_pos,
                    torso_rp,
                    self.right_leg_dof_vel,
                    self.left_leg_dof_vel,
                    torso_ang_vel_xy,
                    left_foot_pos,
                    right_foot_pos,
                    left_knee_pos,
                    right_knee_pos,
                ),
                dim=-1,
            )

        if self.head_body_ids:
            head_pos = _body_pos_in_base(self.head_body_ids[0])
        else:
            head_pos = torch.zeros(self.num_envs, 3, device=self.device)

        #TODO
        self.left_leg_dof_pos = self.robot.data.joint_pos[:, self.left_leg_ids]
        self.right_leg_dof_pos = self.robot.data.joint_pos[:, self.right_leg_ids]
        self.left_leg_dof_vel = self.robot.data.joint_vel[:, self.left_leg_ids]
        self.right_leg_dof_vel = self.robot.data.joint_vel[:, self.right_leg_ids]

        self.waist_dof_pos = self.robot.data.joint_pos[:, self.waist_ids]
        self.waist_dof_vel = self.robot.data.joint_vel[:, self.waist_ids]

        self.left_arm_dof_pos = self.robot.data.joint_pos[:, self.left_arm_ids]
        self.right_arm_dof_pos = self.robot.data.joint_pos[:, self.right_arm_ids]
        self.left_arm_dof_vel = self.robot.data.joint_vel[:, self.left_arm_ids]
        self.right_arm_dof_vel = self.robot.data.joint_vel[:, self.right_arm_ids]

        left_hand_pos = _body_pos_in_base(self.hand_body_ids[0])
        right_hand_pos = _body_pos_in_base(self.hand_body_ids[1])
        left_elbow_pos = _body_pos_in_base(self.elbow_body_ids[0])
        right_elbow_pos = _body_pos_in_base(self.elbow_body_ids[1])

        # NOTE: head joints are intentionally excluded from the AMP observation.
        # The source motion has no real head motion (head_dof == 0), so including it
        # would only give the discriminator a trivial shortcut. The head end-effector
        # position (head_pos) is still kept below.
        amp_parts = [
            self.right_arm_dof_pos,
            self.left_arm_dof_pos,
            self.right_leg_dof_pos,
            self.left_leg_dof_pos,
            self.waist_dof_pos,
            torso_rp,
        ]
        amp_parts.extend(
            [
                self.right_arm_dof_vel,
                self.left_arm_dof_vel,
                self.right_leg_dof_vel,
                self.left_leg_dof_vel,
                self.waist_dof_vel,
                torso_ang_vel_xy,
            ]
        )

        # End-effector positions: use explicit cfg list when set; otherwise use the Z1 9-element order.
        if self._amp_ee_body_ids:
            ee_parts = [_body_pos_in_base(bid) for bid in self._amp_ee_body_ids]
        else:
            ee_parts = [
                left_hand_pos,
                right_hand_pos,
                left_foot_pos,
                right_foot_pos,
                left_elbow_pos,
                right_elbow_pos,
                left_knee_pos,
                right_knee_pos,
                head_pos,
            ]
        amp_parts.extend(ee_parts)
        return torch.cat(tuple(amp_parts), dim=-1)

    @staticmethod
    def seed(seed: int = -1) -> int:
        try:
            import omni.replicator.core as rep  # type: ignore

            rep.set_global_seed(seed)
        except ModuleNotFoundError:
            pass
        return torch_utils.set_seed(seed)

    def _init_joint_obs_delay_buffers(self) -> None:
        """Joint obs delay ring buffer; see docs/JOINT_OBS_DELAY.md."""
        joint_delay_cfg = getattr(self.cfg.domain_rand, "joint_obs_delay", None)
        self._joint_obs_delay_enabled = bool(joint_delay_cfg is not None and joint_delay_cfg.enable)
        if not self._joint_obs_delay_enabled:
            return

        delay_ms_lo, delay_ms_hi = joint_delay_cfg.delay_ms_range
        self._joint_obs_delay_ms_range = (float(delay_ms_lo), float(delay_ms_hi))
        max_delay_steps = int(math.ceil(self._joint_obs_delay_ms_range[1] / 1000.0 / self.step_dt)) + 3
        self._joint_obs_ring_len = max(8, max_delay_steps)

        n = self.num_actions
        L = self._joint_obs_ring_len
        self._joint_obs_pos_ring = torch.zeros(self.num_envs, L, n, device=self.device)
        self._joint_obs_vel_ring = torch.zeros(self.num_envs, L, n, device=self.device)
        self._joint_obs_delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._joint_obs_tick = 0

        env_ids = torch.arange(self.num_envs, device=self.device)
        self._sample_joint_obs_delay_steps(env_ids)
        self._prime_joint_obs_delay_buffer(env_ids)

    def _joint_pos_vel_rel(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_rel = (
            self.robot.data.joint_pos[:, self.urdf_joint_ids]
            - self.robot.data.default_joint_pos[:, self.urdf_joint_ids]
        )
        vel_rel = (
            self.robot.data.joint_vel[:, self.urdf_joint_ids]
            - self.robot.data.default_joint_vel[:, self.urdf_joint_ids]
        )
        return pos_rel, vel_rel

    def _sample_joint_obs_delay_steps(self, env_ids: torch.Tensor) -> None:
        if not getattr(self, "_joint_obs_delay_enabled", False) or env_ids.numel() == 0:
            return
        lo_ms, hi_ms = self._joint_obs_delay_ms_range
        delay_ms = torch.empty(len(env_ids), device=self.device).uniform_(lo_ms, hi_ms)
        delay_steps_f = delay_ms / (self.step_dt * 1000.0)
        int_part = torch.floor(delay_steps_f).long()
        frac = delay_steps_f - int_part.float()
        extra = (torch.rand_like(frac) < frac).long()
        d = int_part + extra
        d = torch.clamp(d, 0, self._joint_obs_ring_len - 1)
        self._joint_obs_delay_steps[env_ids] = d

    def _prime_joint_obs_delay_buffer(self, env_ids: torch.Tensor) -> None:
        if not getattr(self, "_joint_obs_delay_enabled", False) or env_ids.numel() == 0:
            return
        pos_rel, vel_rel = self._joint_pos_vel_rel()
        self._joint_obs_pos_ring[env_ids] = pos_rel[env_ids].unsqueeze(1).expand(-1, self._joint_obs_ring_len, -1)
        self._joint_obs_vel_ring[env_ids] = vel_rel[env_ids].unsqueeze(1).expand(-1, self._joint_obs_ring_len, -1)

    def _record_joint_obs_ring_if_enabled(self) -> None:
        if not getattr(self, "_joint_obs_delay_enabled", False):
            return
        pos_rel, vel_rel = self._joint_pos_vel_rel()
        slot = self._joint_obs_tick % self._joint_obs_ring_len
        self._joint_obs_pos_ring[:, slot, :] = pos_rel
        self._joint_obs_vel_ring[:, slot, :] = vel_rel
        self._joint_obs_tick += 1

    def _get_delayed_joint_pos_vel_rel(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos_rel, vel_rel = self._joint_pos_vel_rel()
        if not getattr(self, "_joint_obs_delay_enabled", False):
            return pos_rel, vel_rel

        t = self._joint_obs_tick
        if t == 0:
            return pos_rel, vel_rel

        t_minus_1 = t - 1
        eff = torch.minimum(self._joint_obs_delay_steps, torch.full_like(self._joint_obs_delay_steps, t_minus_1))
        slot = (t_minus_1 - eff) % self._joint_obs_ring_len
        env_ids = torch.arange(self.num_envs, device=self.device)
        delayed_pos = self._joint_obs_pos_ring[env_ids, slot]
        delayed_vel = self._joint_obs_vel_ring[env_ids, slot]
        return delayed_pos, delayed_vel

    def _init_specialized_command_masks(self) -> None:
        """Allocate persistent, mutually exclusive command-specialization groups."""
        n = self.num_envs
        device = self.device
        self._cmd_standing_mask = torch.zeros(n, dtype=torch.bool, device=device)
        self._cmd_turn_in_place_mask = torch.zeros(n, dtype=torch.bool, device=device)
        self._cmd_lateral_mask = torch.zeros(n, dtype=torch.bool, device=device)
        if n == 0:
            return

        lateral_ratio = float(getattr(self.cfg.commands, "rel_lateral_envs", 0.0))
        if lateral_ratio <= 0.0:
            turn_count = min(max(int(round(n * float(getattr(self.cfg.commands, "rel_turn_in_place_envs", 0.0)))), 0), n)
            if turn_count:
                self._cmd_turn_in_place_mask[torch.randperm(n, device=device)[:turn_count]] = True
            return

        ratios = (
            float(self.cfg.commands.rel_standing_envs),
            float(getattr(self.cfg.commands, "rel_turn_in_place_envs", 0.0)),
            lateral_ratio,
        )
        if any(ratio < 0.0 for ratio in ratios) or sum(ratios) > 1.0:
            raise ValueError(f"Specialized command ratios must be non-negative and sum to <= 1, got {ratios}.")
        counts = [int(round(n * ratio)) for ratio in ratios]
        if sum(counts) > n:
            raise ValueError(f"Specialized command counts exceed num_envs: {counts} for {n} environments.")
        env_ids = torch.randperm(n, device=device)
        standing_end = counts[0]
        turning_end = standing_end + counts[1]
        lateral_end = turning_end + counts[2]
        self._cmd_standing_mask[env_ids[:standing_end]] = True
        self._cmd_turn_in_place_mask[env_ids[standing_end:turning_end]] = True
        self._cmd_lateral_mask[env_ids[turning_end:lateral_end]] = True

    def _apply_specialized_command_masks(self) -> None:
        """Enforce stationary, turning, and lateral command-specialization constraints."""
        cmd = self.command_generator.command
        standing_mask = getattr(self, "_cmd_standing_mask", None)
        if standing_mask is not None and standing_mask.any():
            cmd[standing_mask, :] = 0.0
        turn_mask = getattr(self, "_cmd_turn_in_place_mask", None)
        if turn_mask is not None and turn_mask.any():
            cmd[turn_mask, 0] = 0.0
            cmd[turn_mask, 1] = 0.0
        lateral_mask = getattr(self, "_cmd_lateral_mask", None)
        if lateral_mask is not None and lateral_mask.any():
            cmd[lateral_mask, 0] = 0.0
            cmd[lateral_mask, 2] = 0.0

    def _calculate_gait_para(self) -> None:
        """
        Update gait phase parameters based on simulation time and offset.
        """
        t = self.episode_length_buf * self.step_dt / self.gait_cycle
        self.gait_phase[:, 0] = (t + self.phase_offset[:, 0]) % 1.0
        self.gait_phase[:, 1] = (t + self.phase_offset[:, 1]) % 1.0

        # For very low-speed commands, enforce full support phase (no swing phase).
        cmd_threshold = getattr(self.cfg.gait, "low_speed_threshold", 0.1)
        cmd_mag = torch.norm(self.command_generator.command[:, :2], dim=1) + torch.abs(
            self.command_generator.command[:, 2]
        )
        low_speed_mask = cmd_mag < cmd_threshold

        self.phase_ratio[:, 0] = self.cfg.gait.gait_air_ratio_l
        self.phase_ratio[:, 1] = self.cfg.gait.gait_air_ratio_r
        self.phase_ratio[low_speed_mask, :] = 0.0
        self.gait_phase[low_speed_mask, :] = 0.0

