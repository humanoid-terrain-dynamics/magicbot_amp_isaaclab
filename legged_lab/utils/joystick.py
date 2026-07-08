# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pygame-based gamepad input: low-level `Joystick` + env-bound `Gamepad` for velocity commands."""

from enum import IntEnum, unique

import pygame
import torch
from isaaclab.devices.device_base import DeviceBase

from legged_lab.envs.base.base_env import BaseEnv


@unique
class JoystickButton(IntEnum):
    """Typical SDL2 / Xbox-style button indices (may differ per device)."""

    A = 0
    B = 1
    X = 2
    Y = 3
    L1 = 4
    R1 = 5
    SELECT = 6
    START = 7
    L3 = 8
    R3 = 9
    HOME = 10
    UP = 11
    DOWN = 12
    LEFT = 13
    RIGHT = 14


class Joystick:
    """Poll pygame joystick state; call `update()` once per simulation frame."""

    def __init__(self, device_index: int = 0):
        pygame.init()
        pygame.joystick.init()
        count = pygame.joystick.get_count()
        if count == 0:
            raise RuntimeError("No joystick connected (pygame.joystick.get_count() == 0).")
        self._joystick = pygame.joystick.Joystick(device_index)
        self._joystick.init()
        self.button_count = self._joystick.get_numbuttons()
        self.axis_count = self._joystick.get_numaxes()
        self.hat_count = self._joystick.get_numhats()
        self.button_states = [False] * self.button_count
        self.button_just_pressed = [False] * self.button_count
        self.button_released = [False] * self.button_count
        self._prev_button_states = [False] * self.button_count
        self.axis_states = [0.0] * self.axis_count
        self.hat_states = [(0, 0)] * self.hat_count

    def update(self) -> None:
        pygame.event.pump()
        self.button_just_pressed = [False] * self.button_count
        self.button_released = [False] * self.button_count
        for i in range(self.button_count):
            current = self._joystick.get_button(i) == 1
            if current and not self._prev_button_states[i]:
                self.button_just_pressed[i] = True
            if self._prev_button_states[i] and not current:
                self.button_released[i] = True
            self._prev_button_states[i] = current
            self.button_states[i] = current
        for i in range(self.axis_count):
            self.axis_states[i] = float(self._joystick.get_axis(i))
        for i in range(self.hat_count):
            self.hat_states[i] = self._joystick.get_hat(i)

    def is_button_pressed(self, button_id: int) -> bool:
        if 0 <= button_id < self.button_count:
            return self.button_states[button_id]
        return False

    def is_button_just_pressed(self, button_id: int) -> bool:
        if 0 <= button_id < self.button_count:
            return self.button_just_pressed[button_id]
        return False

    def is_button_released(self, button_id: int) -> bool:
        if 0 <= button_id < self.button_count:
            return self.button_released[button_id]
        return False

    def get_axis_value(self, axis_id: int) -> float:
        if 0 <= axis_id < self.axis_count:
            return self.axis_states[axis_id]
        return 0.0

    def get_hat_direction(self, hat_id: int = 0) -> tuple[int, int]:
        if 0 <= hat_id < self.hat_count:
            return self.hat_states[hat_id]
        return (0, 0)


# Stick ∈ [-1, 1] (after deadzone) scales to these fixed command ranges (not from env cfg).
_GAMEPAD_LIN_VEL_X = (-0.5, 0.6)
_GAMEPAD_LIN_VEL_Y = (-1.0, 1.0)
_GAMEPAD_ANG_VEL_Z = (-1.37, 1.37)


def _apply_deadzone(value: float, deadzone: float) -> float:
    if abs(value) < deadzone:
        return 0.0
    # rescale so edge is still ±1 after deadzone
    sign = 1.0 if value > 0 else -1.0
    mag = (abs(value) - deadzone) / (1.0 - deadzone)
    return sign * min(1.0, mag)


def _map_stick_x_to_lin_vel_x(stick_x: float, vel_min: float, vel_max: float) -> float:
    """Map left-stick X ∈ [-1, 1] to forward/backward speed with neutral at zero.

    Convention (typical Xbox left stick): stick left (negative) = forward, right = backward.
    Previous linear map ``vel_min + (1-stick)/2 * (vel_max-vel_min)`` put neutral at the midpoint
  (~1.5 m/s when vel_min=-1, vel_max=4), which made the robot keep accelerating at rest.
    """
    if stick_x <= 0.0:
        return -stick_x * vel_max
    return -stick_x * abs(vel_min)


class Gamepad(DeviceBase):
    """Map left stick to (vx, vy) and right stick X to yaw rate; same command for all envs.

    Output is clamped to fixed ranges (not from ``env.cfg.commands.ranges``): lin_x in [-1, 4] m/s,
    lin_y ±1 m/s, ang_z ±1.37 rad/s.
    """

    def __init__(
        self,
        env: BaseEnv,
        *,
        device_index: int = 0,
        axis_left_x: int = 1,
        axis_left_y: int = 0,
        axis_yaw: int = 3,
        deadzone: float = 0.12,
    ):
        self.env = env
        self._deadzone = deadzone
        self._axis_left_x = axis_left_x
        self._axis_left_y = axis_left_y
        self._axis_yaw = axis_yaw
        self._js = Joystick(device_index=device_index)
        self._last_print = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        pass

    def add_callback(self, key: str, func) -> None:
        pass

    def advance(self) -> None:
        self._js.update()
        lx = _apply_deadzone(self._js.get_axis_value(self._axis_left_x), self._deadzone)
        ly = _apply_deadzone(self._js.get_axis_value(self._axis_left_y), self._deadzone)
        wz_axis = _apply_deadzone(self._js.get_axis_value(self._axis_yaw), self._deadzone)

        rx0, rx1 = _GAMEPAD_LIN_VEL_X
        ry0, ry1 = _GAMEPAD_LIN_VEL_Y
        rz0, rz1 = _GAMEPAD_ANG_VEL_Z
        vx = _map_stick_x_to_lin_vel_x(lx, rx0, rx1)
        vy = ly * -1.0
        wz = -wz_axis * rz1

        command = self.env.command_generator.command
        if self._js.is_button_just_pressed(int(JoystickButton.SELECT)):
            vx = vy = wz = 0.0
        if self._js.is_button_just_pressed(int(JoystickButton.START)):
            self.env.episode_length_buf = torch.ones_like(self.env.episode_length_buf) * 1e6

        command[:, 0] = torch.clamp(torch.full_like(command[:, 0], vx), min=rx0, max=rx1)
        command[:, 1] = torch.clamp(torch.full_like(command[:, 1], vy), min=ry0, max=ry1)
        command[:, 2] = torch.clamp(torch.full_like(command[:, 2], wz), min=rz0, max=rz1)

        c0 = float(command[0, 0].item())
        c1 = float(command[0, 1].item())
        c2 = float(command[0, 2].item())
        if (
            abs(c0 - self._last_print[0]) > 0.02
            or abs(c1 - self._last_print[1]) > 0.02
            or abs(c2 - self._last_print[2]) > 0.02
        ):
            self._last_print = (c0, c1, c2)
            print(f"[Gamepad] cmd=(vx={c0:+.2f}, vy={-c1:+.2f}, wz={-c2:+.2f})")

    def __str__(self) -> str:
        return f"Gamepad velocity command for {self.__class__.__name__}\n"


# Backwards compatibility
JoyStick = Joystick

if __name__ == "__main__":
    js = Joystick()
    while True:
        js.update()
        if js.is_button_pressed(int(JoystickButton.SELECT)):
            print(" SELECT (held)")
        if js.is_button_released(int(JoystickButton.START)):
            print(" START released")
