# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-effector and joint-space motion control for the SO-101 arm.

The end-effector orientation is expressed as roll, pitch, and yaw of a tool frame whose x axis is the
gripper approach direction: roll turns about that axis, positive pitch tips the gripper down, and yaw
turns it to the left. This keeps the angles well defined for a forward-reaching gripper.
"""

from __future__ import annotations

import logging
import math
from typing import Protocol

import numpy as np

from lerobot.model import RobotKinematics
from lerobot.utils.import_utils import _placo_available

from .config import (
    ALL_JOINT_NAMES,
    ARM_JOINT_NAMES,
    RemoteTeleopConfig,
    SafetyConfig,
    resolve_urdf_path,
)
from .protocol import TeleopEECommand

logger = logging.getLogger(__name__)

# Forward position of the shoulder pan axis in the base frame.
_PAN_AXIS_X_M = 0.0388
# Orientation error beyond which further rotation input is ignored, so the target cannot wind up.
_MAX_ORIENTATION_LAG_DEG = 15.0
# Maps the URDF gripper frame (approach along z) onto the tool frame (approach along x).
_TOOL_OFFSET = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


def _wrap_deg(angle: float) -> float:
    """Wrap an angle to ``[-180, 180)``."""
    return (angle + 180.0) % 360.0 - 180.0


def _rotation(rpy_deg: np.ndarray) -> np.ndarray:
    """Build ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    roll, pitch, yaw = np.radians(rpy_deg)
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll),
        math.sin(roll),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(yaw),
        math.sin(yaw),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _rpy_from_rotation(matrix: np.ndarray, yaw_hint_deg: float) -> np.ndarray:
    """Recover roll, pitch, and yaw, choosing the solution whose yaw is nearest ``yaw_hint_deg``."""
    sin_pitch = float(np.clip(-matrix[2, 0], -1.0, 1.0))
    if abs(sin_pitch) > 0.99999:
        # Gimbal lock: only a combination of roll and yaw is defined, so take yaw from the hint.
        sign = math.copysign(1.0, sin_pitch)
        roll = math.degrees(math.atan2(sign * matrix[0, 1], matrix[1, 1])) + sign * yaw_hint_deg
        return np.array([_wrap_deg(roll), 90.0 * sign, yaw_hint_deg])
    pitch = math.degrees(math.asin(sin_pitch))
    roll = math.degrees(math.atan2(matrix[2, 1], matrix[2, 2]))
    yaw = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    if abs(_wrap_deg(yaw - yaw_hint_deg)) > 90.0:
        roll, pitch, yaw = _wrap_deg(roll + 180.0), _wrap_deg(180.0 - pitch), _wrap_deg(yaw + 180.0)
    return np.array([roll, pitch, yaw])


def _rotation_error_deg(first_rpy: np.ndarray, second_rpy: np.ndarray) -> float:
    """Angle of the rotation separating two orientations."""
    relative = _rotation(first_rpy).T @ _rotation(second_rpy)
    return math.degrees(math.acos(float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))))


class _Kinematics(Protocol):
    """Forward and inverse kinematics over the five arm joints."""

    def fk(self, arm_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return tool position and roll/pitch/yaw."""
        ...

    def ik(self, arm_deg: np.ndarray, position: np.ndarray, rpy_deg: np.ndarray) -> np.ndarray:
        """Return arm joints that reach a tool pose, starting from ``arm_deg``."""
        ...


class _PlacoKinematics:
    """URDF-based kinematics backed by ``RobotKinematics``."""

    def __init__(self, urdf_path: str) -> None:
        self._solver = RobotKinematics(urdf_path, "gripper_frame_link", list(ARM_JOINT_NAMES))

    def fk(self, arm_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        transform = self._solver.forward_kinematics(arm_deg)
        rpy = _rpy_from_rotation(transform[:3, :3] @ _TOOL_OFFSET.T, -float(arm_deg[0]))
        return np.array(transform[:3, 3], dtype=float), rpy

    def ik(self, arm_deg: np.ndarray, position: np.ndarray, rpy_deg: np.ndarray) -> np.ndarray:
        desired = np.eye(4)
        desired[:3, :3] = _rotation(rpy_deg) @ _TOOL_OFFSET
        desired[:3, 3] = position
        solution = self._solver.inverse_kinematics(
            arm_deg, desired, position_weight=1.0, orientation_weight=0.05, max_iters=12
        )
        return np.asarray(solution, dtype=float)[: len(ARM_JOINT_NAMES)]


class _FallbackKinematics:
    """Closed-form pan plus three-link planar model roughly matching the SO-101."""

    SHOULDER_OFFSET_M = 0.03
    BASE_HEIGHT_M = 0.117
    UPPER_ARM_M = 0.116
    FOREARM_M = 0.135
    HAND_M = 0.16

    def __init__(self, safety: SafetyConfig) -> None:
        self._safety = safety

    def fk(self, arm_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pan, lift, elbow, wrist, wrist_roll = (float(v) for v in arm_deg)
        a = math.radians(lift)
        b = math.radians(lift + elbow)
        pitch = lift + elbow + wrist
        p = math.radians(pitch)
        radius = (
            self.SHOULDER_OFFSET_M
            + self.UPPER_ARM_M * math.sin(a)
            + self.FOREARM_M * math.cos(b)
            + self.HAND_M * math.cos(p)
        )
        z = (
            self.BASE_HEIGHT_M
            + self.UPPER_ARM_M * math.cos(a)
            - self.FOREARM_M * math.sin(b)
            - self.HAND_M * math.sin(p)
        )
        bearing = math.radians(-pan)
        position = np.array(
            [_PAN_AXIS_X_M + radius * math.cos(bearing), radius * math.sin(bearing), z], dtype=float
        )
        return position, np.array([-wrist_roll, pitch, -pan])

    def ik(self, arm_deg: np.ndarray, position: np.ndarray, rpy_deg: np.ndarray) -> np.ndarray:
        roll, pitch = float(rpy_deg[0]), float(rpy_deg[1])
        dx, y, z = float(position[0]) - _PAN_AXIS_X_M, float(position[1]), float(position[2])
        pan = -math.degrees(math.atan2(y, dx))
        p = math.radians(pitch)
        # Wrist joint position in the shoulder's vertical plane.
        reach = math.hypot(dx, y) - self.SHOULDER_OFFSET_M - self.HAND_M * math.cos(p)
        height = z - self.BASE_HEIGHT_M + self.HAND_M * math.sin(p)
        cos_bend = (reach**2 + height**2 - self.UPPER_ARM_M**2 - self.FOREARM_M**2) / (
            2.0 * self.UPPER_ARM_M * self.FOREARM_M
        )
        bend = math.acos(min(max(cos_bend, -1.0), 1.0))

        count = len(ARM_JOINT_NAMES)
        lower = np.minimum(np.array(self._safety.joint_min_deg[:count]), arm_deg)
        upper = np.maximum(np.array(self._safety.joint_max_deg[:count]), arm_deg)
        candidates = []
        # Either elbow branch may be the only one inside the joint limits.
        for signed_bend in (bend, -bend):
            upper_angle = math.atan2(height, reach) + math.atan2(
                self.FOREARM_M * math.sin(signed_bend),
                self.UPPER_ARM_M + self.FOREARM_M * math.cos(signed_bend),
            )
            lift = _wrap_deg(90.0 - math.degrees(upper_angle))
            elbow = _wrap_deg(math.degrees(signed_bend) - 90.0)
            joints = np.array([pan, lift, elbow, _wrap_deg(pitch - lift - elbow), -roll])
            clipped = np.clip(joints, lower, upper)
            residual = float(np.linalg.norm(self.fk(clipped)[0] - position))
            distance = float(np.max(np.abs(clipped - arm_deg)))
            # Among solutions that reach the target, prefer the nearest; otherwise the most accurate.
            reaches = residual <= self._safety.ik_residual_tol_m
            candidates.append(((not reaches, distance if reaches else residual), joints))
        return min(candidates, key=lambda candidate: candidate[0])[1]


class EEController:
    """Turn end-effector velocity commands and joint targets into safe joint targets."""

    def __init__(self, config: RemoteTeleopConfig, use_fallback: bool = False) -> None:
        """Load URDF kinematics, falling back to a simplified model when unavailable.

        Args:
            config: Remote teleoperation settings.
            use_fallback: Skip the URDF and use the simplified model.
        """
        self.safety = config.safety
        self._kinematics: _Kinematics = _FallbackKinematics(config.safety)
        self.using_fallback_ik = True
        urdf_path = None if use_fallback else resolve_urdf_path(config.urdf_path)
        if urdf_path is not None and _placo_available:
            try:
                self._kinematics = _PlacoKinematics(str(urdf_path))
                self.using_fallback_ik = False
            except Exception:
                logger.exception("Could not load %s; using the fallback kinematic model", urdf_path)
        elif not use_fallback:
            logger.warning("SO-101 URDF or placo unavailable; using the fallback kinematic model")
        self._position = np.zeros(3)
        self._rpy = np.zeros(3)
        self._synced = False
        self.gripper_pos = float(config.safety.home_joints_deg[-1])

    @staticmethod
    def _arm_vector(joints_deg: dict[str, float]) -> np.ndarray:
        """Order the arm joints as the kinematics expect them."""
        return np.array([joints_deg[name] for name in ARM_JOINT_NAMES], dtype=float)

    def _pose(self) -> list[float]:
        """Latched target as ``[x, y, z, roll, pitch, yaw]``."""
        return [float(v) for v in (*self._position, *self._rpy)]

    def forward_kinematics(self, joints_deg: dict[str, float]) -> list[float]:
        """Compute the tool pose for a joint configuration.

        Args:
            joints_deg: Joint positions keyed by name.

        Returns:
            ``[x, y, z, roll_deg, pitch_deg, yaw_deg]``.
        """
        position, rpy = self._kinematics.fk(self._arm_vector(joints_deg))
        return [float(v) for v in (*position, *rpy)]

    def sync_from_joints(self, joints_deg: dict[str, float]) -> list[float]:
        """Latch the target to the pose of ``joints_deg`` so the next command starts without a jump.

        Args:
            joints_deg: Joint positions keyed by name.

        Returns:
            The latched pose ``[x, y, z, roll_deg, pitch_deg, yaw_deg]``.
        """
        self._position, self._rpy = self._kinematics.fk(self._arm_vector(joints_deg))
        self.gripper_pos = float(joints_deg["gripper"])
        self._synced = True
        return self._pose()

    def _joint_bounds(self, current: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Joint limits, widened so a joint already outside them can only move back inward."""
        lower = np.minimum(np.array(self.safety.joint_min_deg[:count]), current)
        upper = np.maximum(np.array(self.safety.joint_max_deg[:count]), current)
        return lower, upper

    def _step_gripper(self, current: float, cmd: TeleopEECommand, dt_s: float) -> float:
        """Advance the gripper from ``current`` without winding up past a blocked target."""
        self.gripper_pos = current
        max_step = self.safety.gripper_speed_pct_s * dt_s
        if cmd.gripper_target is not None:
            self.gripper_pos += min(max(cmd.gripper_target - self.gripper_pos, -max_step), max_step)
        elif abs(cmd.gripper_vel) > 1e-4:
            self.gripper_pos += cmd.gripper_vel * cmd.speed_scale * max_step
        else:
            return current
        lower, upper = self.safety.joint_min_deg[-1], self.safety.joint_max_deg[-1]
        self.gripper_pos = min(max(self.gripper_pos, lower), upper)
        return self.gripper_pos

    def step_ee(
        self, current_joints_deg: dict[str, float], cmd: TeleopEECommand, dt_s: float
    ) -> tuple[dict[str, float], list[float], bool, str | None]:
        """Integrate one end-effector velocity command.

        Args:
            current_joints_deg: Joint positions to move from, normally the last commanded ones.
            cmd: Normalized velocity command.
            dt_s: Duration of this control step in seconds.

        Returns:
            Tuple ``(targets_deg, ee_pose, rejected, warning)``. ``rejected`` is True when the arm
            motion could not be solved accurately enough; the arm then holds while the gripper may move.
        """
        if not self._synced:
            self.sync_from_joints(current_joints_deg)
        targets = {name: float(current_joints_deg[name]) for name in ALL_JOINT_NAMES}
        if not cmd.active:
            return targets, self._pose(), False, None
        targets["gripper"] = self._step_gripper(targets["gripper"], cmd, dt_s)

        linear = np.array([cmd.vx, cmd.vy, cmd.vz])
        angular = np.array([cmd.roll_vel, cmd.pitch_vel])
        if not np.any(np.abs(linear) > 1e-4) and not np.any(np.abs(angular) > 1e-4):
            return targets, self._pose(), False, None

        warning = None
        scale = cmd.speed_scale * dt_s
        desired = self._position + linear * self.safety.max_ee_lin_speed_m_s * scale
        lower = np.minimum(np.array(self.safety.workspace_min_m), self._position)
        upper = np.maximum(np.array(self.safety.workspace_max_m), self._position)
        position = np.clip(desired, lower, upper)
        if not np.allclose(position, desired):
            warning = "Workspace limit reached"

        rpy = self._rpy.copy()
        rpy[:2] += angular * self.safety.max_ee_rot_speed_deg_s * scale
        # A 5-DoF arm cannot choose its heading, so let the target yaw follow the pan bearing.
        old_bearing = math.atan2(self._position[1], self._position[0] - _PAN_AXIS_X_M)
        new_bearing = math.atan2(position[1], position[0] - _PAN_AXIS_X_M)
        rpy[2] = _wrap_deg(rpy[2] + math.degrees(new_bearing - old_bearing))

        current = self._arm_vector(current_joints_deg)
        try:
            solution = self._kinematics.ik(current, position, rpy)
            if not bool(np.all(np.isfinite(solution))):
                return targets, self._pose(), True, "IK returned non-finite joint values"
            solution = np.clip(solution, *self._joint_bounds(current, len(ARM_JOINT_NAMES)))
            reached_position, reached_rpy = self._kinematics.fk(solution)
        except Exception as error:
            logger.warning("IK solve failed: %s", error)
            return targets, self._pose(), True, f"IK solve failed: {error}"
        residual = float(np.linalg.norm(reached_position - position))
        if not math.isfinite(residual) or residual > self.safety.ik_residual_tol_m:
            return targets, self._pose(), True, f"IK residual {residual:.3f}m exceeds limit"

        orientation_error = _rotation_error_deg(rpy, reached_rpy)
        _, current_rpy = self._kinematics.fk(current)
        if (
            np.any(np.abs(angular) > 1e-4)
            and orientation_error > _MAX_ORIENTATION_LAG_DEG
            and orientation_error > _rotation_error_deg(self._rpy, current_rpy)
        ):
            rpy[:2] = self._rpy[:2]
            warning = "Wrist orientation limit reached"

        delta = solution - current
        largest = float(np.max(np.abs(delta)))
        max_step = self.safety.max_joint_speed_deg_s * dt_s
        # Scale all joints together so rate limiting preserves the direction of travel.
        fraction = min(1.0, max_step / largest) if largest > 0 else 1.0
        for name, value in zip(ARM_JOINT_NAMES, current + fraction * delta, strict=True):
            targets[name] = float(value)
        self._position = self._position + fraction * (position - self._position)
        self._rpy = self._rpy + fraction * np.array([_wrap_deg(v) for v in rpy - self._rpy])
        return targets, self._pose(), False, warning

    def step_joints(
        self, current_joints_deg: dict[str, float], targets_deg: dict[str, float], dt_s: float
    ) -> dict[str, float]:
        """Move toward joint targets within joint limits and the joint speed limit.

        Args:
            current_joints_deg: Joint positions to move from.
            targets_deg: Desired positions; joints left out hold their position.
            dt_s: Duration of this control step in seconds.

        Returns:
            Joint targets for this step.
        """
        current = np.array([current_joints_deg[name] for name in ALL_JOINT_NAMES], dtype=float)
        desired = np.array(
            [targets_deg.get(name, current_joints_deg[name]) for name in ALL_JOINT_NAMES], dtype=float
        )
        desired = np.where(np.isfinite(desired), desired, current)
        desired = np.clip(desired, *self._joint_bounds(current, len(ALL_JOINT_NAMES)))
        max_step = self.safety.max_joint_speed_deg_s * dt_s
        stepped = current + np.clip(desired - current, -max_step, max_step)
        return {name: float(value) for name, value in zip(ALL_JOINT_NAMES, stepped, strict=True)}
