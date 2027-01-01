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

"""Arm drivers for remote teleoperation: the real SO-101 follower and a dry-run simulator."""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101Follower, SOFollowerRobotConfig

from .config import ALL_JOINT_NAMES, RemoteTeleopConfig

logger = logging.getLogger(__name__)


class ArmDriver(Protocol):
    """Hardware interface used by the remote teleoperation session.

    Joint dictionaries exchanged through ``read_joints_deg`` and ``send_joints_deg`` are keyed by the
    bare names in ``ALL_JOINT_NAMES``. Observation and feature dictionaries use LeRobot's
    ``"<joint>.pos"`` keys.
    """

    def connect(self) -> None:
        """Connect to the arm and its cameras."""
        ...

    def disconnect(self) -> None:
        """Release the arm and its cameras."""
        ...

    @property
    def is_connected(self) -> bool:
        """Whether the driver is connected."""
        ...

    @property
    def camera_names(self) -> list[str]:
        """Names of the configured cameras."""
        ...

    def read_joints_deg(self) -> dict[str, float]:
        """Read measured joint positions (degrees, gripper in 0-100)."""
        ...

    def read_frames(self) -> dict[str, np.ndarray]:
        """Read the latest RGB ``uint8`` frame of every camera."""
        ...

    def read_observation(self) -> dict[str, Any]:
        """Read joint positions and camera frames as a LeRobot observation."""
        ...

    def send_joints_deg(self, targets_deg: dict[str, float]) -> dict[str, float]:
        """Command joint targets and return the targets actually sent."""
        ...

    def set_torque(self, enabled: bool) -> None:
        """Enable or disable motor torque."""
        ...

    @property
    def torque_enabled(self) -> bool:
        """Whether motor torque is enabled."""
        ...

    @property
    def action_features(self) -> dict[str, type]:
        """LeRobot action features of the arm."""
        ...

    @property
    def observation_features(self) -> dict[str, type | tuple[int, ...]]:
        """LeRobot observation features of the arm and cameras."""
        ...

    @property
    def robot_type(self) -> str:
        """Robot type recorded in dataset metadata."""
        ...


def _finite_targets(targets_deg: dict[str, float]) -> dict[str, float]:
    """Keep only the targets that name a known joint and hold a finite value."""
    return {
        name: float(value)
        for name, value in targets_deg.items()
        if name in ALL_JOINT_NAMES and math.isfinite(value)
    }


class SO101ArmDriver:
    """Driver for a physical SO-101 follower arm with OpenCV cameras."""

    def __init__(self, config: RemoteTeleopConfig) -> None:
        """Build the follower robot without touching the hardware.

        Args:
            config: Remote teleoperation settings.
        """
        cameras: dict[str, Any] = {}
        for name, source in (("top_view", config.top_cam), ("wrist", config.wrist_cam)):
            if not source:
                continue
            cameras[name] = OpenCVCameraConfig(
                index_or_path=int(source) if source.isdigit() else Path(source),
                fps=config.cam_fps,
                width=config.cam_width,
                height=config.cam_height,
            )
        self._robot = SO101Follower(
            SOFollowerRobotConfig(
                port=config.robot_port,
                id=config.robot_id,
                use_degrees=True,
                max_relative_target=config.safety.max_relative_target_deg,
                disable_torque_on_disconnect=False,
                cameras=cameras,
            )
        )
        self._torque_enabled = True

    def connect(self) -> None:
        """Connect the arm, calibrating only when no calibration file exists."""
        has_calibration = bool(self._robot.calibration)
        bus = self._robot.bus
        orig_enable_torque = getattr(bus, "enable_torque", None)
        synced_before_enable = False

        def _sync_then_enable(*args: Any, **kwargs: Any) -> Any:
            nonlocal synced_before_enable
            if not synced_before_enable:
                synced_before_enable = True
                try:
                    self._hold_present_position()
                except Exception:
                    logger.exception("Could not sync Goal_Position before enabling torque")
            assert orig_enable_torque is not None
            return orig_enable_torque(*args, **kwargs)

        if callable(orig_enable_torque):
            bus.enable_torque = _sync_then_enable
        try:
            self._robot.connect(calibrate=not has_calibration)
            if has_calibration and not self._robot.is_calibrated:
                logger.warning(
                    "Motor calibration differs from %s. Joint angles may be offset; run "
                    "`lerobot-calibrate` for this arm before relying on joint limits.",
                    self._robot.calibration_fpath,
                )
            # Keep Goal_Position matched to Present_Position if torque was already enabled.
            self._hold_present_position()
        except Exception:
            self.disconnect()
            raise
        finally:
            if callable(orig_enable_torque):
                bus.enable_torque = orig_enable_torque
        self._torque_enabled = True

    def disconnect(self) -> None:
        """Disconnect the arm and cameras, leaving motor torque as it is."""
        try:
            if self._robot.is_connected:
                self._robot.disconnect()
                return
        except Exception:
            logger.exception("Failed to disconnect the SO-101 follower cleanly")
        # A partial connection or a dead camera: close whatever is still open.
        if self._robot.bus.is_connected:
            try:
                self._robot.bus.disconnect(False)
            except Exception:
                logger.exception("Failed to disconnect the motor bus cleanly")
        for name, camera in self._robot.cameras.items():
            if camera.is_connected:
                try:
                    camera.disconnect()
                except Exception:
                    logger.exception("Failed to disconnect camera %s cleanly", name)

    @property
    def is_connected(self) -> bool:
        """Whether the motor bus is connected."""
        return bool(self._robot.bus.is_connected)

    @property
    def camera_names(self) -> list[str]:
        """Names of the configured cameras."""
        return list(self._robot.cameras)

    def _read_present(self) -> dict[str, float]:
        """Read present motor positions keyed by joint name."""
        values = self._robot.bus.sync_read("Present_Position", num_retry=self._robot.config.num_read_retries)
        return {name: float(value) for name, value in values.items()}

    def _hold_present_position(self) -> None:
        """Set every motor's goal to where it currently is."""
        self._robot.bus.sync_write("Goal_Position", self._read_present())

    def read_joints_deg(self) -> dict[str, float]:
        """Read measured joint positions (degrees, gripper in 0-100)."""
        return self._read_present()

    def read_frames(self) -> dict[str, np.ndarray]:
        """Read the latest RGB frame of every camera without touching the motor bus."""
        return {name: camera.read_latest() for name, camera in self._robot.cameras.items()}

    def read_observation(self) -> dict[str, Any]:
        """Read joint positions and camera frames as a LeRobot observation."""
        joints = {f"{name}.pos": value for name, value in self.read_joints_deg().items()}
        return {**joints, **self.read_frames()}

    def send_joints_deg(self, targets_deg: dict[str, float]) -> dict[str, float]:
        """Command joint targets.

        Args:
            targets_deg: Targets keyed by joint name. Non-finite values are dropped.

        Returns:
            The targets actually sent after the driver's relative-motion clamp, or the measured
            positions when torque is disabled.
        """
        if not self._torque_enabled:
            return self.read_joints_deg()
        action = {f"{name}.pos": value for name, value in _finite_targets(targets_deg).items()}
        if not action:
            return {}
        sent = self._robot.send_action(action)
        return {key.removesuffix(".pos"): float(value) for key, value in sent.items()}

    def set_torque(self, enabled: bool) -> None:
        """Enable or disable motor torque.

        Enabling first moves each goal to the present position so that a stale goal cannot make the
        arm jump.

        Args:
            enabled: Whether torque should be on.
        """
        if enabled:
            self._hold_present_position()
            self._robot.bus.enable_torque()
        else:
            self._robot.bus.disable_torque()
        self._torque_enabled = enabled

    @property
    def torque_enabled(self) -> bool:
        """Whether motor torque is enabled."""
        return self._torque_enabled

    @property
    def action_features(self) -> dict[str, type]:
        """LeRobot action features of the arm."""
        return dict(self._robot.action_features)

    @property
    def observation_features(self) -> dict[str, type | tuple[int, ...]]:
        """LeRobot observation features of the arm and cameras."""
        return dict(self._robot.observation_features)

    @property
    def robot_type(self) -> str:
        """Robot type recorded in dataset metadata."""
        return str(self._robot.name)


class DryRunArmDriver:
    """In-memory SO-101 stand-in that renders synthetic camera feeds."""

    def __init__(self, config: RemoteTeleopConfig) -> None:
        """Start the simulated arm at the home pose.

        Args:
            config: Remote teleoperation settings.
        """
        self._width = config.stream_width
        self._height = config.stream_height
        self._max_step = config.safety.max_relative_target_deg
        self._camera_names = [
            name for name, source in (("top_view", config.top_cam), ("wrist", config.wrist_cam)) if source
        ]
        self._joints = dict(zip(ALL_JOINT_NAMES, config.safety.home_joints_deg, strict=True))
        self._lock = threading.Lock()
        self._connected = False
        self._torque_enabled = True
        self._hud_label = "dry run"

    def connect(self) -> None:
        """Mark the simulator as connected."""
        self._connected = True

    def disconnect(self) -> None:
        """Mark the simulator as disconnected."""
        self._connected = False

    @property
    def is_connected(self) -> bool:
        """Whether the simulator is connected."""
        return self._connected

    @property
    def camera_names(self) -> list[str]:
        """Names of the simulated cameras."""
        return list(self._camera_names)

    def set_hud_label(self, label: str) -> None:
        """Set the status text drawn on the synthetic frames.

        Args:
            label: Short status text, such as the control mode.
        """
        self._hud_label = label

    def read_joints_deg(self) -> dict[str, float]:
        """Read the simulated joint positions."""
        with self._lock:
            return dict(self._joints)

    def send_joints_deg(self, targets_deg: dict[str, float]) -> dict[str, float]:
        """Move the simulated joints toward their targets.

        Args:
            targets_deg: Targets keyed by joint name.

        Returns:
            The resulting joint positions. Targets are ignored while torque is disabled.
        """
        with self._lock:
            if self._torque_enabled:
                for name, target in _finite_targets(targets_deg).items():
                    current = self._joints[name]
                    step = min(max(target - current, -self._max_step), self._max_step)
                    self._joints[name] = current + step
            return dict(self._joints)

    def set_torque(self, enabled: bool) -> None:
        """Enable or disable simulated torque.

        Args:
            enabled: Whether torque should be on.
        """
        self._torque_enabled = enabled

    @property
    def torque_enabled(self) -> bool:
        """Whether simulated torque is enabled."""
        return self._torque_enabled

    @property
    def action_features(self) -> dict[str, type]:
        """LeRobot action features of the arm."""
        return {f"{name}.pos": float for name in ALL_JOINT_NAMES}

    @property
    def observation_features(self) -> dict[str, type | tuple[int, ...]]:
        """LeRobot observation features of the arm and cameras."""
        features: dict[str, type | tuple[int, ...]] = dict(self.action_features)
        for name in self._camera_names:
            features[name] = (self._height, self._width, 3)
        return features

    @property
    def robot_type(self) -> str:
        """Robot type recorded in dataset metadata."""
        return str(SO101Follower.name)

    def read_frames(self) -> dict[str, np.ndarray]:
        """Render the current pose from every simulated camera."""
        joints = self.read_joints_deg()
        renderers = {"top_view": self._render_top, "wrist": self._render_wrist}
        return {name: renderers[name](joints) for name in self._camera_names}

    def read_observation(self) -> dict[str, Any]:
        """Read joint positions and synthetic frames as a LeRobot observation."""
        joints = {f"{name}.pos": value for name, value in self.read_joints_deg().items()}
        return {**joints, **self.read_frames()}

    def _canvas(self, title: str) -> np.ndarray:
        """Create a gridded RGB canvas with a title and timestamp."""
        frame: np.ndarray = np.full((self._height, self._width, 3), (18, 22, 30), dtype=np.uint8)
        for x in range(0, self._width, 40):
            cv2.line(frame, (x, 0), (x, self._height), (34, 40, 52), 1)
        for y in range(0, self._height, 40):
            cv2.line(frame, (0, y), (self._width, y), (34, 40, 52), 1)
        stamp = time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"
        self._text(frame, f"{title}  {stamp}", (10, 22), 0.55)
        self._text(frame, self._hud_label, (10, self._height - 12), 0.5)
        return frame

    @staticmethod
    def _text(frame: np.ndarray, text: str, origin: tuple[int, int], scale: float) -> None:
        """Draw anti-aliased HUD text."""
        cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (220, 228, 240), 1, cv2.LINE_AA)

    def _render_top(self, joints: dict[str, float]) -> np.ndarray:
        """Draw a top-down kinematic sketch: forward is up, the robot's left is left."""
        frame = self._canvas("TOP VIEW (sim)")
        pan = math.radians(joints["shoulder_pan"])
        lift = math.radians(joints["shoulder_lift"])
        elbow = lift + math.radians(joints["elbow_flex"])
        wrist = elbow + math.radians(joints["wrist_flex"])
        radii = [0.0, 0.03]
        radii.append(radii[-1] + 0.116 * math.sin(lift))
        radii.append(radii[-1] + 0.135 * math.cos(elbow))
        radii.append(radii[-1] + 0.16 * math.cos(wrist))

        base = (self._width // 2, int(self._height * 0.82))
        scale = self._height * 1.6
        points = [
            (int(base[0] + r * math.sin(pan) * scale), int(base[1] - r * math.cos(pan) * scale))
            for r in radii
        ]
        colors = [(120, 130, 150), (80, 170, 255), (90, 220, 160), (255, 190, 80)]
        for start, end, color in zip(points[:-1], points[1:], colors, strict=True):
            cv2.line(frame, start, end, color, 8, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 7, (235, 240, 250), -1, cv2.LINE_AA)
        cv2.circle(frame, base, 22, (120, 130, 150), 2, cv2.LINE_AA)

        for row, name in enumerate(ALL_JOINT_NAMES):
            self._text(frame, f"{name:<14}{joints[name]:7.1f}", (10, 48 + 18 * row), 0.42)
        return frame

    def _render_wrist(self, joints: dict[str, float]) -> np.ndarray:
        """Draw gripper jaws that open with the gripper joint and rotate with wrist roll."""
        frame = self._canvas("WRIST (sim)")
        center = np.array([self._width / 2, self._height / 2])
        roll = math.radians(joints["wrist_roll"])
        across = np.array([math.cos(roll), math.sin(roll)])
        along = np.array([-math.sin(roll), math.cos(roll)])
        half_gap = (0.04 + 0.18 * min(max(joints["gripper"], 0.0), 100.0) / 100.0) * self._height
        for side in (-1.0, 1.0):
            tip = center + side * half_gap * across + 0.08 * self._height * along
            root = center + side * half_gap * across + 0.42 * self._height * along
            cv2.line(frame, tuple(map(int, root)), tuple(map(int, tip)), (255, 190, 80), 16, cv2.LINE_AA)
        cx, cy = map(int, center)
        cv2.line(frame, (cx - 16, cy), (cx + 16, cy), (235, 240, 250), 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - 16), (cx, cy + 16), (235, 240, 250), 1, cv2.LINE_AA)
        self._text(frame, f"gripper {joints['gripper']:5.1f}%", (10, 48), 0.5)
        return frame
