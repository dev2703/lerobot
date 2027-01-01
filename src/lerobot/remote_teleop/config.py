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

"""Configuration dataclasses and helpers for remote mobile SO-101 teleoperation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_JOINT_NAMES: tuple[str, ...] = (*ARM_JOINT_NAMES, "gripper")

DEFAULT_URDF_CANDIDATES: tuple[str, ...] = (
    "examples/phone_to_so100/SO101/so101_new_calib.urdf",
    "experiments/claude_ik/SO101/so101_new_calib.urdf",
)


@dataclass
class SafetyConfig:
    """Motion, watchdog, workspace, and joint safety limits for remote teleop.

    Attributes:
        watchdog_timeout_s: Seconds without an active command before holding pose.
        max_relative_target_deg: Per-command joint delta cap passed to the follower driver.
        max_joint_speed_deg_s: Maximum commanded joint angular rate in degrees per second.
        max_ee_lin_speed_m_s: Maximum end-effector linear speed in meters per second.
        max_ee_rot_speed_deg_s: Maximum wrist pitch/roll angular rate in degrees per second.
        gripper_speed_pct_s: Maximum gripper speed in percent per second.
        workspace_min_m: Lower XYZ workspace box bound in the robot base frame (meters).
        workspace_max_m: Upper XYZ workspace box bound in the robot base frame (meters).
        ik_residual_tol_m: Maximum tolerated IK position residual (meters).
        joint_min_deg: Lower joint limits ordered as ``ALL_JOINT_NAMES`` (degrees / 0-100 gripper).
        joint_max_deg: Upper joint limits ordered as ``ALL_JOINT_NAMES`` (degrees / 0-100 gripper).
        home_joints_deg: Home target joints ordered as ``ALL_JOINT_NAMES`` (degrees / 0-100 gripper).
        homing_duration_s: Interpolation duration when moving to the home pose (seconds).
    """

    watchdog_timeout_s: float = 0.35
    max_relative_target_deg: float = 12.0
    max_joint_speed_deg_s: float = 60.0
    max_ee_lin_speed_m_s: float = 0.18
    max_ee_rot_speed_deg_s: float = 75.0
    gripper_speed_pct_s: float = 60.0
    workspace_min_m: tuple[float, float, float] = (0.06, -0.30, -0.05)
    workspace_max_m: tuple[float, float, float] = (0.42, 0.30, 0.35)
    ik_residual_tol_m: float = 0.025
    joint_min_deg: tuple[float, float, float, float, float, float] = (
        -110.0,
        -110.0,
        -105.0,
        -100.0,
        -150.0,
        0.0,
    )
    joint_max_deg: tuple[float, float, float, float, float, float] = (
        110.0,
        100.0,
        105.0,
        110.0,
        150.0,
        100.0,
    )
    home_joints_deg: tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        50.0,
    )
    homing_duration_s: float = 2.5


@dataclass
class RemoteTeleopConfig:
    """Top-level server, hardware, streaming, recording, and policy settings.

    Attributes:
        host: Network interface to bind the HTTP/WebSocket server to.
        http_port: TCP port for the web app, REST API, MJPEG streams, and WebSocket.
        pin: Optional access PIN required on HTTP/WS endpoints when set.
        dry_run: When True, use a simulated SO-101 arm and synthetic camera feeds.
        robot_port: Serial port path for the SO-101 follower arm.
        robot_id: Calibration identifier stored for the SO-101 follower arm.
        urdf_path: Optional explicit path to the SO-101 URDF file.
        top_cam: OpenCV camera index or path for the top view camera, or None to disable.
        wrist_cam: OpenCV camera index or path for the wrist camera, or None to disable.
        cam_width: Capture width in pixels for real cameras.
        cam_height: Capture height in pixels for real cameras.
        cam_fps: Capture frame rate for real cameras.
        stream_width: Encoded MJPEG frame width in pixels.
        stream_height: Encoded MJPEG frame height in pixels.
        stream_fps: Target MJPEG encoding and streaming frame rate.
        stream_jpeg_quality: JPEG compression quality (1-100) for MJPEG streams.
        control_hz: Frequency of the dedicated robot control loop (Hz).
        dataset_repo_id: Default LeRobot dataset repository ID for local recording.
        dataset_root: Optional root directory override for recorded datasets.
        default_task: Default task description stored with recorded episodes and policy rollouts.
        policy_path: Optional local checkpoint path or HF Hub repo ID to load at startup.
        policy_device: Optional Torch device override (e.g. ``"mps"``, ``"cuda"``, ``"cpu"``).
        safety: Motion, watchdog, workspace, and joint limit settings.
    """

    host: str = "0.0.0.0"  # nosec B104
    http_port: int = 8000
    pin: str | None = None
    dry_run: bool = False
    robot_port: str = "/dev/tty.usbmodem5A460814411"
    robot_id: str = "aligned_follower"
    urdf_path: str | None = None
    top_cam: str | None = "0"
    wrist_cam: str | None = "1"
    cam_width: int = 1280
    cam_height: int = 720
    cam_fps: int = 30
    stream_width: int = 640
    stream_height: int = 360
    stream_fps: float = 15.0
    stream_jpeg_quality: int = 65
    control_hz: float = 30.0
    dataset_repo_id: str = "local/so101_remote_teleop"
    dataset_root: str | None = None
    default_task: str = "teleop task"
    policy_path: str | None = None
    policy_device: str | None = None
    safety: SafetyConfig = field(default_factory=SafetyConfig)


def resolve_urdf_path(urdf_path: str | None) -> Path | None:
    """Resolve the SO-101 URDF path from an explicit value or known local defaults.

    Args:
        urdf_path: Explicit URDF file path, or None to check default locations.

    Returns:
        Resolved ``Path`` if an existing file is found, otherwise None.
    """
    if urdf_path is not None:
        explicit = Path(urdf_path).expanduser()
        return explicit if explicit.is_file() else None

    for candidate in DEFAULT_URDF_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return path.resolve()
    return None
