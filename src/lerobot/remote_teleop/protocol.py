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

"""Shared protocol models and session interface for remote mobile SO-101 teleop."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from .config import ALL_JOINT_NAMES


def _clamp_finite(value: Any, lo: float, hi: float, default: float = 0.0) -> float:
    """Coerce ``value`` to a finite float clamped to ``[lo, hi]``."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    if num < lo:
        return lo
    if num > hi:
        return hi
    return num


class ControlMode(StrEnum):
    """High-level control mode of the remote teleoperation session."""

    IDLE = "idle"
    TELEOP_EE = "teleop_ee"
    TELEOP_JOINTS = "teleop_joints"
    POLICY = "policy"
    HOMING = "homing"
    ESTOP_HOLD = "estop_hold"
    TORQUE_OFF = "torque_off"


@dataclass
class TeleopEECommand:
    """Normalized end-effector velocity and gripper command from the mobile client.

    Attributes:
        active: True while the user actively holds a joystick/button dead-man input.
        vx: Normalized forward/backward linear velocity in ``[-1.0, 1.0]``.
        vy: Normalized left/right linear velocity in ``[-1.0, 1.0]``.
        vz: Normalized up/down linear velocity in ``[-1.0, 1.0]``.
        pitch_vel: Normalized wrist pitch rate in ``[-1.0, 1.0]``.
        roll_vel: Normalized wrist roll rate in ``[-1.0, 1.0]``.
        gripper_vel: Normalized gripper open/close velocity in ``[-1.0, 1.0]``.
        gripper_target: Optional absolute gripper target in ``[0.0, 100.0]``.
        speed_scale: Motion speed multiplier clamped to ``[0.1, 2.0]``.
        client_ts_ms: Optional client timestamp in milliseconds for latency diagnostics.
    """

    active: bool = False
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    pitch_vel: float = 0.0
    roll_vel: float = 0.0
    gripper_vel: float = 0.0
    gripper_target: float | None = None
    speed_scale: float = 1.0
    client_ts_ms: float | None = None

    def __post_init__(self) -> None:
        """Clamp and sanitize normalized velocity, gripper, and timing fields."""
        self.active = bool(self.active)
        self.vx = _clamp_finite(self.vx, -1.0, 1.0)
        self.vy = _clamp_finite(self.vy, -1.0, 1.0)
        self.vz = _clamp_finite(self.vz, -1.0, 1.0)
        self.pitch_vel = _clamp_finite(self.pitch_vel, -1.0, 1.0)
        self.roll_vel = _clamp_finite(self.roll_vel, -1.0, 1.0)
        self.gripper_vel = _clamp_finite(self.gripper_vel, -1.0, 1.0)
        if self.gripper_target is not None:
            self.gripper_target = _clamp_finite(self.gripper_target, 0.0, 100.0, default=50.0)
        self.speed_scale = _clamp_finite(self.speed_scale, 0.1, 2.0, default=1.0)
        if self.client_ts_ms is not None:
            coerced = _clamp_finite(self.client_ts_ms, 0.0, float("inf"), default=-1.0)
            self.client_ts_ms = None if coerced < 0.0 else coerced

    def has_motion(self) -> bool:
        """Return True if any linear, wrist, or gripper velocity is non-zero."""
        return any(
            abs(v) > 1e-4
            for v in (self.vx, self.vy, self.vz, self.pitch_vel, self.roll_vel, self.gripper_vel)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the command to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TeleopEECommand:
        """Deserialize and validate a command dictionary."""
        return cls(
            active=bool(data.get("active", False)),
            vx=data.get("vx", 0.0),
            vy=data.get("vy", 0.0),
            vz=data.get("vz", 0.0),
            pitch_vel=data.get("pitch_vel", 0.0),
            roll_vel=data.get("roll_vel", 0.0),
            gripper_vel=data.get("gripper_vel", 0.0),
            gripper_target=data.get("gripper_target"),
            speed_scale=data.get("speed_scale", 1.0),
            client_ts_ms=data.get("client_ts_ms"),
        )


@dataclass
class TeleopJointsCommand:
    """Direct joint-space target command from the mobile client's joints tab.

    Attributes:
        active: True while the user actively drags a joint slider.
        targets_deg: Mapping of joint name (from ``ALL_JOINT_NAMES``) to target degrees (or 0-100 gripper).
        client_ts_ms: Optional client timestamp in milliseconds for latency diagnostics.
    """

    active: bool = False
    targets_deg: dict[str, float] = field(default_factory=dict)
    client_ts_ms: float | None = None

    def __post_init__(self) -> None:
        """Filter unknown or non-finite joint targets and sanitize timing fields."""
        self.active = bool(self.active)
        cleaned: dict[str, float] = {}
        allowed = set(ALL_JOINT_NAMES)
        for name, val in self.targets_deg.items():
            if name not in allowed:
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(num):
                cleaned[name] = num
        self.targets_deg = cleaned
        if self.client_ts_ms is not None:
            coerced = _clamp_finite(self.client_ts_ms, 0.0, float("inf"), default=-1.0)
            self.client_ts_ms = None if coerced < 0.0 else coerced

    def to_dict(self) -> dict[str, Any]:
        """Serialize the command to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TeleopJointsCommand:
        """Deserialize and validate a joint command dictionary."""
        raw_targets = data.get("targets_deg")
        targets = raw_targets if isinstance(raw_targets, dict) else {}
        return cls(
            active=bool(data.get("active", False)),
            targets_deg=targets,
            client_ts_ms=data.get("client_ts_ms"),
        )


@dataclass
class RecorderStatus:
    """Status snapshot of the local LeRobot dataset recorder.

    Attributes:
        recording: True while frames are actively appended to the current episode buffer.
        busy: True while an episode is encoding or finalizing in the background.
        pushing: True while pushing the dataset to Hugging Face Hub.
        repo_id: Configured dataset repository ID.
        task: Task label for the current or next episode.
        episodes_saved: Number of completed episodes saved during this session.
        episode_frames: Number of frames buffered in the active episode.
        last_push_status: Human-readable status of the most recent Hub push attempt.
        last_error: Most recent recorder error message, or None.
    """

    recording: bool = False
    busy: bool = False
    pushing: bool = False
    repo_id: str = ""
    task: str = ""
    episodes_saved: int = 0
    episode_frames: int = 0
    last_push_status: str | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize recorder status to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecorderStatus:
        """Deserialize recorder status from a dictionary."""
        return cls(
            recording=bool(data.get("recording", False)),
            busy=bool(data.get("busy", False)),
            pushing=bool(data.get("pushing", False)),
            repo_id=str(data.get("repo_id", "")),
            task=str(data.get("task", "")),
            episodes_saved=int(data.get("episodes_saved", 0)),
            episode_frames=int(data.get("episode_frames", 0)),
            last_push_status=data.get("last_push_status"),
            last_error=data.get("last_error"),
        )


@dataclass
class PolicyStatus:
    """Status snapshot of the local/HF policy runner.

    Attributes:
        loaded: True when a policy checkpoint is ready for rollout.
        loading: True while a policy checkpoint loads in the background.
        running: True while the policy actively generates robot commands.
        policy_path: Local path or HF repo ID of the active or loading policy.
        policy_type: Policy architecture identifier (e.g. ``"act"``, ``"smolvla"``), or None.
        device: Torch device executing inference (e.g. ``"mps"``, ``"cpu"``), or None.
        task: Task prompt passed to the policy during rollout.
        steps_executed: Number of inference steps executed in the current or last rollout.
        takeover_occurred: True if manual teleop interrupted the most recent policy rollout.
        last_error: Most recent policy error message, or None.
    """

    loaded: bool = False
    loading: bool = False
    running: bool = False
    policy_path: str | None = None
    policy_type: str | None = None
    device: str | None = None
    task: str = ""
    steps_executed: int = 0
    takeover_occurred: bool = False
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy status to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicyStatus:
        """Deserialize policy status from a dictionary."""
        return cls(
            loaded=bool(data.get("loaded", False)),
            loading=bool(data.get("loading", False)),
            running=bool(data.get("running", False)),
            policy_path=data.get("policy_path"),
            policy_type=data.get("policy_type"),
            device=data.get("device"),
            task=str(data.get("task", "")),
            steps_executed=int(data.get("steps_executed", 0)),
            takeover_occurred=bool(data.get("takeover_occurred", False)),
            last_error=data.get("last_error"),
        )


@dataclass
class TelemetrySnapshot:
    """Periodic telemetry state pushed to connected clients over WebSocket and REST.

    Attributes:
        mode: Active ``ControlMode``.
        dry_run: True if running against the simulated arm driver.
        connected: True if the robot driver is connected.
        torque_enabled: True if motor torque is currently enabled.
        estop_active: True when E-STOP pose hold is engaged.
        watchdog_tripped: True if the most recent teleop command timed out.
        control_hz: Measured control loop frequency (Hz).
        lease_holder: Client ID holding the single-operator control lease, or None.
        cameras: Available camera stream names.
        joints_deg: Measured joint positions keyed by ``ALL_JOINT_NAMES``.
        ee_pose: Current end-effector pose ``[x, y, z, roll_deg, pitch_deg, yaw_deg]``.
        ik_warning: Most recent IK / workspace warning message, or None.
        using_fallback_ik: True if using the simplified fallback kinematics model.
        recorder: Nested ``RecorderStatus``.
        policy: Nested ``PolicyStatus``.
        server_ts_ms: Server wall-clock timestamp in milliseconds.
        last_error: Most recent session-level error message, or None.
    """

    mode: ControlMode = ControlMode.IDLE
    dry_run: bool = False
    connected: bool = False
    torque_enabled: bool = True
    estop_active: bool = False
    watchdog_tripped: bool = False
    control_hz: float = 0.0
    lease_holder: str | None = None
    cameras: list[str] = field(default_factory=list)
    joints_deg: dict[str, float] = field(default_factory=dict)
    ee_pose: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    ik_warning: str | None = None
    using_fallback_ik: bool = False
    recorder: RecorderStatus = field(default_factory=RecorderStatus)
    policy: PolicyStatus = field(default_factory=PolicyStatus)
    server_ts_ms: float = 0.0
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry to a JSON-compatible dictionary."""
        return {
            "mode": self.mode.value,
            "dry_run": self.dry_run,
            "connected": self.connected,
            "torque_enabled": self.torque_enabled,
            "estop_active": self.estop_active,
            "watchdog_tripped": self.watchdog_tripped,
            "control_hz": round(self.control_hz, 2),
            "lease_holder": self.lease_holder,
            "cameras": list(self.cameras),
            "joints_deg": {k: round(float(v), 3) for k, v in self.joints_deg.items()},
            "ee_pose": [round(float(v), 4) for v in self.ee_pose],
            "ik_warning": self.ik_warning,
            "using_fallback_ik": self.using_fallback_ik,
            "recorder": self.recorder.to_dict(),
            "policy": self.policy.to_dict(),
            "server_ts_ms": self.server_ts_ms,
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TelemetrySnapshot:
        """Deserialize telemetry from a dictionary."""
        raw_mode = data.get("mode", ControlMode.IDLE.value)
        mode = raw_mode if isinstance(raw_mode, ControlMode) else ControlMode(str(raw_mode))
        raw_rec = data.get("recorder")
        raw_pol = data.get("policy")
        return cls(
            mode=mode,
            dry_run=bool(data.get("dry_run", False)),
            connected=bool(data.get("connected", False)),
            torque_enabled=bool(data.get("torque_enabled", True)),
            estop_active=bool(data.get("estop_active", False)),
            watchdog_tripped=bool(data.get("watchdog_tripped", False)),
            control_hz=float(data.get("control_hz", 0.0)),
            lease_holder=data.get("lease_holder"),
            cameras=list(data.get("cameras", [])),
            joints_deg={str(k): float(v) for k, v in dict(data.get("joints_deg", {})).items()},
            ee_pose=[float(v) for v in data.get("ee_pose", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])],
            ik_warning=data.get("ik_warning"),
            using_fallback_ik=bool(data.get("using_fallback_ik", False)),
            recorder=RecorderStatus.from_dict(raw_rec) if isinstance(raw_rec, dict) else RecorderStatus(),
            policy=PolicyStatus.from_dict(raw_pol) if isinstance(raw_pol, dict) else PolicyStatus(),
            server_ts_ms=float(data.get("server_ts_ms", 0.0)),
            last_error=data.get("last_error"),
        )


class SessionController(Protocol):
    """Contract between the FastAPI web layer and the SO-101 control session."""

    def start(self) -> None:
        """Connect hardware (or simulator) and start the control loop thread."""
        ...

    def stop(self) -> None:
        """Stop the control loop, finalize any open dataset, and disconnect cleanly."""
        ...

    def get_status(self) -> TelemetrySnapshot:
        """Return a thread-safe snapshot of current session telemetry."""
        ...

    def get_latest_jpeg(self, cam_name: str) -> bytes | None:
        """Return the latest encoded JPEG frame for ``cam_name``, or None."""
        ...

    def list_cameras(self) -> list[str]:
        """Return names of all available camera streams."""
        ...

    def acquire_lease(self, client_id: str, force: bool = False) -> tuple[bool, str | None]:
        """Attempt to acquire the single-operator control lease.

        Returns:
            Tuple ``(acquired, current_lease_holder)``.
        """
        ...

    def release_lease(self, client_id: str) -> None:
        """Release the control lease if held by ``client_id``."""
        ...

    def has_lease(self, client_id: str) -> bool:
        """Return True if ``client_id`` currently holds the control lease."""
        ...

    def submit_ee_command(self, client_id: str, cmd: TeleopEECommand) -> bool:
        """Submit an end-effector teleop command. Returns True if accepted."""
        ...

    def submit_joints_command(self, client_id: str, cmd: TeleopJointsCommand) -> bool:
        """Submit a joint-space teleop command. Returns True if accepted."""
        ...

    def on_client_disconnect(self, client_id: str) -> None:
        """Zero active teleop commands and release lease if ``client_id`` held it."""
        ...

    def trigger_estop(self, client_id: str | None = None) -> TelemetrySnapshot:
        """Engage E-STOP pose hold regardless of lease ownership (keeps torque ON)."""
        ...

    def clear_estop(self, client_id: str) -> tuple[bool, str]:
        """Clear E-STOP hold if ``client_id`` holds the lease."""
        ...

    def set_torque(self, client_id: str, enabled: bool, confirmed: bool = False) -> tuple[bool, str]:
        """Enable or disable motor torque; disabling requires ``confirmed=True``."""
        ...

    def go_home(self, client_id: str) -> tuple[bool, str]:
        """Smoothly interpolate the arm to the configured home pose."""
        ...

    def record_start(
        self, client_id: str, task: str | None = None, repo_id: str | None = None
    ) -> tuple[bool, str]:
        """Start recording a new joint-space dataset episode."""
        ...

    def record_save(self, client_id: str) -> tuple[bool, str]:
        """Stop and save the active episode buffer to disk."""
        ...

    def record_discard(self, client_id: str) -> tuple[bool, str]:
        """Stop and discard the active episode buffer."""
        ...

    def record_push_to_hub(self, client_id: str) -> tuple[bool, str]:
        """Finalize and push the local dataset to Hugging Face Hub in the background."""
        ...

    def policy_load(self, client_id: str, policy_path: str) -> tuple[bool, str]:
        """Load a local checkpoint or HF Hub policy in the background."""
        ...

    def policy_start(self, client_id: str, task: str | None = None) -> tuple[bool, str]:
        """Start executing the loaded policy on the arm."""
        ...

    def policy_stop(self, client_id: str) -> tuple[bool, str]:
        """Stop executing the policy and return to idle pose hold."""
        ...
