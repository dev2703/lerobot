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

"""The control session tying the arm, IK, recorder, and policy runner together.

Locking: ``_lock`` guards the session state and every access to the motor bus. Camera reads, dataset
writes, JPEG encoding, and policy inference all happen outside it so that E-STOP is never delayed.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import ALL_JOINT_NAMES, RemoteTeleopConfig
from .ik_controller import EEController
from .policy_runner import PolicyRunner
from .protocol import ControlMode, TelemetrySnapshot, TeleopEECommand, TeleopJointsCommand
from .recorder import EpisodeRecorder
from .robot_driver import ArmDriver, DryRunArmDriver, SO101ArmDriver

logger = logging.getLogger(__name__)

_TELEOP_MODES = (ControlMode.TELEOP_EE, ControlMode.TELEOP_JOINTS)
_LOCKED_MODES = (ControlMode.ESTOP_HOLD, ControlMode.TORQUE_OFF)
# Peak rate of smoothstep interpolation relative to its average rate.
_SMOOTHSTEP_PEAK = 1.5
_NO_LEASE = "Control lease required"


@dataclass
class _Homing:
    """An interpolation toward the home pose."""

    start: dict[str, float]
    duration_s: float
    elapsed_s: float = 0.0


class RemoteTeleopSession:
    """Single-operator SO-101 control session implementing ``SessionController``."""

    def __init__(
        self,
        config: RemoteTeleopConfig,
        driver: ArmDriver | None = None,
        policy_runner: PolicyRunner | None = None,
        recorder: EpisodeRecorder | None = None,
    ) -> None:
        """Assemble the session without touching the hardware.

        Args:
            config: Remote teleoperation settings.
            driver: Arm driver; defaults to the simulator when ``config.dry_run``, else the SO-101.
            policy_runner: Policy runner; defaults to a new one.
            recorder: Episode recorder; defaults to one matching the driver's features.
        """
        self.config = config
        self.safety = config.safety
        self.driver: ArmDriver = driver or (
            DryRunArmDriver(config) if config.dry_run else SO101ArmDriver(config)
        )
        self.ik_controller = EEController(config)
        self.policy_runner = policy_runner or PolicyRunner(config)
        self.recorder = recorder or EpisodeRecorder(
            config, self.driver.action_features, self.driver.observation_features, self.driver.robot_type
        )
        self._period = 1.0 / max(config.control_hz, 1.0)
        self._stream_period = 1.0 / max(config.stream_fps, 1.0)
        self._frame_stale_after_s = max(1.5, 5.0 * self._stream_period)
        self._lock = threading.RLock()
        self._jpeg_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frames_event = threading.Event()
        self._policy_event = threading.Event()
        self._threads: list[threading.Thread] = []
        self._connected = False

        self._mode = ControlMode.IDLE
        # Bumped on every mode change so that late policy results can be recognised and dropped.
        self._epoch = 0
        self._lease_holder: str | None = None
        self._estop_active = False
        self._watchdog_tripped = False
        self._last_active_cmd_s = 0.0
        self._ee_cmd: TeleopEECommand | None = None
        self._joint_targets: dict[str, float] = {}
        self._homing: _Homing | None = None
        self._measured: dict[str, float] = {}
        self._held: dict[str, float] = {}
        self._ik_warning: str | None = None
        self._last_error: str | None = None
        self._control_hz = 0.0
        self._last_tick_s: float | None = None
        self._last_stream_s = 0.0

        self._policy_request: tuple[dict[str, Any], int] | None = None
        self._policy_result: tuple[dict[str, float], int] | None = None
        self._policy_target: dict[str, float] | None = None
        self._policy_in_flight = False
        self._stream_frames: dict[str, np.ndarray] = {}
        self._jpegs: dict[str, tuple[bytes, float]] = {}
        self._camera_error_streak = 0

    def start(self) -> None:
        """Connect the arm and start the control, encoder, and policy threads."""
        with self._lock:
            if self._connected:
                return
            self.driver.connect()
            try:
                joints = self.driver.read_joints_deg()
                self._measured = joints
                self._held = dict(joints)
                if not self.driver.torque_enabled:
                    self._set_mode(ControlMode.TORQUE_OFF)
                else:
                    self.driver.send_joints_deg(joints)
                    self._set_mode(ControlMode.ESTOP_HOLD if self._estop_active else ControlMode.IDLE)
                self.ik_controller.sync_from_joints(joints)
            except Exception:
                self.driver.disconnect()
                raise
            self._connected = True
            self._stop_event.clear()
            self._policy_in_flight = False
            self._last_tick_s = None
        self._threads = [
            threading.Thread(target=self._control_loop, name="teleop-control", daemon=True),
            threading.Thread(target=self._encoder_loop, name="teleop-encoder", daemon=True),
            threading.Thread(target=self._policy_loop, name="teleop-policy", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        if self.config.policy_path:
            self.policy_runner.load_async(self.config.policy_path)

    def stop(self) -> None:
        """Stop the threads, finalize the dataset, and disconnect the arm."""
        with self._lock:
            if not self._connected:
                return
            self._connected = False
            if self._mode not in _LOCKED_MODES:
                self._set_mode(ControlMode.IDLE)
        self._stop_event.set()
        self._frames_event.set()
        self._policy_event.set()
        self.policy_runner.stop()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self._threads = []
        try:
            self.recorder.close()
        except Exception:
            logger.exception("Could not close the recorder")
        with self._lock:
            self.driver.disconnect()

    def _set_mode(self, mode: ControlMode) -> None:
        """Switch mode, discarding state belonging to the previous one. The caller holds ``_lock``."""
        if mode == self._mode:
            return
        self._mode = mode
        self._epoch += 1
        self._policy_request = None
        self._policy_result = None
        self._policy_target = None
        if mode != ControlMode.TELEOP_EE:
            self._ee_cmd = None
            self._ik_warning = None
        if mode != ControlMode.TELEOP_JOINTS:
            self._joint_targets = {}
        if mode != ControlMode.HOMING:
            self._homing = None

    def _halt_motion(self) -> None:
        """Hold position if the operator's teleop or homing motion is active."""
        if self._mode in (*_TELEOP_MODES, ControlMode.HOMING):
            self._set_mode(ControlMode.IDLE)

    def _read_joints_or_cached(self) -> dict[str, float]:
        """Read the measured joints, falling back to the last good reading."""
        try:
            self._measured = self.driver.read_joints_deg()
        except Exception as error:
            logger.exception("Could not read joint positions")
            self._last_error = f"Could not read joint positions: {error}"
        return dict(self._measured)

    def _control_loop(self) -> None:
        """Run ``_tick`` at ``config.control_hz``."""
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            try:
                self._tick(time.monotonic())
            except Exception as error:
                logger.exception("Control tick failed")
                with self._lock:
                    self._last_error = f"Control loop error: {error}"
            next_tick += self._period
            delay = next_tick - time.monotonic()
            if delay <= 0:
                next_tick = time.monotonic()
                delay = 0.001
            self._stop_event.wait(delay)

    def _tick(self, now: float) -> None:
        """Advance one control step, then publish frames to the recorder, policy, and encoder."""
        recording = self.recorder.get_status().recording
        stream_due = now - self._last_stream_s >= self._stream_period
        with self._lock:
            if not self._connected:
                return
            elapsed = self._period if self._last_tick_s is None else now - self._last_tick_s
            self._last_tick_s = now
            if elapsed > 0:
                rate = 1.0 / elapsed
                self._control_hz = rate if self._control_hz == 0 else 0.9 * self._control_hz + 0.1 * rate
            # Checked before any hardware access so that a failing bus cannot keep a command alive.
            if self._mode in _TELEOP_MODES and now - self._last_active_cmd_s > self.safety.watchdog_timeout_s:
                self._watchdog_tripped = True
                self._set_mode(ControlMode.IDLE)
            self._measured = self.driver.read_joints_deg()
            self._advance(min(max(elapsed, 0.0), 2.0 * self._period))
            measured = dict(self._measured)
            # With torque off the arm is moved by hand, so the demonstrated pose is the action.
            commanded = dict(self._held)
            want_policy = self._mode == ControlMode.POLICY and not self._policy_in_flight
            label = self._mode.value
        if not (recording or want_policy or stream_due):
            return

        set_label = getattr(self.driver, "set_hud_label", None)
        if set_label is not None:
            set_label(label)
        try:
            frames = self.driver.read_frames()
        except Exception as error:
            logger.warning("Could not read camera frames: %s", error)
            self._camera_error_streak += 1
            with self._lock:
                self._last_error = f"Camera error: {error}"
            if recording and self._camera_error_streak >= 15:
                self.recorder.stop_on_error(
                    f"Recording stopped after {self._camera_error_streak} consecutive camera errors: {error}"
                )
            return
        self._camera_error_streak = 0
        with self._lock:
            if self._last_error is not None and self._last_error.startswith(
                ("Camera error:", "Control loop error:")
            ):
                self._last_error = None
        if stream_due:
            self._last_stream_s = now
            self._stream_frames = frames
            self._frames_event.set()
        obs: dict[str, Any] = {f"{name}.pos": value for name, value in measured.items()}
        obs.update(frames)
        if recording:
            self.recorder.add_frame(obs, commanded)
        if want_policy:
            with self._lock:
                if self._mode == ControlMode.POLICY and not self._policy_in_flight:
                    self._policy_in_flight = True
                    self._policy_request = (obs, self._epoch)
                    self._policy_event.set()

    def _advance(self, dt_s: float) -> None:
        """Compute and send this step's joint targets. The caller holds ``_lock``."""
        if self._mode == ControlMode.TORQUE_OFF:
            self._held = dict(self._measured)
            return
        # Motion starts from the last commanded pose: servo lag and sag must not feed back into it.
        if self._mode == ControlMode.TELEOP_EE and self._ee_cmd is not None:
            self._held, _, _, self._ik_warning = self.ik_controller.step_ee(self._held, self._ee_cmd, dt_s)
        elif self._mode == ControlMode.TELEOP_JOINTS:
            self._held = self.ik_controller.step_joints(self._held, self._joint_targets, dt_s)
        elif self._mode == ControlMode.HOMING and self._homing is not None:
            self._advance_homing(dt_s)
        elif self._mode == ControlMode.POLICY:
            self._advance_policy(dt_s)
        # The driver may shorten a step (e.g. a blocked arm); keep the command it really sent.
        requested = dict(self._held)
        sent = self.driver.send_joints_deg(self._held)
        self._held.update(sent)
        if self._mode == ControlMode.TELEOP_EE and any(
            abs(sent[name] - requested[name]) > 1e-3
            for name in sent
            if name != "gripper" and name in requested
        ):
            self.ik_controller.sync_from_joints(self._held)

    def _advance_homing(self, dt_s: float) -> None:
        """Move one step along the homing interpolation."""
        assert self._homing is not None
        # Progress counts control steps, so a stalled loop cannot make the arm leap ahead.
        self._homing.elapsed_s += dt_s
        alpha = min(self._homing.elapsed_s / self._homing.duration_s, 1.0)
        blend = alpha * alpha * (3.0 - 2.0 * alpha)
        home = dict(zip(ALL_JOINT_NAMES, self.safety.home_joints_deg, strict=True))
        self._held = {
            name: start + blend * (home[name] - start) for name, start in self._homing.start.items()
        }
        if alpha >= 1.0:
            self.ik_controller.sync_from_joints(self._held)
            self._set_mode(ControlMode.IDLE)

    def _advance_policy(self, dt_s: float) -> None:
        """Move toward the latest policy action, or return to idle once the policy has stopped."""
        status = self.policy_runner.get_status()
        if not status.running:
            self._last_error = status.last_error
            self._set_mode(ControlMode.IDLE)
            return
        result, self._policy_result = self._policy_result, None
        if result is not None and result[1] == self._epoch:
            self._policy_target = result[0]
        # Stepping every tick lets a slow policy's target still be reached at the joint speed limit.
        if self._policy_target is not None:
            self._held = self.ik_controller.step_joints(self._held, self._policy_target, dt_s)

    def _policy_loop(self) -> None:
        """Run at most one inference at a time for the control loop."""
        while True:
            self._policy_event.wait()
            self._policy_event.clear()
            if self._stop_event.is_set():
                return
            with self._lock:
                request, self._policy_request = self._policy_request, None
                if request is None:
                    self._policy_in_flight = False
                    continue
            obs, epoch = request
            action = self.policy_runner.step(obs)
            with self._lock:
                self._policy_in_flight = False
                if action is not None and epoch == self._epoch:
                    self._policy_result = (action, epoch)

    def _encoder_loop(self) -> None:
        """JPEG-encode the newest frames whenever the control loop publishes them."""
        size = (self.config.stream_width, self.config.stream_height)
        params = [cv2.IMWRITE_JPEG_QUALITY, self.config.stream_jpeg_quality]
        while True:
            self._frames_event.wait()
            self._frames_event.clear()
            if self._stop_event.is_set():
                return
            for name, frame in self._stream_frames.items():
                try:
                    if (frame.shape[1], frame.shape[0]) != size:
                        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                    encoded, buffer = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), params)
                except cv2.error as error:
                    logger.warning("Could not encode the %s frame: %s", name, error)
                    continue
                if encoded:
                    with self._jpeg_lock:
                        self._jpegs[name] = (buffer.tobytes(), time.monotonic())

    def get_status(self) -> TelemetrySnapshot:
        """Return a thread-safe snapshot of current session telemetry."""
        recorder = self.recorder.get_status()
        policy = self.policy_runner.get_status()
        with self._lock:
            measured = dict(self._measured)
            ee_pose = self.ik_controller.forward_kinematics(measured) if measured else [0.0] * 6
            return TelemetrySnapshot(
                mode=self._mode,
                dry_run=self.config.dry_run,
                connected=self._connected,
                torque_enabled=self.driver.torque_enabled,
                estop_active=self._estop_active,
                watchdog_tripped=self._watchdog_tripped,
                control_hz=self._control_hz,
                lease_holder=self._lease_holder,
                cameras=self.driver.camera_names,
                joints_deg=measured,
                ee_pose=ee_pose,
                ik_warning=self._ik_warning,
                using_fallback_ik=self.ik_controller.using_fallback_ik,
                recorder=recorder,
                policy=policy,
                server_ts_ms=time.time() * 1000.0,
                last_error=self._last_error,
            )

    def get_latest_jpeg(self, cam_name: str) -> bytes | None:
        """Return the latest encoded JPEG frame for ``cam_name``, or None if missing or stale."""
        with self._jpeg_lock:
            entry = self._jpegs.get(cam_name)
        if entry is None:
            return None
        data, captured_at = entry
        if time.monotonic() - captured_at > self._frame_stale_after_s:
            return None
        return data

    def list_cameras(self) -> list[str]:
        """Return names of all available camera streams."""
        return self.driver.camera_names

    def acquire_lease(self, client_id: str, force: bool = False) -> tuple[bool, str | None]:
        """Attempt to acquire the single-operator control lease.

        Args:
            client_id: Client asking for control.
            force: Take the lease from its current holder, halting their motion.

        Returns:
            Tuple ``(acquired, current_lease_holder)``.
        """
        with self._lock:
            if self._lease_holder not in (None, client_id):
                if not force:
                    return False, self._lease_holder
                self._halt_motion()
            self._lease_holder = client_id
            return True, client_id

    def release_lease(self, client_id: str) -> None:
        """Halt the client's motion and release the lease if held by ``client_id``."""
        with self._lock:
            if self._lease_holder == client_id:
                self._halt_motion()
                self._lease_holder = None

    def has_lease(self, client_id: str) -> bool:
        """Return True if ``client_id`` currently holds the control lease."""
        with self._lock:
            return self._lease_holder == client_id

    def on_client_disconnect(self, client_id: str) -> None:
        """Halt motion and release the lease if ``client_id`` held it.

        A running policy, E-STOP hold, and torque-off state are left as they are.
        """
        self.release_lease(client_id)

    def _enter_teleop(self, mode: ControlMode) -> None:
        """Switch to a teleop mode without a jump or dropping grip force. The caller holds ``_lock``."""
        if self._mode != mode:
            if self._mode == ControlMode.POLICY:
                prev_gripper = self._held.get("gripper")
                self.policy_runner.stop(takeover=True)
                self._held = self._read_joints_or_cached()
                if prev_gripper is not None:
                    self._held["gripper"] = prev_gripper
            if mode == ControlMode.TELEOP_EE:
                self.ik_controller.sync_from_joints(self._held)
            self._set_mode(mode)
        self._watchdog_tripped = False
        self._last_active_cmd_s = time.monotonic()

    def _accepts_commands(self, client_id: str) -> bool:
        """Whether teleop commands from ``client_id`` may act. The caller holds ``_lock``."""
        return self._connected and self._lease_holder == client_id and self._mode not in _LOCKED_MODES

    def submit_ee_command(self, client_id: str, cmd: TeleopEECommand) -> bool:
        """Submit an end-effector command; an active one takes over from a running policy.

        Args:
            client_id: Client sending the command.
            cmd: Velocity command. An inactive one stops end-effector teleop.

        Returns:
            True if accepted.
        """
        with self._lock:
            if not self._accepts_commands(client_id):
                return False
            if not cmd.active:
                if self._mode == ControlMode.TELEOP_EE:
                    self._set_mode(ControlMode.IDLE)
                return True
            self._enter_teleop(ControlMode.TELEOP_EE)
            self._ee_cmd = cmd
            return True

    def submit_joints_command(self, client_id: str, cmd: TeleopJointsCommand) -> bool:
        """Submit a joint-space command; an active one takes over from a running policy.

        Args:
            client_id: Client sending the command.
            cmd: Joint targets. An inactive command stops joint teleop.

        Returns:
            True if accepted.
        """
        with self._lock:
            if not self._accepts_commands(client_id):
                return False
            if not cmd.active:
                if self._mode == ControlMode.TELEOP_JOINTS:
                    self._set_mode(ControlMode.IDLE)
                return True
            self._enter_teleop(ControlMode.TELEOP_JOINTS)
            self._joint_targets = dict(cmd.targets_deg)
            return True

    def trigger_estop(self, client_id: str | None = None) -> TelemetrySnapshot:
        """Hold the current pose immediately, regardless of who holds the lease.

        Torque is left as it is: on in normal operation, and not re-enabled if it was already off.

        Args:
            client_id: Client that pressed E-STOP, for logging.

        Returns:
            The telemetry snapshot after engaging.
        """
        with self._lock:
            logger.warning("E-STOP triggered by %s", client_id or "unknown client")
            self._estop_active = True
            if self._connected:
                if self._mode == ControlMode.ESTOP_HOLD:
                    # Keep the already-latched hold pose so repeated E-STOPs do not ratchet sag.
                    pass
                else:
                    prev_gripper = self._held.get("gripper") if self._mode != ControlMode.TORQUE_OFF else None
                    self._held = self._read_joints_or_cached()
                    if prev_gripper is not None:
                        self._held["gripper"] = prev_gripper
                    if self._mode != ControlMode.TORQUE_OFF:
                        self._set_mode(ControlMode.ESTOP_HOLD)
                        try:
                            self.driver.send_joints_deg(self._held)
                        except Exception as error:
                            logger.exception("Could not command the E-STOP hold pose")
                            self._last_error = f"E-STOP hold command failed: {error}"
            # Last, so that the hold is already in place whatever the policy does.
            self.policy_runner.stop()
        return self.get_status()

    def clear_estop(self, client_id: str) -> tuple[bool, str]:
        """Release the E-STOP hold.

        Args:
            client_id: Client holding the lease.

        Returns:
            Tuple ``(cleared, message)``.
        """
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            if not self._estop_active:
                return True, "E-STOP is not active"
            if self._connected and self._measured:
                self.ik_controller.sync_from_joints(self._read_joints_or_cached())
            self._estop_active = False
            if self._mode == ControlMode.ESTOP_HOLD:
                self._set_mode(ControlMode.IDLE)
            return True, "E-STOP cleared"

    def set_torque(self, client_id: str, enabled: bool, confirmed: bool = False) -> tuple[bool, str]:
        """Enable or disable motor torque.

        Args:
            client_id: Client holding the lease.
            enabled: Whether torque should be on.
            confirmed: Must be True to disable torque, since the arm will drop.

        Returns:
            Tuple ``(success, message)``.
        """
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            if not self._connected:
                return False, "Robot is not connected"
            if not enabled and not confirmed:
                return False, "Disabling torque requires confirmation: the arm may drop"
            if enabled and self._mode != ControlMode.TORQUE_OFF:
                return True, "Torque is already enabled"
            try:
                if enabled:
                    # Adopt the measured pose before energising so that nothing jumps.
                    self._held = dict(self.driver.read_joints_deg())
                    self._measured = dict(self._held)
                    self.ik_controller.sync_from_joints(self._held)
                    self.driver.set_torque(True)
                    self._set_mode(ControlMode.ESTOP_HOLD if self._estop_active else ControlMode.IDLE)
                    self.driver.send_joints_deg(self._held)
                else:
                    self.policy_runner.stop()
                    self._halt_motion()
                    self.driver.set_torque(False)
                    self._set_mode(ControlMode.TORQUE_OFF)
            except Exception as error:
                logger.exception("Could not change motor torque")
                self._last_error = f"Could not change motor torque: {error}"
                return False, self._last_error
            return True, "Torque enabled" if enabled else "Torque disabled"

    def go_home(self, client_id: str) -> tuple[bool, str]:
        """Smoothly interpolate the arm to the home pose.

        The motion lasts ``safety.homing_duration_s``, or longer if that would exceed the joint speed
        limit.

        Args:
            client_id: Client holding the lease.

        Returns:
            Tuple ``(started, message)``.
        """
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            if not self._connected or self._mode in _LOCKED_MODES:
                return False, "Clear E-STOP and enable torque first"
            if self._mode == ControlMode.POLICY:
                self.policy_runner.stop()
            start = self._read_joints_or_cached()
            self._held = dict(start)
            farthest = max(
                abs(home - start[name])
                for name, home in zip(ALL_JOINT_NAMES, self.safety.home_joints_deg, strict=True)
            )
            duration = max(
                self.safety.homing_duration_s,
                _SMOOTHSTEP_PEAK * farthest / self.safety.max_joint_speed_deg_s,
                self._period,
            )
            self._set_mode(ControlMode.HOMING)
            self._homing = _Homing(start=start, duration_s=duration)
            return True, "Moving to home pose"

    def record_start(
        self, client_id: str, task: str | None = None, repo_id: str | None = None
    ) -> tuple[bool, str]:
        """Start recording a new joint-space dataset episode."""
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            if not self._connected:
                return False, "Robot is not connected"
        return self.recorder.start_episode(task=task, repo_id=repo_id)

    def record_save(self, client_id: str) -> tuple[bool, str]:
        """Stop and save the active episode buffer to disk."""
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            if not self._connected:
                return False, "Robot is not connected"
        return self.recorder.save_episode()

    def record_discard(self, client_id: str) -> tuple[bool, str]:
        """Stop and discard the active episode buffer."""
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            if not self._connected:
                return False, "Robot is not connected"
        return self.recorder.discard_episode()

    def record_push_to_hub(self, client_id: str) -> tuple[bool, str]:
        """Finalize and push the local dataset to Hugging Face Hub in the background."""
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            if not self._connected:
                return False, "Robot is not connected"
        return self.recorder.push_to_hub()

    def policy_load(self, client_id: str, policy_path: str) -> tuple[bool, str]:
        """Load a local checkpoint or HF Hub policy in the background."""
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            return self.policy_runner.load_async(policy_path)

    def policy_start(self, client_id: str, task: str | None = None) -> tuple[bool, str]:
        """Start executing the loaded policy on the arm."""
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            if not self._connected or self._mode in _LOCKED_MODES:
                return False, "Clear E-STOP and enable torque first"
            if self._mode == ControlMode.HOMING:
                return False, "Wait for homing to finish"
            started, message = self.policy_runner.start(task)
            if started:
                self._watchdog_tripped = False
                self._epoch += 1
                self._policy_request = None
                self._policy_result = None
                self._policy_target = None
                self._set_mode(ControlMode.POLICY)
            return started, message

    def policy_stop(self, client_id: str) -> tuple[bool, str]:
        """Stop executing the policy and return to idle pose hold."""
        with self._lock:
            if self._lease_holder != client_id:
                return False, _NO_LEASE
            self.policy_runner.stop()
            if self._mode == ControlMode.POLICY:
                self._set_mode(ControlMode.IDLE)
            return True, "Policy stopped"
