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

"""Tests for the remote teleoperation backend, run entirely against the simulated arm."""

import threading
import time
from contextlib import contextmanager
from unittest.mock import MagicMock

import numpy as np
import pytest

from lerobot.remote_teleop import (
    ALL_JOINT_NAMES,
    ControlMode,
    RemoteTeleopConfig,
    SafetyConfig,
    TeleopEECommand,
    TeleopJointsCommand,
    resolve_urdf_path,
)
from lerobot.remote_teleop.ik_controller import EEController
from lerobot.remote_teleop.policy_runner import PolicyRunner
from lerobot.remote_teleop.recorder import EpisodeRecorder
from lerobot.remote_teleop.robot_driver import DryRunArmDriver
from lerobot.remote_teleop.session_manager import RemoteTeleopSession
from lerobot.utils.import_utils import _datasets_available, _placo_available

DT = 1.0 / 30.0
HOME = dict(zip(ALL_JOINT_NAMES, SafetyConfig().home_joints_deg, strict=True))
BENT = {**HOME, "shoulder_lift": -45.0, "elbow_flex": 45.0, "wrist_flex": 60.0}


def make_config(tmp_path, **kwargs) -> RemoteTeleopConfig:
    """Dry-run settings that never pick up a URDF or dataset from the machine."""
    kwargs.setdefault("urdf_path", str(tmp_path / "missing.urdf"))
    kwargs.setdefault("dataset_root", str(tmp_path / "datasets"))
    return RemoteTeleopConfig(dry_run=True, **kwargs)


def wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def ee(**kwargs) -> TeleopEECommand:
    return TeleopEECommand(active=True, **kwargs)


def drive(session, client: str, seconds: float, **kwargs) -> None:
    """Hold an end-effector command, refreshing it like a real client."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        assert session.submit_ee_command(client, ee(**kwargs))
        time.sleep(0.05)


def max_delta(a: dict[str, float], b: dict[str, float]) -> float:
    return max(abs(a[name] - b[name]) for name in ALL_JOINT_NAMES)


@pytest.fixture
def make_session(tmp_path):
    sessions = []

    def _make(policy_fn=None, **kwargs) -> RemoteTeleopSession:
        config = make_config(tmp_path, **kwargs)
        runner = PolicyRunner(config, policy_fn=policy_fn) if policy_fn else None
        session = RemoteTeleopSession(config, policy_runner=runner)
        session.start()
        sessions.append(session)
        return session

    yield _make
    for session in sessions:
        session.stop()


def policy_toward(target: float):
    """Policy that always asks for the same shoulder pan."""
    return lambda obs, task: {**HOME, "shoulder_pan": target}


# Driver


def test_dry_run_driver_frames_clamping_and_torque(tmp_path):
    driver = DryRunArmDriver(make_config(tmp_path))
    driver.connect()
    assert driver.is_connected
    assert driver.camera_names == ["top_view", "wrist"]

    obs = driver.read_observation()
    for name in driver.camera_names:
        assert obs[name].shape == (360, 640, 3)
        assert obs[name].dtype == np.uint8
        assert driver.observation_features[name] == (360, 640, 3)
    assert obs["gripper.pos"] == 50.0

    sent = driver.send_joints_deg({**HOME, "shoulder_pan": 90.0, "elbow_flex": float("nan")})
    assert sent["shoulder_pan"] == 12.0
    assert sent["elbow_flex"] == 0.0

    driver.set_torque(False)
    assert not driver.torque_enabled
    assert driver.send_joints_deg({"shoulder_pan": 0.0})["shoulder_pan"] == 12.0
    driver.disconnect()
    assert not driver.is_connected


def test_dry_run_driver_skips_disabled_cameras(tmp_path):
    driver = DryRunArmDriver(make_config(tmp_path, wrist_cam=None))
    assert driver.camera_names == ["top_view"]
    assert set(driver.read_frames()) == {"top_view"}


# SO-101 driver, against a mocked motor bus and cameras


@pytest.fixture
def so101(tmp_path, monkeypatch):
    """Build ``SO101ArmDriver`` with fake hardware and an isolated calibration directory."""
    pytest.importorskip("serial")
    from lerobot.remote_teleop.robot_driver import SO101ArmDriver
    from lerobot.robots.so_follower import SO101Follower

    bus = MagicMock(name="bus")
    bus.is_connected = False
    bus.connect.side_effect = lambda: setattr(bus, "is_connected", True)
    bus.disconnect.side_effect = lambda *_: setattr(bus, "is_connected", False)
    bus.is_calibrated = True
    present = {name: float(index) for index, name in enumerate(ALL_JOINT_NAMES, 1)}
    bus.sync_read.return_value = present

    @contextmanager
    def torque_disabled():
        yield

    bus.torque_disabled.side_effect = torque_disabled
    cameras, camera_configs = {}, {}

    def make_bus(**kwargs):
        bus.motors = kwargs["motors"]
        return bus

    def make_cameras(configs):
        camera_configs.update(configs)
        for name, cfg in configs.items():
            camera = MagicMock(name=name, height=cfg.height, width=cfg.width, use_rgb=True)
            camera.is_connected = False
            camera.connect.side_effect = lambda c=camera: setattr(c, "is_connected", True)
            camera.disconnect.side_effect = lambda c=camera: setattr(c, "is_connected", False)
            camera.read_latest.return_value = np.zeros((cfg.height, cfg.width, 3), dtype=np.uint8)
            cameras[name] = camera
        return cameras

    module = "lerobot.robots.so_follower.so_follower"
    monkeypatch.setattr(f"{module}.SerialMotorsBus", make_bus)
    monkeypatch.setattr(f"{module}.make_cameras_from_configs", make_cameras)
    monkeypatch.setattr(SO101Follower, "configure", lambda self: None)
    monkeypatch.setattr("lerobot.robots.robot.HF_LEROBOT_CALIBRATION", tmp_path / "calibration")
    config = RemoteTeleopConfig(robot_port="/dev/null", top_cam="0", wrist_cam="/dev/video2")
    return SO101ArmDriver(config), bus, cameras, camera_configs, present


@pytest.mark.hardware
def test_so101_driver_construction_and_features(so101):
    driver, _, _, camera_configs, _ = so101
    assert camera_configs["top_view"].index_or_path == 0
    assert str(camera_configs["wrist"].index_or_path) == "/dev/video2"
    assert driver.camera_names == ["top_view", "wrist"]
    assert list(driver.action_features) == [f"{name}.pos" for name in ALL_JOINT_NAMES]
    assert driver.observation_features["wrist"] == (720, 1280, 3)
    assert driver.robot_type == "so_follower"
    assert driver._robot.config.use_degrees
    assert driver._robot.config.max_relative_target == 12.0
    assert not driver._robot.config.disable_torque_on_disconnect


@pytest.mark.hardware
@pytest.mark.parametrize("calibrated", [True, False])
def test_so101_driver_connect_calibrates_only_without_a_file(so101, monkeypatch, calibrated):
    driver, bus, _, _, present = so101
    if calibrated:
        driver._robot.calibration = {"shoulder_pan": object()}
    connect = MagicMock(wraps=driver._robot.connect)
    monkeypatch.setattr(driver._robot, "connect", connect)
    driver.connect()
    connect.assert_called_once_with(calibrate=not calibrated)
    # The arm is told to stay where it is, whatever goal an earlier session left behind.
    bus.sync_write.assert_called_with("Goal_Position", present)
    assert driver.is_connected
    driver.disconnect()
    assert not driver.is_connected
    bus.disconnect.assert_called_once_with(False)


@pytest.mark.hardware
def test_so101_driver_keys_and_torque(so101):
    driver, bus, _, _, present = so101
    driver.connect()
    assert driver.read_joints_deg() == present
    obs = driver.read_observation()
    assert obs["gripper.pos"] == present["gripper"]
    assert obs["top_view"].shape == (720, 1280, 3)

    sent = driver.send_joints_deg({"shoulder_pan": 2.0, "gripper": float("nan")})
    assert sent == {"shoulder_pan": 2.0}
    bus.sync_write.assert_called_with("Goal_Position", {"shoulder_pan": 2.0})

    driver.set_torque(False)
    bus.disable_torque.assert_called_once()
    bus.sync_write.reset_mock()
    driver.send_joints_deg({"shoulder_pan": 50.0})
    bus.sync_write.assert_not_called()

    bus.reset_mock()
    driver.set_torque(True)
    calls = [call[0] for call in bus.mock_calls]
    assert calls.index("sync_write") < calls.index("enable_torque")
    bus.sync_write.assert_called_with("Goal_Position", present)
    driver.disconnect()


@pytest.mark.hardware
def test_so101_driver_cleans_up_a_partial_connection(so101):
    driver, bus, cameras, _, _ = so101
    cameras["wrist"].connect.side_effect = OSError("no camera")
    with pytest.raises(OSError, match="no camera"):
        driver.connect()
    assert not bus.is_connected
    assert not cameras["top_view"].is_connected


# IK


def run_ee(controller, joints, steps, **kwargs):
    """Apply a command repeatedly, checking the joint speed limit on every step."""
    max_step = controller.safety.max_joint_speed_deg_s * DT
    rejected_any, warnings = False, set()
    for _ in range(steps):
        targets, pose, rejected, warning = controller.step_ee(joints, ee(**kwargs), DT)
        arm_steps = [abs(targets[n] - joints[n]) for n in ALL_JOINT_NAMES if n != "gripper"]
        assert max(arm_steps) <= max_step + 1e-6
        rejected_any |= rejected
        warnings.add(warning)
        joints = targets
    return joints, rejected_any, warnings


def check_controller(controller):
    """Behaviour every kinematics backend must satisfy."""
    controller.sync_from_joints(BENT)
    targets, _, rejected, _ = controller.step_ee(BENT, ee(), DT)
    assert not rejected
    assert max_delta(targets, BENT) == 0.0

    # The first motion step after a sync is small: no jump.
    targets, _, rejected, _ = controller.step_ee(BENT, ee(vx=1.0), DT)
    assert not rejected
    assert 0.0 < max_delta(targets, BENT) <= controller.safety.max_joint_speed_deg_s * DT + 1e-6

    for axis in ({"vx": 1.0}, {"vy": 1.0}, {"vy": -1.0}, {"vz": 1.0}):
        controller.sync_from_joints(BENT)
        start = np.array(controller.forward_kinematics(BENT)[:3])
        joints, rejected_any, _ = run_ee(controller, BENT, 20, **axis)
        moved = np.array(controller.forward_kinematics(joints)[:3]) - start
        direction = np.array([axis.get("vx", 0.0), axis.get("vy", 0.0), axis.get("vz", 0.0)])
        assert not rejected_any, axis
        assert moved @ direction > 0.04, axis
        assert np.linalg.norm(moved - (moved @ direction) * direction) < 0.03, axis


def test_fallback_ik_motion_and_sync(tmp_path):
    controller = EEController(make_config(tmp_path), use_fallback=True)
    assert controller.using_fallback_ik
    check_controller(controller)
    # Inverse kinematics of the synced pose reproduces the joints, so there is nothing to jump to.
    controller.sync_from_joints(BENT)
    targets, _, _, _ = controller.step_ee(BENT, ee(vx=1e-3), DT)
    assert max_delta(targets, BENT) < 0.1


def test_missing_urdf_uses_fallback(tmp_path):
    assert EEController(make_config(tmp_path)).using_fallback_ik


@pytest.mark.skipif(
    not _placo_available or resolve_urdf_path(None) is None, reason="needs placo and the SO-101 URDF"
)
def test_urdf_ik_motion_and_sync():
    controller = EEController(RemoteTeleopConfig(dry_run=True))
    assert not controller.using_fallback_ik
    check_controller(controller)


def test_fallback_ik_can_leave_the_folded_rest_pose(tmp_path):
    """The rest pose sits on the far elbow branch, which cannot reach outward within the limits."""
    controller = EEController(make_config(tmp_path), use_fallback=True)
    rest = {**HOME, "shoulder_lift": -105.0, "elbow_flex": 97.0, "wrist_flex": 75.0}
    for axis in ({"vx": 1.0}, {"vz": 1.0}, {"vy": -1.0}):
        controller.sync_from_joints(rest)
        start = np.array(controller.forward_kinematics(rest)[:3])
        joints, rejected_any, _ = run_ee(controller, rest, 60, **axis)
        moved = np.array(controller.forward_kinematics(joints)[:3]) - start
        direction = np.array([axis.get("vx", 0.0), axis.get("vy", 0.0), axis.get("vz", 0.0)])
        assert not rejected_any, axis
        assert moved @ direction > 0.04, axis


def test_workspace_clamp(tmp_path):
    config = make_config(tmp_path)
    controller = EEController(config, use_fallback=True)
    controller.sync_from_joints(BENT)
    config.safety.workspace_max_m = (0.42, 0.05, 0.35)
    joints, _, warnings = run_ee(controller, BENT, 60, vy=1.0)
    assert "Workspace limit reached" in warnings
    assert controller.forward_kinematics(joints)[1] == pytest.approx(0.05, abs=0.005)


def test_workspace_clamp_never_pulls_in_a_pose_outside_the_box(tmp_path):
    config = make_config(tmp_path)
    config.safety.workspace_min_m = (0.06, -0.30, 0.20)
    controller = EEController(config, use_fallback=True)
    controller.sync_from_joints(BENT)
    start = controller.forward_kinematics(BENT)
    targets, pose, _, _ = controller.step_ee(BENT, ee(vz=-1.0), DT)
    assert pose[2] == pytest.approx(start[2])
    assert max_delta(targets, BENT) < 0.1


def test_ik_residual_rejection_holds_arm_but_moves_gripper(tmp_path):
    config = make_config(tmp_path)
    config.safety.workspace_max_m = (1.0, 0.3, 0.35)
    controller = EEController(config, use_fallback=True)
    controller.sync_from_joints(HOME)
    joints = dict(HOME)
    for _ in range(90):
        joints, pose, rejected, warning = controller.step_ee(joints, ee(vx=1.0), DT)
        if rejected:
            break
    assert rejected
    assert "IK residual" in warning
    previous = joints
    joints, _, rejected, _ = controller.step_ee(joints, ee(vx=1.0, gripper_vel=1.0), DT)
    assert rejected
    assert all(joints[n] == previous[n] for n in ALL_JOINT_NAMES if n != "gripper")
    assert joints["gripper"] > previous["gripper"]
    _, next_pose, _, _ = controller.step_ee(joints, ee(vx=1.0), DT)
    assert next_pose == pose


def test_gripper_target_and_velocity_are_rate_limited(tmp_path):
    controller = EEController(make_config(tmp_path), use_fallback=True)
    controller.sync_from_joints(HOME)
    targets, _, _, _ = controller.step_ee(HOME, ee(gripper_target=100.0), DT)
    assert targets["gripper"] == pytest.approx(52.0)
    for _ in range(100):
        targets, _, _, _ = controller.step_ee(targets, ee(gripper_vel=-1.0, speed_scale=2.0), DT)
    assert targets["gripper"] == 0.0


def test_step_joints_limits(tmp_path):
    controller = EEController(make_config(tmp_path), use_fallback=True)
    stepped = controller.step_joints(HOME, {"shoulder_pan": 500.0, "gripper": -20.0}, DT)
    assert stepped["shoulder_pan"] == pytest.approx(2.0)
    assert stepped["gripper"] == pytest.approx(48.0)
    assert stepped["elbow_flex"] == 0.0
    joints = {**HOME, "shoulder_pan": 109.0}
    assert controller.step_joints(joints, {"shoulder_pan": 500.0}, DT)["shoulder_pan"] == 110.0
    # A joint already outside its limits returns at the speed limit instead of jumping.
    joints = {**HOME, "shoulder_lift": -120.0}
    assert controller.step_joints(joints, joints, DT)["shoulder_lift"] == -120.0
    stepped = controller.step_joints(joints, {"shoulder_lift": 0.0}, DT)
    assert stepped["shoulder_lift"] == pytest.approx(-118.0)


# Session


def test_lease_arbitration_and_disconnect(make_session):
    session = make_session()
    assert session.acquire_lease("a") == (True, "a")
    assert session.acquire_lease("b") == (False, "a")
    assert not session.submit_ee_command("b", ee(vx=1.0))
    assert session.submit_ee_command("a", ee(vx=1.0))
    assert session.get_status().mode == ControlMode.TELEOP_EE

    assert session.acquire_lease("b", force=True) == (True, "b")
    assert session.get_status().mode == ControlMode.IDLE
    assert not session.submit_ee_command("a", ee(vx=1.0))

    assert session.submit_joints_command("b", TeleopJointsCommand(active=True, targets_deg={"gripper": 0}))
    session.on_client_disconnect("b")
    status = session.get_status()
    assert status.mode == ControlMode.IDLE
    assert status.lease_holder is None


def test_releasing_the_input_stops_without_tripping_the_watchdog(make_session):
    session = make_session()
    session.acquire_lease("a")
    drive(session, "a", 0.2, vx=1.0)
    assert session.submit_ee_command("a", TeleopEECommand(active=False))
    status = session.get_status()
    assert status.mode == ControlMode.IDLE
    assert not status.watchdog_tripped


def test_inactive_command_only_ends_its_own_mode(make_session):
    session = make_session()
    session.acquire_lease("a")
    assert session.submit_joints_command("a", TeleopJointsCommand(active=True, targets_deg={"gripper": 0}))
    assert session.submit_ee_command("a", TeleopEECommand(active=False))
    assert session.get_status().mode == ControlMode.TELEOP_JOINTS
    assert session.submit_ee_command("a", ee(vx=1.0))
    assert session.submit_joints_command("a", TeleopJointsCommand(active=False))
    assert session.get_status().mode == ControlMode.TELEOP_EE


def test_watchdog_holds_pose(make_session):
    session = make_session()
    session.acquire_lease("a")
    drive(session, "a", 0.5, vy=1.0)
    assert session.get_status().mode == ControlMode.TELEOP_EE
    wait_for(lambda: session.get_status().watchdog_tripped, timeout=1.0)
    status = session.get_status()
    assert status.mode == ControlMode.IDLE
    assert status.joints_deg["shoulder_pan"] < -1.0
    time.sleep(0.2)
    assert max_delta(session.get_status().joints_deg, status.joints_deg) < 1e-6


def test_estop_works_without_lease_and_keeps_torque(make_session):
    session = make_session()
    session.acquire_lease("a")
    drive(session, "a", 0.2, vy=1.0)
    status = session.trigger_estop("someone-else")
    assert status.mode == ControlMode.ESTOP_HOLD
    assert status.estop_active and status.torque_enabled
    assert not session.submit_ee_command("a", ee(vx=1.0))
    assert not session.go_home("a")[0]
    time.sleep(0.2)
    assert max_delta(session.get_status().joints_deg, status.joints_deg) < 1e-6
    assert not session.clear_estop("someone-else")[0]
    assert session.clear_estop("a")[0]
    assert session.get_status().mode == ControlMode.IDLE


def test_estop_interrupts_homing(make_session):
    session = make_session()
    session.acquire_lease("a")
    session.driver.send_joints_deg({"shoulder_pan": 12.0})
    time.sleep(0.1)
    session.driver.send_joints_deg({"shoulder_pan": 12.0})
    assert session.go_home("a")[0]
    assert session.trigger_estop().mode == ControlMode.ESTOP_HOLD
    held = session.get_status().joints_deg
    time.sleep(0.2)
    assert max_delta(session.get_status().joints_deg, held) < 1e-6


def test_estop_holds_even_if_policy_reset_raises(tmp_path):
    config = make_config(tmp_path)
    runner = PolicyRunner(config, policy_fn=policy_toward(60.0))
    session = RemoteTeleopSession(config, policy_runner=runner)
    session.start()
    try:
        session.acquire_lease("a")
        assert session.policy_start("a")[0]
        broken = MagicMock()
        broken.reset.side_effect = RuntimeError("reset failed")
        runner._policy = broken
        assert session.trigger_estop().mode == ControlMode.ESTOP_HOLD
        time.sleep(0.2)
        assert session.get_status().mode == ControlMode.ESTOP_HOLD
        assert not session.submit_ee_command("a", ee(vx=1.0))
        assert session.set_torque("a", False, confirmed=True)[0]
        assert not session.driver.torque_enabled
        assert broken.reset.called
    finally:
        session.stop()


def test_torque_off_needs_confirmation_and_reenables_without_jump(make_session):
    session = make_session()
    assert not session.set_torque("a", False, confirmed=True)[0]
    session.acquire_lease("a")
    assert not session.set_torque("a", False)[0]
    assert session.driver.torque_enabled
    assert session.set_torque("a", False, confirmed=True)[0]
    assert session.get_status().mode == ControlMode.TORQUE_OFF
    assert not session.submit_ee_command("a", ee(vx=1.0))

    # Move the limp arm by hand.
    session.driver._joints["shoulder_pan"] = 40.0
    wait_for(lambda: session.get_status().joints_deg["shoulder_pan"] == 40.0)
    assert session.set_torque("a", True)[0]
    time.sleep(0.2)
    status = session.get_status()
    assert status.mode == ControlMode.IDLE
    assert status.joints_deg["shoulder_pan"] == pytest.approx(40.0)


def test_estop_while_torque_off_does_not_energise(make_session):
    session = make_session()
    session.acquire_lease("a")
    session.set_torque("a", False, confirmed=True)
    status = session.trigger_estop()
    assert status.mode == ControlMode.TORQUE_OFF
    assert status.estop_active and not status.torque_enabled
    assert session.set_torque("a", True)[0]
    assert session.get_status().mode == ControlMode.ESTOP_HOLD


def test_homing_reaches_home(make_session):
    safety = SafetyConfig(homing_duration_s=0.4, max_joint_speed_deg_s=200.0)
    session = make_session(safety=safety)
    session.acquire_lease("a")
    assert session.submit_joints_command(
        "a", TeleopJointsCommand(active=True, targets_deg={"shoulder_pan": 30.0, "gripper": 0.0})
    )
    wait_for(lambda: session.get_status().joints_deg["shoulder_pan"] > 10.0, timeout=0.3)
    assert session.go_home("a")[0]
    wait_for(
        lambda: (
            session.get_status().mode == ControlMode.IDLE
            and max_delta(session.get_status().joints_deg, HOME) < 0.5
        )
    )


def test_homing_does_not_leap_after_a_stalled_loop(make_session):
    safety = SafetyConfig(homing_duration_s=1.0)
    session = make_session(safety=safety)
    session.acquire_lease("a")
    assert session.set_torque("a", False, confirmed=True)[0]
    session.driver._joints["shoulder_pan"] = 60.0
    assert session.set_torque("a", True)[0]
    assert session.go_home("a")[0]
    with session._lock:
        time.sleep(2.0)
    time.sleep(0.1)
    status = session.get_status()
    assert status.mode == ControlMode.HOMING
    assert status.joints_deg["shoulder_pan"] > 50.0


def test_slow_policy_target_is_approached_every_tick(make_session):
    calls = []

    def once_then_stall(obs, task):
        calls.append(1)
        if len(calls) > 1:
            time.sleep(1.5)
        return {**HOME, "shoulder_pan": 30.0}

    session = make_session(policy_fn=once_then_stall)
    session.acquire_lease("a")
    assert session.policy_start("a")[0]
    # A single action must carry the arm well past one 2-degree step.
    wait_for(lambda: session.get_status().joints_deg["shoulder_pan"] > 15.0, timeout=1.0)
    assert session.policy_stop("a")[0]
    time.sleep(0.1)
    stopped = session.get_status().joints_deg
    time.sleep(0.2)
    assert max_delta(session.get_status().joints_deg, stopped) < 1e-6


def test_policy_rollout_and_instant_takeover(make_session):
    session = make_session(policy_fn=policy_toward(60.0))
    session.acquire_lease("a")
    assert session.policy_start("a", task="pick")[0]
    wait_for(lambda: session.get_status().joints_deg["shoulder_pan"] > 5.0)
    status = session.get_status()
    assert status.mode == ControlMode.POLICY
    assert status.policy.running and status.policy.steps_executed > 0

    assert session.submit_ee_command("a", ee())
    status = session.get_status()
    assert status.mode == ControlMode.TELEOP_EE
    assert status.policy.takeover_occurred and not status.policy.running
    time.sleep(0.15)
    assert max_delta(session.get_status().joints_deg, status.joints_deg) < 0.5


def test_policy_survives_disconnect(make_session):
    session = make_session(policy_fn=policy_toward(60.0))
    session.acquire_lease("a")
    assert session.policy_start("a")[0]
    session.on_client_disconnect("a")
    assert session.get_status().mode == ControlMode.POLICY
    session.acquire_lease("b")
    assert session.policy_stop("b")[0]
    assert session.get_status().mode == ControlMode.IDLE


def test_estop_is_not_blocked_by_slow_inference(make_session):
    entered, release = threading.Event(), threading.Event()

    def slow_policy(obs, task):
        entered.set()
        release.wait(5.0)
        return {**HOME, "shoulder_pan": 60.0}

    session = make_session(policy_fn=slow_policy)
    session.acquire_lease("a")
    assert session.policy_start("a")[0]
    assert entered.wait(2.0)
    start = time.monotonic()
    assert session.trigger_estop().mode == ControlMode.ESTOP_HOLD
    assert time.monotonic() - start < 0.5
    release.set()
    time.sleep(0.2)
    status = session.get_status()
    assert status.joints_deg["shoulder_pan"] == 0.0
    assert status.policy.steps_executed == 0


def test_policy_error_returns_to_idle(make_session):
    def broken(obs, task):
        raise RuntimeError("boom")

    session = make_session(policy_fn=broken)
    session.acquire_lease("a")
    assert session.policy_start("a")[0]
    wait_for(lambda: session.get_status().mode == ControlMode.IDLE)
    status = session.get_status()
    assert "boom" in status.policy.last_error
    assert "boom" in status.last_error


def test_mjpeg_streams(make_session):
    session = make_session()
    assert session.list_cameras() == ["top_view", "wrist"]
    for name in session.list_cameras():
        wait_for(lambda name=name: session.get_latest_jpeg(name) is not None)
        jpeg = session.get_latest_jpeg(name)
        assert jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
    assert session.get_latest_jpeg("nope") is None


def test_status_serializes(make_session):
    status = make_session().get_status().to_dict()
    assert status["connected"] and status["using_fallback_ik"]
    assert set(status["joints_deg"]) == set(ALL_JOINT_NAMES)
    assert len(status["ee_pose"]) == 6


# Recorder


def make_recorder(tmp_path):
    config = make_config(tmp_path, stream_width=128, stream_height=96)
    driver = DryRunArmDriver(config)
    recorder = EpisodeRecorder(config, driver.action_features, driver.observation_features, driver.robot_type)
    return config, driver, recorder


def record(recorder, driver, frames: int, **kwargs) -> None:
    ok, message = recorder.start_episode(**kwargs)
    assert ok, message
    for _ in range(frames):
        recorder.add_frame(driver.read_observation(), driver.read_joints_deg())


def save(recorder) -> None:
    ok, message = recorder.save_episode()
    assert ok, message
    wait_for(lambda: not recorder.get_status().busy, timeout=120)
    assert recorder.get_status().last_error is None


def test_recorder_rejects_bad_requests(tmp_path):
    _, _, recorder = make_recorder(tmp_path)
    if not _datasets_available:
        assert "dataset extra" in recorder.start_episode()[1]
        return
    assert not recorder.start_episode(repo_id="../escape")[0]
    assert not recorder.save_episode()[0]
    assert not recorder.discard_episode()[0]
    assert not recorder.push_to_hub()[0]


@pytest.mark.dataset
def test_recorder_saves_discards_and_reopens(tmp_path, monkeypatch):
    pytest.importorskip("datasets")
    from lerobot.datasets import LeRobotDataset

    config, driver, recorder = make_recorder(tmp_path)
    # A first episode that is thrown away must not leave the dataset unusable.
    record(recorder, driver, 3)
    assert recorder.discard_episode()[0]
    recorder.close()

    _, driver, recorder = make_recorder(tmp_path)
    record(recorder, driver, 5, task="stack")
    assert recorder.get_status().episode_frames == 5
    save(recorder)
    record(recorder, driver, 4)
    assert recorder.discard_episode()[0]
    assert recorder.get_status().episode_frames == 0

    pushed: list[tuple[str, bool | None]] = []
    monkeypatch.setattr(
        LeRobotDataset,
        "push_to_hub",
        lambda self, **kwargs: pushed.append((self.repo_id, kwargs.get("private"))),
    )
    if config.dataset_repo_id.startswith("local/"):
        ok, msg = recorder.push_to_hub()
        assert not ok and "local/" in msg
        # Switch to a Hub-shaped repo ID to verify private=True upload.
        hub_repo = "tester/so101_remote_test"
        record(recorder, driver, 3, repo_id=hub_repo)
        save(recorder)
        assert recorder.push_to_hub()[0]
        wait_for(lambda: not recorder.get_status().pushing, timeout=60)
        assert pushed == [(hub_repo, True)]
        # Verify the finalized dataset on disk is readable without close().
        hub_root = tmp_path / "datasets" / hub_repo
        assert LeRobotDataset(hub_repo, root=hub_root).meta.total_episodes == 1
        # Switch back to continue the original dataset.
        record(recorder, driver, 3, repo_id=config.dataset_repo_id)
        save(recorder)
        assert recorder.get_status().episodes_saved == 3
    else:
        assert recorder.push_to_hub()[0]
        wait_for(lambda: not recorder.get_status().pushing, timeout=60)
        assert pushed == [(config.dataset_repo_id, True)]
        # Recording after a push reopens the finalized dataset.
        record(recorder, driver, 3)
        save(recorder)
        assert recorder.get_status().episodes_saved == 2
    recorder.close()

    root = tmp_path / "datasets" / config.dataset_repo_id
    dataset = LeRobotDataset(config.dataset_repo_id, root=root)
    assert dataset.meta.total_episodes == 2
    assert dataset.meta.total_frames == 8
    assert dataset.fps == 30
    names = [f"{name}.pos" for name in ALL_JOINT_NAMES]
    for key in ("action", "observation.state"):
        assert dataset.features[key]["names"] == names
        assert dataset.features[key]["shape"] == (6,)
    for key in ("observation.images.top_view", "observation.images.wrist"):
        assert dataset.features[key]["dtype"] == "video"
        assert dataset.features[key]["shape"] == (96, 128, 3)


@pytest.mark.dataset
def test_session_records_episode(make_session):
    pytest.importorskip("datasets")
    session = make_session(stream_width=128, stream_height=96)
    assert not session.record_start("a")[0]
    session.acquire_lease("a")
    ok, message = session.record_start("a", task="wave", repo_id="local/session")
    assert ok, message
    drive(session, "a", 0.4, vy=1.0)
    assert session.get_status().recorder.episode_frames > 3
    assert session.record_save("a")[0]
    wait_for(lambda: not session.get_status().recorder.busy, timeout=120)
    assert session.get_status().recorder.episodes_saved == 1


def test_estop_preserves_gripper_and_does_not_relatch_sag(make_session):
    session = make_session()
    session.acquire_lease("a")
    deadline = time.monotonic() + 0.6
    while time.monotonic() < deadline and session.get_status().joints_deg["gripper"] > 35.0:
        assert session.submit_joints_command(
            "a", TeleopJointsCommand(active=True, targets_deg={"gripper": 10.0})
        )
        time.sleep(0.05)
    # Simulate an object blocking the jaws at 30% while goal stays at 10%.
    with session._lock:
        session._held["gripper"] = 10.0
        session._measured["gripper"] = 30.0
        session.driver._joints["gripper"] = 30.0
    status = session.trigger_estop("bystander")
    assert status.mode == ControlMode.ESTOP_HOLD
    with session._lock:
        held_after_first = dict(session._held)
        assert held_after_first["gripper"] == pytest.approx(10.0)
        session._measured["shoulder_pan"] = 15.0
        session.driver._joints["shoulder_pan"] = 15.0
    # Second E-STOP while already holding must not ratchet sagged readings.
    session.trigger_estop("bystander")
    with session._lock:
        assert session._held["shoulder_pan"] == pytest.approx(held_after_first["shoulder_pan"])
        assert session._held["gripper"] == pytest.approx(10.0)


def test_stale_jpeg_returns_none_after_outage(make_session):
    session = make_session()
    wait_for(lambda: session.get_latest_jpeg("top_view") is not None)
    with session._jpeg_lock:
        data, _ = session._jpegs["top_view"]
        session._jpegs["top_view"] = (data, time.monotonic() - 10.0)
    assert session.get_latest_jpeg("top_view") is None


def test_policy_takeover_from_joints_tab(make_session):
    session = make_session(policy_fn=policy_toward(35.0))
    session.acquire_lease("a")
    assert session.policy_start("a")[0]
    wait_for(lambda: session.get_status().policy.steps_executed >= 2)
    with session._lock:
        session._held["gripper"] = 12.0
        session._measured["gripper"] = 28.0
    assert session.submit_joints_command(
        "a", TeleopJointsCommand(active=True, targets_deg={"shoulder_pan": 20.0})
    )
    status = session.get_status()
    assert status.mode == ControlMode.TELEOP_JOINTS
    assert status.policy.takeover_occurred is True
    assert status.policy.running is False
    with session._lock:
        assert session._held["gripper"] == pytest.approx(12.0)
