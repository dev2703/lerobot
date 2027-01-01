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

"""End-to-end integration tests wiring RemoteTeleopSession (dry-run) to FastAPI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from lerobot.remote_teleop import (
    ALL_JOINT_NAMES,
    PolicyRunner,
    RemoteTeleopConfig,
    RemoteTeleopSession,
    SafetyConfig,
    create_app,
)
from lerobot.scripts.lerobot_remote_teleop import build_parser, config_from_args


def _make_config(tmp_path: Path, **overrides: Any) -> RemoteTeleopConfig:
    safety = SafetyConfig(
        watchdog_timeout_s=0.35,
        homing_duration_s=0.2,
        max_joint_speed_deg_s=120.0,
        max_relative_target_deg=20.0,
    )
    defaults: dict[str, Any] = {
        "dry_run": True,
        "control_hz": 30.0,
        "stream_fps": 15.0,
        "dataset_repo_id": "local/test_integration",
        "dataset_root": str(tmp_path / "datasets"),
        "default_task": "integration test task",
        "safety": safety,
    }
    defaults.update(overrides)
    return RemoteTeleopConfig(**defaults)


def _read_first_jpeg_from_mjpeg(client: TestClient, path: str) -> bytes:
    buf = b""
    with client.stream("GET", path) as resp:
        assert resp.status_code == 200
        assert "multipart/x-mixed-replace" in resp.headers.get("content-type", "")
        assert "no-store" in resp.headers.get("cache-control", "")
        for chunk in resp.iter_bytes():
            buf += chunk
            start = buf.find(b"\xff\xd8")
            if start != -1:
                end = buf.find(b"\xff\xd9", start + 2)
                if end != -1:
                    return buf[start : end + 2]
            if len(buf) > 500_000:
                break
    raise AssertionError(f"Did not receive a complete JPEG frame from {path}")


def _wait_for_status(client: TestClient, predicate: Any, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get("/api/status")
        assert resp.status_code == 200
        last = resp.json()
        if predicate(last):
            return last
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for status condition; last={last}")


def test_cli_config_parsing(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--dry-run",
            "--http-port",
            "9123",
            "--top-cam",
            "none",
            "--wrist-cam",
            "2",
            "--pin",
            "4321",
            "--dataset-root",
            str(tmp_path),
            "--watchdog-timeout-s",
            "0.5",
        ]
    )
    cfg = config_from_args(args)
    assert cfg.dry_run is True
    assert cfg.http_port == 9123
    assert cfg.top_cam is None
    assert cfg.wrist_cam == "2"
    assert cfg.pin == "4321"
    assert cfg.dataset_root == str(tmp_path)
    assert cfg.safety.watchdog_timeout_s == 0.5


def test_e2e_teleop_video_estop_torque_and_home(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    session = RemoteTeleopSession(config)
    app = create_app(session, config, manage_lifecycle=True)

    with TestClient(app) as client:
        # 1. Acquire lease and verify both synthetic MJPEG camera feeds produce real JPEGs.
        lease = client.post("/api/lease/acquire", json={"client_id": "iphone-1"})
        assert lease.status_code == 200
        assert lease.json()["ok"] is True

        _wait_for_status(
            client,
            lambda s: (
                session.get_latest_jpeg("top_view") is not None
                and session.get_latest_jpeg("wrist") is not None
            ),
        )
        for cam in ("top_view", "wrist"):
            jpeg = _read_first_jpeg_from_mjpeg(client, f"/video/{cam}")
            assert jpeg.startswith(b"\xff\xd8")
            assert jpeg.endswith(b"\xff\xd9")

        initial = client.get("/api/status").json()
        init_ee = list(initial["ee_pose"])
        init_joints = dict(initial["joints_deg"])

        # 2. Stream EE joystick commands over WS and verify robot joints & EE pose move.
        with client.websocket_connect("/ws?client_id=iphone-1") as ws:
            first_msg = ws.receive_json()
            assert first_msg["type"] == "telemetry"

            for _ in range(15):
                ws.send_json(
                    {
                        "type": "ee",
                        "active": True,
                        "vx": 0.8,
                        "vy": 0.4,
                        "vz": 0.3,
                        "speed_scale": 1.5,
                    }
                )
                time.sleep(0.03)

            moved = _wait_for_status(
                client,
                lambda s: (
                    any(abs(s["joints_deg"][j] - init_joints[j]) > 0.5 for j in ALL_JOINT_NAMES)
                    and any(abs(s["ee_pose"][i] - init_ee[i]) > 1e-3 for i in range(3))
                ),
            )
            assert moved["mode"] == "teleop_ee"
            # Release joystick before exiting WS context.
            ws.send_json({"type": "ee", "active": False})

        # WS disconnect releases lease; re-acquire for remaining safety checks.
        assert client.get("/api/status").json()["lease_holder"] is None
        assert client.post("/api/lease/acquire", json={"client_id": "iphone-1"}).status_code == 200

        # 3. E-STOP from a different client without lease still engages pose hold with torque ON.
        estop = client.post("/api/estop", json={"client_id": "bystander-phone"})
        assert estop.status_code == 200
        estop_status = estop.json()["status"]
        assert estop_status["mode"] == "estop_hold"
        assert estop_status["estop_active"] is True
        assert estop_status["torque_enabled"] is True

        # Non-lease holder cannot clear E-STOP; lease holder can.
        assert client.post("/api/estop/clear", json={"client_id": "bystander-phone"}).status_code == 409
        cleared = client.post("/api/estop/clear", json={"client_id": "iphone-1"})
        assert cleared.status_code == 200
        assert cleared.json()["status"]["mode"] == "idle"
        assert cleared.json()["status"]["estop_active"] is False

        # 4. Torque Off requires confirmed=True; re-enabling returns idle without jumping.
        rejected_torque = client.post(
            "/api/torque", json={"client_id": "iphone-1", "enabled": False, "confirmed": False}
        )
        assert rejected_torque.status_code in (400, 409)
        assert client.get("/api/status").json()["torque_enabled"] is True

        off_resp = client.post(
            "/api/torque", json={"client_id": "iphone-1", "enabled": False, "confirmed": True}
        )
        assert off_resp.status_code == 200
        assert off_resp.json()["status"]["mode"] == "torque_off"
        assert off_resp.json()["status"]["torque_enabled"] is False
        joints_before_enable = dict(off_resp.json()["status"]["joints_deg"])

        on_resp = client.post("/api/torque", json={"client_id": "iphone-1", "enabled": True})
        assert on_resp.status_code == 200
        assert on_resp.json()["status"]["mode"] == "idle"
        assert on_resp.json()["status"]["torque_enabled"] is True
        time.sleep(0.15)
        after_enable = client.get("/api/status").json()
        for joint in ALL_JOINT_NAMES:
            assert abs(after_enable["joints_deg"][joint] - joints_before_enable[joint]) < 0.5

        # 5. Smoothly return home via /api/home.
        home_resp = client.post("/api/home", json={"client_id": "iphone-1"})
        assert home_resp.status_code == 200
        homed = _wait_for_status(client, lambda s: s["mode"] == "idle")
        for idx, joint in enumerate(ALL_JOINT_NAMES):
            assert abs(homed["joints_deg"][joint] - config.safety.home_joints_deg[idx]) < 2.0


def test_e2e_policy_start_and_instant_manual_takeover(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    step_target = {
        "shoulder_pan": 12.0,
        "shoulder_lift": -8.0,
        "elbow_flex": 6.0,
        "wrist_flex": 0.0,
        "wrist_roll": 0.0,
        "gripper": 60.0,
    }

    def mock_policy(obs: dict[str, Any], task: str) -> dict[str, float]:
        assert "top_view" in obs
        assert task == "pick ball"
        return dict(step_target)

    runner = PolicyRunner(config, policy_fn=mock_policy)
    session = RemoteTeleopSession(config, policy_runner=runner)
    app = create_app(session, config, manage_lifecycle=True)

    with TestClient(app) as client:
        assert client.post("/api/lease/acquire", json={"client_id": "op-1"}).status_code == 200

        start_resp = client.post("/api/policy/start", json={"client_id": "op-1", "task": "pick ball"})
        assert start_resp.status_code == 200

        running = _wait_for_status(
            client, lambda s: s["mode"] == "policy" and s["policy"]["steps_executed"] >= 2
        )
        assert running["policy"]["running"] is True

        # Active joystick input over WS immediately interrupts policy -> teleop_ee.
        with client.websocket_connect("/ws?client_id=op-1") as ws:
            ws.receive_json()  # initial telemetry
            ws.send_json({"type": "ee", "active": True, "vx": 0.5, "vy": 0.0, "vz": 0.0})

            taken = _wait_for_status(
                client,
                lambda s: s["mode"] == "teleop_ee" and s["policy"]["takeover_occurred"] is True,
            )
            assert taken["policy"]["running"] is False
            ws.send_json({"type": "ee", "active": False})


@pytest.mark.dataset
def test_e2e_dataset_record_save_and_discard(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    pytest.importorskip("av")

    config = _make_config(tmp_path)
    session = RemoteTeleopSession(config)
    app = create_app(session, config, manage_lifecycle=True)

    with TestClient(app) as client:
        assert client.post("/api/lease/acquire", json={"client_id": "rec-op"}).status_code == 200

        # Record episode 1 and save it.
        start = client.post(
            "/api/record/start",
            json={"client_id": "rec-op", "task": "reach forward"},
        )
        assert start.status_code == 200

        with client.websocket_connect("/ws?client_id=rec-op") as ws:
            ws.receive_json()
            for _ in range(10):
                ws.send_json({"type": "ee", "active": True, "vx": 0.4})
                time.sleep(0.04)
            _wait_for_status(client, lambda s: s["recorder"]["episode_frames"] >= 4)
            ws.send_json({"type": "ee", "active": False})

        # Re-acquire after WS close.
        assert client.post("/api/lease/acquire", json={"client_id": "rec-op"}).status_code == 200
        save = client.post("/api/record/save", json={"client_id": "rec-op"})
        assert save.status_code == 200

        saved = _wait_for_status(
            client,
            lambda s: (not s["recorder"]["busy"]) and s["recorder"]["episodes_saved"] == 1,
            timeout_s=15.0,
        )
        assert saved["recorder"]["last_error"] is None
        dataset_dir = tmp_path / "datasets" / config.dataset_repo_id
        assert dataset_dir.is_dir()
        # Episode must already be finalized and readable on disk before session.stop().
        from lerobot.datasets import LeRobotDataset

        ds = LeRobotDataset(config.dataset_repo_id, root=dataset_dir)
        assert ds.meta.total_episodes == 1

        # Record episode 2 and discard it.
        start2 = client.post(
            "/api/record/start",
            json={"client_id": "rec-op", "task": "discard me"},
        )
        assert start2.status_code == 200
        _wait_for_status(client, lambda s: s["recorder"]["episode_frames"] >= 2)
        discard = client.post("/api/record/discard", json={"client_id": "rec-op"})
        assert discard.status_code == 200
        after_discard = client.get("/api/status").json()
        assert after_discard["recorder"]["recording"] is False
        assert after_discard["recorder"]["episode_frames"] == 0
        assert after_discard["recorder"]["episodes_saved"] == 1


def test_sigint_with_open_mjpeg_stream_exits_cleanly() -> None:
    import json
    import signal
    import subprocess
    import sys
    import urllib.request

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lerobot.scripts.lerobot_remote_teleop",
            "--dry-run",
            "--host",
            "127.0.0.1",
            "--http-port",
            "18766",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    stream = None
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen("http://127.0.0.1:18766/api/status", timeout=1) as r:
                    data = json.loads(r.read())
                    if data.get("connected"):
                        break
            except Exception:
                time.sleep(0.2)
        else:
            raise AssertionError("Server did not start in time")

        stream = urllib.request.urlopen("http://127.0.0.1:18766/video/top_view", timeout=5)
        assert stream.read(64)
        proc.send_signal(signal.SIGINT)
        proc.communicate(timeout=6.0)
        assert proc.returncode == 0
    finally:
        if stream is not None:
            stream.close()
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
