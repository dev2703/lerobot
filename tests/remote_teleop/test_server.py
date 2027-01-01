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

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from lerobot.remote_teleop.config import ALL_JOINT_NAMES, RemoteTeleopConfig  # noqa: E402
from lerobot.remote_teleop.protocol import (  # noqa: E402
    ControlMode,
    PolicyStatus,
    RecorderStatus,
    TelemetrySnapshot,
    TeleopEECommand,
    TeleopJointsCommand,
)
from lerobot.remote_teleop.server import create_app  # noqa: E402

# Minimal valid 1x1 black JFIF JPEG frame (starts with SOI \xff\xd8, ends with EOI \xff\xd9).
MINIMAL_JPEG = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c"
    b"\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c"
    b"\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342"
    b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
    b"\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00"
    b"\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b"
    b"\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xfb\xd2\x8a(\x03\xff\xd9"
)


class FakeSessionController:
    """In-memory SessionController implementation for FastAPI server unit tests."""

    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.lease_holder: str | None = None
        self.mode = ControlMode.IDLE
        self.estop_active = False
        self.torque_enabled = True
        self.cameras = ["top_view", "wrist_view"]
        self.joints_deg: dict[str, float] = dict.fromkeys(ALL_JOINT_NAMES, 0.0)
        self.joints_deg["gripper"] = 50.0
        self.recorder = RecorderStatus(repo_id="local/test_ds", task="pick cube")
        self.policy = PolicyStatus()
        self.ee_commands: list[tuple[str, TeleopEECommand]] = []
        self.joint_commands: list[tuple[str, TeleopJointsCommand]] = []
        self.disconnected_clients: list[str] = []
        self.estop_callers: list[str | None] = []
        self.home_calls = 0
        self.push_calls = 0

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def get_status(self) -> TelemetrySnapshot:
        return TelemetrySnapshot(
            mode=self.mode,
            dry_run=True,
            connected=True,
            torque_enabled=self.torque_enabled,
            estop_active=self.estop_active,
            control_hz=30.0,
            lease_holder=self.lease_holder,
            cameras=list(self.cameras),
            joints_deg=dict(self.joints_deg),
            ee_pose=[0.2, 0.0, 0.15, 0.0, 10.0, 0.0],
            recorder=self.recorder,
            policy=self.policy,
            server_ts_ms=123456.0,
        )

    def get_latest_jpeg(self, cam_name: str) -> bytes | None:
        if cam_name in self.cameras:
            return MINIMAL_JPEG
        return None

    def list_cameras(self) -> list[str]:
        return list(self.cameras)

    def acquire_lease(self, client_id: str, force: bool = False) -> tuple[bool, str | None]:
        if self.lease_holder is None or self.lease_holder == client_id or force:
            self.lease_holder = client_id
            return True, self.lease_holder
        return False, self.lease_holder

    def release_lease(self, client_id: str) -> None:
        if self.lease_holder == client_id:
            self.lease_holder = None

    def has_lease(self, client_id: str) -> bool:
        return self.lease_holder == client_id

    def submit_ee_command(self, client_id: str, cmd: TeleopEECommand) -> bool:
        self.ee_commands.append((client_id, cmd))
        return self.has_lease(client_id)

    def submit_joints_command(self, client_id: str, cmd: TeleopJointsCommand) -> bool:
        self.joint_commands.append((client_id, cmd))
        return self.has_lease(client_id)

    def on_client_disconnect(self, client_id: str) -> None:
        self.disconnected_clients.append(client_id)
        if self.lease_holder == client_id:
            self.lease_holder = None

    def trigger_estop(self, client_id: str | None = None) -> TelemetrySnapshot:
        self.estop_callers.append(client_id)
        self.estop_active = True
        self.mode = ControlMode.ESTOP_HOLD
        return self.get_status()

    def clear_estop(self, client_id: str) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required to clear E-STOP"
        self.estop_active = False
        self.mode = ControlMode.IDLE
        return True, "E-STOP cleared"

    def set_torque(self, client_id: str, enabled: bool, confirmed: bool = False) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required"
        if not enabled and not confirmed:
            return False, "Confirmation required"
        self.torque_enabled = enabled
        self.mode = ControlMode.IDLE if enabled else ControlMode.TORQUE_OFF
        return True, "Torque updated"

    def go_home(self, client_id: str) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required"
        self.home_calls += 1
        self.mode = ControlMode.HOMING
        return True, "Homing started"

    def record_start(
        self, client_id: str, task: str | None = None, repo_id: str | None = None
    ) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required"
        self.recorder.recording = True
        if task:
            self.recorder.task = task
        if repo_id:
            self.recorder.repo_id = repo_id
        return True, "Recording started"

    def record_save(self, client_id: str) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required"
        self.recorder.recording = False
        self.recorder.episodes_saved += 1
        return True, "Episode saved"

    def record_discard(self, client_id: str) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required"
        self.recorder.recording = False
        self.recorder.episode_frames = 0
        return True, "Episode discarded"

    def record_push_to_hub(self, client_id: str) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required"
        self.push_calls += 1
        self.recorder.last_push_status = "Push started"
        return True, "Push started"

    def policy_load(self, client_id: str, policy_path: str) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required"
        self.policy.loaded = True
        self.policy.policy_path = policy_path
        self.policy.policy_type = "act"
        self.policy.device = "cpu"
        return True, "Policy loaded"

    def policy_start(self, client_id: str, task: str | None = None) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required"
        self.policy.running = True
        if task:
            self.policy.task = task
        self.mode = ControlMode.POLICY
        return True, "Policy started"

    def policy_stop(self, client_id: str) -> tuple[bool, str]:
        if not self.has_lease(client_id):
            return False, "Lease required"
        self.policy.running = False
        self.mode = ControlMode.IDLE
        return True, "Policy stopped"


def test_pwa_static_assets() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig(dry_run=True))
    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "apple-mobile-web-app-capable" in index_resp.text
        assert "viewport-fit=cover" in index_resp.text
        assert "manifest.json" in index_resp.text

        manifest_resp = client.get("/manifest.json")
        assert manifest_resp.status_code == 200
        manifest = manifest_resp.json()
        assert manifest["short_name"] == "SO-101"
        assert manifest["display"] == "standalone"

        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/style.css").status_code == 200


def test_lifespan_manage_lifecycle_flag() -> None:
    session_no_manage = FakeSessionController()
    app_default = create_app(session_no_manage, RemoteTeleopConfig())
    with TestClient(app_default):
        assert session_no_manage.started is False
    assert session_no_manage.stopped is False

    session_managed = FakeSessionController()
    app_managed = create_app(session_managed, RemoteTeleopConfig(), manage_lifecycle=True)
    with TestClient(app_managed):
        assert session_managed.started is True
        assert session_managed.stopped is False
    assert session_managed.stopped is True


def test_pin_auth_enforcement_http_and_ws() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig(pin="4242"))
    with TestClient(app) as client:
        # PWA shell and auth check remain accessible without PIN
        assert client.get("/").status_code == 200
        assert client.get("/manifest.json").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        check_missing = client.get("/api/auth/check")
        assert check_missing.status_code == 200
        assert check_missing.json() == {"pin_required": True, "authorized": False}

        # Missing or wrong PIN rejected with 401
        assert client.get("/api/status").status_code == 401
        assert client.get("/api/status", headers={"X-Teleop-Pin": "0000"}).status_code == 401
        assert client.post("/api/estop").status_code == 401
        assert client.get("/video/top_view").status_code == 401

        # Header or query PIN accepted
        assert client.get("/api/status", headers={"X-Teleop-Pin": "4242"}).status_code == 200
        assert client.get("/api/status?pin=4242").status_code == 200
        check_ok = client.get("/api/auth/check", headers={"X-Teleop-Pin": "4242"})
        assert check_ok.json() == {"pin_required": True, "authorized": True}

        # WebSocket rejects invalid PIN with close code 4401
        with pytest.raises(WebSocketDisconnect) as exc_info, client.websocket_connect("/ws?pin=wrong") as ws:
            ws.receive_json()
        assert exc_info.value.code == 4401


def test_estop_bypasses_lease_and_torque_requires_confirmation() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig())
    with TestClient(app) as client:
        # Client A holds lease
        assert client.post("/api/lease/acquire", json={"client_id": "client_a"}).status_code == 200

        # Client B can still trigger E-STOP without holding lease
        estop_resp = client.post("/api/estop", json={"client_id": "client_b"})
        assert estop_resp.status_code == 200
        assert estop_resp.json()["ok"] is True
        assert estop_resp.json()["status"]["estop_active"] is True
        assert session.estop_callers[-1] == "client_b"

        # Empty body E-STOP also works
        assert client.post("/api/estop").status_code == 200

        # Torque off without confirmed=True is rejected with 400
        bad_torque = client.post(
            "/api/torque",
            json={"client_id": "client_a", "enabled": False, "confirmed": False},
        )
        assert bad_torque.status_code == 400
        assert session.torque_enabled is True

        # Torque off with confirmed=True succeeds
        ok_torque = client.post(
            "/api/torque",
            json={"client_id": "client_a", "enabled": False, "confirmed": True},
        )
        assert ok_torque.status_code == 200
        assert ok_torque.json()["status"]["torque_enabled"] is False


def test_lease_acquire_conflict_force_and_release() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig())
    with TestClient(app) as client:
        r1 = client.post("/api/lease/acquire", json={"client_id": "phone_1"})
        assert r1.status_code == 200
        assert r1.json()["lease_holder"] == "phone_1"

        # Second client blocked with 409
        r2 = client.post("/api/lease/acquire", json={"client_id": "phone_2", "force": False})
        assert r2.status_code == 409
        assert r2.json()["ok"] is False
        assert r2.json()["lease_holder"] == "phone_1"

        # Force takeover succeeds
        r3 = client.post("/api/lease/acquire", json={"client_id": "phone_2", "force": True})
        assert r3.status_code == 200
        assert r3.json()["lease_holder"] == "phone_2"

        # Release frees lease
        rel = client.post("/api/lease/release", json={"client_id": "phone_2"})
        assert rel.status_code == 200
        assert rel.json()["status"]["lease_holder"] is None


def test_home_clear_estop_record_and_policy_endpoints() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig())
    with TestClient(app) as client:
        # Unleased caller is rejected with 409
        assert client.post("/api/home", json={"client_id": "c1"}).status_code == 409

        assert client.post("/api/lease/acquire", json={"client_id": "c1"}).status_code == 200

        # Home & E-STOP clear
        assert client.post("/api/home", json={"client_id": "c1"}).status_code == 200
        assert session.home_calls == 1
        client.post("/api/estop", json={"client_id": "c1"})
        clr = client.post("/api/estop/clear", json={"client_id": "c1"})
        assert clr.status_code == 200
        assert clr.json()["status"]["estop_active"] is False

        # Recording lifecycle
        r_start = client.post(
            "/api/record/start",
            json={"client_id": "c1", "task": "stack blocks", "repo_id": "user/blocks"},
        )
        assert r_start.status_code == 200
        assert r_start.json()["status"]["recorder"]["recording"] is True
        assert r_start.json()["status"]["recorder"]["task"] == "stack blocks"

        r_save = client.post("/api/record/save", json={"client_id": "c1"})
        assert r_save.status_code == 200
        assert r_save.json()["status"]["recorder"]["episodes_saved"] == 1

        assert client.post("/api/record/discard", json={"client_id": "c1"}).status_code == 200
        assert client.post("/api/record/push", json={"client_id": "c1"}).status_code == 200
        assert session.push_calls == 1

        # Policy lifecycle + blank path validation
        p_blank = client.post("/api/policy/load", json={"client_id": "c1", "policy_path": "   "})
        assert p_blank.status_code == 400

        p_load = client.post("/api/policy/load", json={"client_id": "c1", "policy_path": "org/so101_act"})
        assert p_load.status_code == 200
        assert p_load.json()["status"]["policy"]["loaded"] is True

        p_start = client.post("/api/policy/start", json={"client_id": "c1", "task": "grab cup"})
        assert p_start.status_code == 200
        assert p_start.json()["status"]["policy"]["running"] is True

        p_stop = client.post("/api/policy/stop", json={"client_id": "c1"})
        assert p_stop.status_code == 200
        assert p_stop.json()["status"]["policy"]["running"] is False


def test_mjpeg_video_stream_and_unknown_camera() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig(stream_fps=20.0))
    with TestClient(app) as client:
        assert client.get("/video/unknown").status_code == 404

        with client.stream("GET", "/video/top_view") as resp:
            assert resp.status_code == 200
            assert "multipart/x-mixed-replace" in resp.headers["content-type"]
            assert "no-store" in resp.headers["cache-control"]

            buf = b""
            for chunk in resp.iter_bytes():
                buf += chunk
                if b"\xff\xd9" in buf:
                    break

            assert b"--frame\r\nContent-Type: image/jpeg" in buf
            soi = buf.index(b"\xff\xd8")
            eoi = buf.index(b"\xff\xd9", soi) + 2
            assert buf[soi:eoi] == MINIMAL_JPEG


def test_websocket_telemetry_ping_commands_and_disconnect() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig())
    with TestClient(app) as client:
        assert client.post("/api/lease/acquire", json={"client_id": "ios_1"}).status_code == 200

        with client.websocket_connect("/ws?client_id=ios_1") as ws:
            first = ws.receive_json()
            assert first["type"] == "telemetry"
            assert first["data"]["lease_holder"] == "ios_1"

            # Ping / pong RTT
            ws.send_json({"type": "ping", "t": 999.5})
            pong = None
            for _ in range(5):
                msg = ws.receive_json()
                if msg.get("type") == "pong":
                    pong = msg
                    break
            assert pong == {"type": "pong", "t": 999.5}

            # Malformed JSON is ignored without dropping socket
            ws.send_text("{not valid json")

            # EE and joints commands forwarded to session
            ws.send_json({"type": "ee", "active": True, "vx": 0.5, "vy": -0.25, "speed_scale": 1.5})
            ws.send_json({"type": "joints", "active": True, "targets_deg": {"shoulder_pan": 15.0}})

            # E-STOP via WS
            ws.send_json({"type": "estop"})
            estop_msg = None
            for _ in range(5):
                msg = ws.receive_json()
                if msg.get("type") == "telemetry" and msg["data"].get("estop_active"):
                    estop_msg = msg
                    break
            assert estop_msg is not None
            assert estop_msg["data"]["mode"] == ControlMode.ESTOP_HOLD.value

        assert "ios_1" in session.disconnected_clients
        assert session.lease_holder is None
        assert len(session.ee_commands) == 1
        assert session.ee_commands[0][0] == "ios_1"
        assert session.ee_commands[0][1].vx == 0.5
        assert len(session.joint_commands) == 1
        assert session.joint_commands[0][1].targets_deg == {"shoulder_pan": 15.0}


def test_cross_origin_ws_rejected() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig())
    with TestClient(app) as client:
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/ws?client_id=evil", headers={"origin": "http://evil.example"}) as ws,
        ):
            ws.receive_json()
        assert exc_info.value.code == 4403


def test_pin_rate_limit_and_docs_hidden() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig(pin="secret"))
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        for _ in range(10):
            assert client.get("/api/status", headers={"X-Teleop-Pin": "bad"}).status_code == 401
        assert client.get("/api/status", headers={"X-Teleop-Pin": "bad"}).status_code == 429
        assert client.get("/api/status", headers={"X-Teleop-Pin": "secret"}).status_code == 429


def test_stale_ws_disconnect_keeps_reconnected_lease() -> None:
    session = FakeSessionController()
    app = create_app(session, RemoteTeleopConfig())
    with TestClient(app) as client:
        assert client.post("/api/lease/acquire", json={"client_id": "ios_1"}).status_code == 200
        with client.websocket_connect("/ws?client_id=ios_1") as old_ws:
            old_ws.receive_json()
            with client.websocket_connect("/ws?client_id=ios_1") as new_ws:
                new_ws.receive_json()
                old_ws.close()
                assert session.lease_holder == "ios_1"
                assert "ios_1" not in session.disconnected_clients
        assert session.lease_holder is None
        assert "ios_1" in session.disconnected_clients


def test_estop_not_blocked_by_slow_record_start() -> None:
    import threading
    import time

    entered = threading.Event()
    release = threading.Event()
    session = FakeSessionController()

    def slow_record_start(
        client_id: str, task: str | None = None, repo_id: str | None = None
    ) -> tuple[bool, str]:
        entered.set()
        release.wait(timeout=3.0)
        return True, "done"

    session.record_start = slow_record_start  # type: ignore[method-assign]
    app = create_app(session, RemoteTeleopConfig())
    with TestClient(app) as client:
        assert client.post("/api/lease/acquire", json={"client_id": "op"}).status_code == 200
        t = threading.Thread(
            target=lambda: client.post("/api/record/start", json={"client_id": "op"}),
            daemon=True,
        )
        t.start()
        assert entered.wait(timeout=2.0)
        t0 = time.monotonic()
        resp = client.post("/api/estop", json={"client_id": "bystander"})
        elapsed = time.monotonic() - t0
        release.set()
        t.join(timeout=3.0)
        assert resp.status_code == 200
        assert resp.json()["status"]["estop_active"] is True
        assert elapsed < 1.0
