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

"""FastAPI HTTP, MJPEG streaming, and WebSocket server for remote SO-101 teleop."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lerobot.utils.import_utils import _fastapi_available, _uvicorn_available, require_package

from .config import RemoteTeleopConfig
from .protocol import SessionController, TeleopEECommand, TeleopJointsCommand

if TYPE_CHECKING or _fastapi_available:
    from fastapi import (
        Body,
        Depends,
        FastAPI,
        Header,
        HTTPException,
        Query,
        Request,
        WebSocket,
        WebSocketDisconnect,
        status,
    )
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

if TYPE_CHECKING or _uvicorn_available:
    import uvicorn


STATIC_DIR = Path(__file__).resolve().parent / "static"


if TYPE_CHECKING or _fastapi_available:

    class _ClientRequest(BaseModel):
        """Request payload carrying a required client identifier."""

        client_id: str

    class _OptionalClientRequest(BaseModel):
        """Request payload carrying an optional client identifier."""

        client_id: str | None = None

    class _LeaseAcquireRequest(BaseModel):
        """Request payload for acquiring or stealing the control lease."""

        client_id: str
        force: bool = False

    class _TorqueRequest(BaseModel):
        """Request payload for enabling or disabling motor torque."""

        client_id: str
        enabled: bool
        confirmed: bool = False

    class _RecordStartRequest(BaseModel):
        """Request payload for starting a new dataset episode recording."""

        client_id: str
        task: str | None = None
        repo_id: str | None = None

    class _PolicyLoadRequest(BaseModel):
        """Request payload for loading a local or Hub policy checkpoint."""

        client_id: str
        policy_path: str

    class _PolicyStartRequest(BaseModel):
        """Request payload for starting policy rollout execution."""

        client_id: str
        task: str | None = None


def _is_pin_authorized(expected_pin: str, provided_pin: str | None) -> bool:
    """Validate an optional access PIN in constant time."""
    if not expected_pin:
        return True
    if provided_pin is None:
        return False
    return hmac.compare_digest(provided_pin.encode("utf-8"), expected_pin.encode("utf-8"))


def _resolve_client_id(raw_client_id: str | None) -> str:
    """Normalize a client identifier or generate a unique fallback ID."""
    if raw_client_id is not None:
        stripped = raw_client_id.strip()
        if stripped:
            return stripped
    return f"ws-{uuid.uuid4().hex[:12]}"


def create_app(
    session: SessionController,
    config: RemoteTeleopConfig,
    manage_lifecycle: bool = False,
) -> FastAPI:
    """Build the FastAPI application serving the PWA, MJPEG feeds, REST API, and WebSocket.

    Args:
        session: Thread-safe session controller managing the robot, IK, recorder, and policy.
        config: Remote teleop server and streaming configuration.
        manage_lifecycle: When True, call ``session.start()`` on app startup and ``session.stop()`` on
            shutdown. Defaults to False so CLI and test callers manage lifecycle explicitly.

    Returns:
        Configured FastAPI application instance.
    """
    require_package("fastapi", extra="remote_teleop")
    expected_pin = config.pin or ""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Manage optional session lifecycle hooks around FastAPI startup and shutdown."""
        if manage_lifecycle:
            session.start()
        try:
            yield
        finally:
            if manage_lifecycle:
                session.stop()

    app = FastAPI(title="SO-101 Remote Teleop", lifespan=lifespan)

    def _extract_pin(
        x_teleop_pin: str | None = Header(default=None, alias="X-Teleop-Pin"),
        pin: str | None = Query(default=None),
    ) -> str | None:
        """Extract the access PIN from the ``X-Teleop-Pin`` header or ``pin`` query parameter."""
        return x_teleop_pin if x_teleop_pin else pin

    def _require_auth(provided_pin: str | None = Depends(_extract_pin)) -> None:
        """Reject unauthorized HTTP requests with HTTP 401 when PIN auth is enabled."""
        if not _is_pin_authorized(expected_pin, provided_pin):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing access PIN",
            )

    def _action_response(
        ok: bool,
        message: str,
        *,
        status_code: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> JSONResponse:
        """Build a standardized REST action response containing current session status."""
        code = status_code if status_code is not None else (200 if ok else 409)
        payload: dict[str, Any] = {
            "ok": ok,
            "message": message,
            "status": session.get_status().to_dict(),
        }
        if extra:
            payload.update(extra)
        return JSONResponse(status_code=code, content=payload)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        """Serve the mobile PWA entry page without caching."""
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/manifest.json", include_in_schema=False)
    async def serve_manifest() -> FileResponse:
        """Serve the PWA web application manifest."""
        return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")

    @app.get("/api/auth/check")
    async def auth_check(provided_pin: str | None = Depends(_extract_pin)) -> dict[str, bool]:
        """Return whether a PIN is required and whether the caller is authorized."""
        return {
            "pin_required": bool(expected_pin),
            "authorized": _is_pin_authorized(expected_pin, provided_pin),
        }

    @app.get("/api/status", dependencies=[Depends(_require_auth)])
    async def get_status() -> dict[str, Any]:
        """Return the latest telemetry snapshot."""
        return session.get_status().to_dict()

    @app.post("/api/lease/acquire", dependencies=[Depends(_require_auth)])
    async def lease_acquire(body: _LeaseAcquireRequest) -> JSONResponse:
        """Acquire the single-operator control lease, optionally forcing a takeover."""
        client_id = body.client_id.strip()
        if not client_id:
            return _action_response(False, "client_id must not be blank", status_code=400)
        acquired, holder = session.acquire_lease(client_id, force=body.force)
        if acquired:
            return _action_response(
                True,
                "Control lease acquired",
                extra={"lease_holder": holder},
            )
        return _action_response(
            False,
            f"Control lease currently held by {holder}",
            status_code=409,
            extra={"lease_holder": holder},
        )

    @app.post("/api/lease/release", dependencies=[Depends(_require_auth)])
    async def lease_release(body: _ClientRequest) -> JSONResponse:
        """Release the control lease if held by the requesting client."""
        client_id = body.client_id.strip()
        if not client_id:
            return _action_response(False, "client_id must not be blank", status_code=400)
        session.release_lease(client_id)
        return _action_response(True, "Control lease released")

    @app.post("/api/estop", dependencies=[Depends(_require_auth)])
    async def estop(body: _OptionalClientRequest | None = Body(default=None)) -> JSONResponse:
        """Engage E-STOP pose hold unconditionally regardless of lease ownership."""
        client_id = body.client_id if body is not None else None
        snap = session.trigger_estop(client_id)
        return JSONResponse(
            status_code=200,
            content={"ok": True, "message": "E-STOP engaged", "status": snap.to_dict()},
        )

    @app.post("/api/estop/clear", dependencies=[Depends(_require_auth)])
    async def estop_clear(body: _ClientRequest) -> JSONResponse:
        """Clear E-STOP pose hold if the caller holds the control lease."""
        ok, msg = session.clear_estop(body.client_id)
        return _action_response(ok, msg)

    @app.post("/api/torque", dependencies=[Depends(_require_auth)])
    async def set_torque(body: _TorqueRequest) -> JSONResponse:
        """Enable or disable motor torque (disabling requires explicit confirmation)."""
        if not body.enabled and not body.confirmed:
            return _action_response(
                False,
                "Disabling motor torque requires confirmed=true",
                status_code=400,
            )
        ok, msg = session.set_torque(body.client_id, body.enabled, confirmed=body.confirmed)
        return _action_response(ok, msg)

    @app.post("/api/home", dependencies=[Depends(_require_auth)])
    async def go_home(body: _ClientRequest) -> JSONResponse:
        """Move the robot smoothly to its configured home joint pose."""
        ok, msg = session.go_home(body.client_id)
        return _action_response(ok, msg)

    @app.post("/api/record/start", dependencies=[Depends(_require_auth)])
    async def record_start(body: _RecordStartRequest) -> JSONResponse:
        """Start recording a new dataset episode."""
        ok, msg = session.record_start(body.client_id, task=body.task, repo_id=body.repo_id)
        return _action_response(ok, msg)

    @app.post("/api/record/save", dependencies=[Depends(_require_auth)])
    async def record_save(body: _ClientRequest) -> JSONResponse:
        """Stop and save the active dataset episode to disk."""
        ok, msg = session.record_save(body.client_id)
        return _action_response(ok, msg)

    @app.post("/api/record/discard", dependencies=[Depends(_require_auth)])
    async def record_discard(body: _ClientRequest) -> JSONResponse:
        """Stop and discard the active dataset episode buffer."""
        ok, msg = session.record_discard(body.client_id)
        return _action_response(ok, msg)

    @app.post("/api/record/push", dependencies=[Depends(_require_auth)])
    async def record_push(body: _ClientRequest) -> JSONResponse:
        """Push the recorded local dataset to Hugging Face Hub."""
        ok, msg = session.record_push_to_hub(body.client_id)
        return _action_response(ok, msg)

    @app.post("/api/policy/load", dependencies=[Depends(_require_auth)])
    async def policy_load(body: _PolicyLoadRequest) -> JSONResponse:
        """Load a local or Hub policy checkpoint in the background."""
        policy_path = body.policy_path.strip()
        if not policy_path:
            return _action_response(False, "policy_path must not be blank", status_code=400)
        ok, msg = session.policy_load(body.client_id, policy_path)
        return _action_response(ok, msg)

    @app.post("/api/policy/start", dependencies=[Depends(_require_auth)])
    async def policy_start(body: _PolicyStartRequest) -> JSONResponse:
        """Start executing the loaded policy on the arm."""
        ok, msg = session.policy_start(body.client_id, task=body.task)
        return _action_response(ok, msg)

    @app.post("/api/policy/stop", dependencies=[Depends(_require_auth)])
    async def policy_stop(body: _ClientRequest) -> JSONResponse:
        """Stop executing the running policy."""
        ok, msg = session.policy_stop(body.client_id)
        return _action_response(ok, msg)

    @app.get("/video/{cam_name}", dependencies=[Depends(_require_auth)])
    async def stream_video(cam_name: str, request: Request) -> StreamingResponse:
        """Stream live multipart MJPEG frames for a configured camera feed."""
        if cam_name not in session.list_cameras():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown camera: {cam_name}")

        interval = 1.0 / max(config.stream_fps, 1.0)

        async def frame_generator() -> AsyncIterator[bytes]:
            """Yield multipart JPEG chunks until the client disconnects."""
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    frame = session.get_latest_jpeg(cam_name)
                    if frame:
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(frame)).encode("ascii") + b"\r\n\r\n"
                        )
                        yield header + frame + b"\r\n"
                        await asyncio.sleep(interval)
                    else:
                        await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.websocket("/ws")
    async def websocket_endpoint(
        websocket: WebSocket,
        client_id: str | None = Query(default=None),
        pin: str | None = Query(default=None),
    ) -> None:
        """Bidirectional WebSocket for 10 Hz telemetry and real-time teleop/E-STOP commands."""
        await websocket.accept()
        if not _is_pin_authorized(expected_pin, pin):
            await websocket.close(code=4401, reason="Invalid or missing PIN")
            return

        resolved_id = _resolve_client_id(client_id)
        send_lock = asyncio.Lock()

        async def telemetry_sender() -> None:
            """Push telemetry snapshots at 10 Hz while the socket remains open."""
            try:
                while True:
                    async with send_lock:
                        await websocket.send_json(
                            {"type": "telemetry", "data": session.get_status().to_dict()}
                        )
                    await asyncio.sleep(0.1)
            except asyncio.CancelledError:
                return
            except Exception:
                return

        telemetry_task = asyncio.create_task(telemetry_sender())
        try:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_type = msg.get("type")
                if msg_type == "ping":
                    async with send_lock:
                        await websocket.send_json({"type": "pong", "t": msg.get("t")})
                elif msg_type == "ee":
                    cmd_ee = TeleopEECommand.from_dict(msg)
                    session.submit_ee_command(resolved_id, cmd_ee)
                elif msg_type == "joints":
                    cmd_joints = TeleopJointsCommand.from_dict(msg)
                    session.submit_joints_command(resolved_id, cmd_joints)
                elif msg_type == "estop":
                    snap = session.trigger_estop(resolved_id)
                    async with send_lock:
                        await websocket.send_json({"type": "telemetry", "data": snap.to_dict()})
        except WebSocketDisconnect:
            pass
        finally:
            telemetry_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await telemetry_task
            session.on_client_disconnect(resolved_id)

    return app


def run_server(session: SessionController, config: RemoteTeleopConfig) -> None:
    """Run the remote teleop FastAPI server via Uvicorn.

    Args:
        session: Active session controller managed by the caller.
        config: Server host, port, and streaming settings.
    """
    require_package("uvicorn", extra="remote_teleop")
    app = create_app(session=session, config=config, manage_lifecycle=False)
    uvicorn.run(app, host=config.host, port=config.http_port, log_level="info")
