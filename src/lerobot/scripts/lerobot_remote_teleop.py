#!/usr/bin/env python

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

"""Launch the remote mobile PWA teleop, recording, and policy server for SO-101.

Example (simulated dry run):
    lerobot-remote-teleop --dry-run

Example (real SO-101 over Tailscale with PIN):
    lerobot-remote-teleop --port /dev/tty.usbmodem5A460814411 --robot-id aligned_follower --pin 1234
"""

from __future__ import annotations

import argparse
import logging
import signal
import socket
import sys
from collections.abc import Sequence
from types import FrameType

from lerobot.remote_teleop import (
    RemoteTeleopConfig,
    RemoteTeleopSession,
    SafetyConfig,
    resolve_urdf_path,
    run_server,
)


def _normalize_cam(value: str | None) -> str | None:
    """Map ``"none"`` or empty camera flags to ``None``."""
    if value is None:
        return None
    stripped = value.strip()
    if stripped == "" or stripped.lower() == "none":
        return None
    return stripped


def _detect_lan_ip() -> str:
    """Best-effort detection of the host's primary outbound LAN IP."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            ip: str = sock.getsockname()[0]
            return ip
    except OSError:
        return "127.0.0.1"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for ``lerobot-remote-teleop``."""
    defaults = RemoteTeleopConfig()
    safety_defaults = SafetyConfig()

    parser = argparse.ArgumentParser(
        prog="lerobot-remote-teleop",
        description="Remote mobile PWA teleoperation, dataset recording, and policy console for SO-101.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with a simulated SO-101 arm and synthetic camera feeds (no hardware needed).",
    )
    parser.add_argument(
        "--port",
        dest="robot_port",
        default=defaults.robot_port,
        help=f"Serial port for the SO-101 follower arm (default: {defaults.robot_port}).",
    )
    parser.add_argument(
        "--robot-id",
        default=defaults.robot_id,
        help=f"Calibration identifier for the follower arm (default: {defaults.robot_id}).",
    )
    parser.add_argument(
        "--urdf",
        dest="urdf_path",
        default=defaults.urdf_path,
        help="Path to the SO-101 URDF file (auto-detected if omitted).",
    )
    parser.add_argument(
        "--host",
        default=defaults.host,
        help=f"Network interface to bind the HTTP/WS server to (default: {defaults.host}).",
    )
    parser.add_argument(
        "--http-port",
        type=int,
        default=defaults.http_port,
        help=f"TCP port for the web app, API, MJPEG streams, and WebSocket (default: {defaults.http_port}).",
    )
    parser.add_argument(
        "--pin",
        default=defaults.pin,
        help="Optional access PIN required on protected HTTP and WebSocket endpoints.",
    )
    parser.add_argument(
        "--top-cam",
        default=defaults.top_cam,
        help="OpenCV index/path for top_view camera, or 'none' to disable (default: 0).",
    )
    parser.add_argument(
        "--wrist-cam",
        default=defaults.wrist_cam,
        help="OpenCV index/path for wrist camera, or 'none' to disable (default: 1).",
    )
    parser.add_argument("--cam-width", type=int, default=defaults.cam_width)
    parser.add_argument("--cam-height", type=int, default=defaults.cam_height)
    parser.add_argument("--cam-fps", type=int, default=defaults.cam_fps)
    parser.add_argument("--stream-width", type=int, default=defaults.stream_width)
    parser.add_argument("--stream-height", type=int, default=defaults.stream_height)
    parser.add_argument("--stream-fps", type=float, default=defaults.stream_fps)
    parser.add_argument("--stream-jpeg-quality", type=int, default=defaults.stream_jpeg_quality)
    parser.add_argument("--control-hz", type=float, default=defaults.control_hz)
    parser.add_argument(
        "--dataset-repo-id",
        default=defaults.dataset_repo_id,
        help=f"Default LeRobot dataset repo ID (default: {defaults.dataset_repo_id}).",
    )
    parser.add_argument(
        "--dataset-root",
        default=defaults.dataset_root,
        help="Optional root directory override for locally recorded datasets.",
    )
    parser.add_argument(
        "--task",
        dest="default_task",
        default=defaults.default_task,
        help=f"Default task description for recording/policy (default: {defaults.default_task!r}).",
    )
    parser.add_argument(
        "--policy-path",
        default=defaults.policy_path,
        help="Optional local checkpoint path or HF Hub repo ID to load asynchronously at startup.",
    )
    parser.add_argument(
        "--policy-device",
        default=defaults.policy_device,
        help="Optional Torch device override for policy inference (e.g. mps, cuda, cpu).",
    )
    parser.add_argument(
        "--watchdog-timeout-s",
        type=float,
        default=safety_defaults.watchdog_timeout_s,
        help=f"Dead-man command timeout in seconds (default: {safety_defaults.watchdog_timeout_s}).",
    )
    parser.add_argument(
        "--max-relative-target-deg",
        type=float,
        default=safety_defaults.max_relative_target_deg,
        help=(
            f"Per-command joint delta cap in degrees (default: {safety_defaults.max_relative_target_deg})."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> RemoteTeleopConfig:
    """Convert parsed CLI arguments into a ``RemoteTeleopConfig``."""
    safety = SafetyConfig(
        watchdog_timeout_s=args.watchdog_timeout_s,
        max_relative_target_deg=args.max_relative_target_deg,
    )
    pin: str | None = None
    if args.pin is not None:
        stripped_pin = args.pin.strip()
        if not stripped_pin:
            raise SystemExit("ERROR: --pin must not be blank or whitespace-only.")
        pin = stripped_pin
    return RemoteTeleopConfig(
        host=args.host,
        http_port=args.http_port,
        pin=pin,
        dry_run=bool(args.dry_run),
        robot_port=args.robot_port,
        robot_id=args.robot_id,
        urdf_path=args.urdf_path,
        top_cam=_normalize_cam(args.top_cam),
        wrist_cam=_normalize_cam(args.wrist_cam),
        cam_width=args.cam_width,
        cam_height=args.cam_height,
        cam_fps=args.cam_fps,
        stream_width=args.stream_width,
        stream_height=args.stream_height,
        stream_fps=args.stream_fps,
        stream_jpeg_quality=args.stream_jpeg_quality,
        control_hz=args.control_hz,
        dataset_repo_id=args.dataset_repo_id,
        dataset_root=args.dataset_root,
        default_task=args.default_task,
        policy_path=args.policy_path,
        policy_device=args.policy_device,
        safety=safety,
    )


def _print_banner(config: RemoteTeleopConfig, session: RemoteTeleopSession) -> None:
    """Print startup URLs, hardware mode, IK mode, and safety settings."""
    lan_ip = _detect_lan_ip()
    status = session.get_status()
    urdf = resolve_urdf_path(config.urdf_path)
    mode_label = (
        "DRY RUN (simulated arm + synthetic cameras)"
        if config.dry_run
        else f"HARDWARE ({config.robot_port}, id={config.robot_id})"
    )
    if status.using_fallback_ik:
        ik_label = "fallback simplified IK (pass --urdf to use SO-101 URDF)"
    else:
        ik_label = f"Placo URDF ({urdf})" if urdf is not None else "Placo URDF"
    pin_label = (
        "ENABLED"
        if config.pin
        else (
            "DISABLED (WARNING: binding non-loopback without --pin!)"
            if config.host not in ("127.0.0.1", "localhost", "::1")
            else "disabled (loopback only)"
        )
    )
    dataset_loc = config.dataset_root or "~/.cache/huggingface/lerobot"

    print(
        "\n".join(
            [
                "",
                "============================================================",
                "  LeRobot SO-101 Remote Mobile Teleop Server",
                "============================================================",
                f"  Local URL     : http://{lan_ip}:{config.http_port}",
                f"  Loopback URL  : http://127.0.0.1:{config.http_port}",
                f"  Tailscale URL : http://<your-tailscale-ip>:{config.http_port}",
                f"  Mode          : {mode_label}",
                f"  Cameras       : {', '.join(status.cameras) or 'none'}",
                f"  Kinematics    : {ik_label}",
                f"  PIN auth      : {pin_label}",
                f"  Control loop  : {config.control_hz:.0f} Hz (watchdog {config.safety.watchdog_timeout_s:.2f}s)",
                f"  Dataset       : {config.dataset_repo_id} (root: {dataset_loc})",
                f"  Startup policy: {config.policy_path or 'none (load anytime from Policy tab)'}",
                "============================================================",
                "  Tip: On iPhone Safari, open the URL -> Share -> Add to Home Screen.",
                "  Press Ctrl+C to stop cleanly.",
                "",
            ]
        ),
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``lerobot-remote-teleop`` CLI script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = config_from_args(args)
    session = RemoteTeleopSession(config)
    session.start()

    def _handle_termination(signum: int, _frame: FrameType | None) -> None:
        """Raise KeyboardInterrupt so the finally block stops the session and finalizes datasets."""
        raise KeyboardInterrupt(f"Received signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _handle_termination)

    try:
        _print_banner(config, session)
        run_server(session, config)
    except KeyboardInterrupt:
        print("\nShutting down remote teleop server...", flush=True)
    finally:
        session.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
