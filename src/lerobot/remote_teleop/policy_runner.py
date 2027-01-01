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

"""Load a trained policy and turn SO-101 observations into joint targets."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.utils.constants import OBS_STR

from .config import ALL_JOINT_NAMES, RemoteTeleopConfig
from .protocol import PolicyStatus

logger = logging.getLogger(__name__)

PolicyFn = Callable[[dict[str, Any], str], dict[str, float]]


def _select_device(requested: str | None) -> str:
    """Pick the requested device, else MPS, CUDA, or CPU in that order."""
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _policy_observation(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Convert ``"<joint>.pos"`` values and camera frames into policy observation keys."""
    frame = {f"{OBS_STR}.state": np.array([obs[f"{name}.pos"] for name in ALL_JOINT_NAMES], dtype=np.float32)}
    for key, value in obs.items():
        if isinstance(value, np.ndarray) and value.ndim == 3:
            frame[f"{OBS_STR}.images.{key}"] = np.ascontiguousarray(value)
    return frame


class PolicyRunner:
    """Run a policy one step at a time without ever blocking ``stop``.

    Inference holds its own lock, separate from the status lock, so stopping a rollout or reading the
    status stays immediate while a slow model is computing.
    """

    def __init__(self, config: RemoteTeleopConfig, policy_fn: PolicyFn | None = None) -> None:
        """Create an empty runner, or wrap an injected policy function.

        Args:
            config: Remote teleoperation settings.
            policy_fn: Callable mapping ``(observation, task)`` to joint targets, used instead of a
                checkpoint.
        """
        self._config = config
        self._policy_fn = policy_fn
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._policy: Any = None
        self._preprocessor: Any = None
        self._postprocessor: Any = None
        self._load_thread: threading.Thread | None = None
        self._loaded = policy_fn is not None
        self._loading = False
        self._running = False
        self._needs_reset = False
        self._rollout = 0
        self._policy_path: str | None = None
        self._policy_type: str | None = "mock" if policy_fn else None
        self._device: str | None = "cpu" if policy_fn else None
        self._task = config.default_task
        self._steps = 0
        self._takeover = False
        self._last_error: str | None = None

    def load_async(self, policy_path: str) -> tuple[bool, str]:
        """Load a checkpoint on a background thread.

        Args:
            policy_path: Local checkpoint directory or Hugging Face Hub repository ID.

        Returns:
            Tuple ``(accepted, message)``.
        """
        with self._lock:
            if self._policy_fn is not None:
                return False, "A policy function is already injected"
            if self._loading:
                return False, "Another policy is loading"
            if self._running:
                return False, "Stop the running policy first"
            if not policy_path:
                return False, "No policy path given"
            self._loading = True
            self._loaded = False
            self._policy_path = policy_path
            self._policy_type = None
            self._last_error = None
            self._load_thread = threading.Thread(
                target=self._load, args=(policy_path,), name="policy-load", daemon=True
            )
            self._load_thread.start()
        return True, f"Loading policy {policy_path}"

    def _load(self, policy_path: str) -> None:
        """Load the policy and its processors."""
        try:
            # Imported here so that teleoperation alone does not pay for the policy stack.
            from lerobot.configs import PreTrainedConfig
            from lerobot.policies import get_policy_class, make_pre_post_processors

            device = _select_device(self._config.policy_device)
            cfg = PreTrainedConfig.from_pretrained(policy_path)
            if cfg.use_peft:
                raise NotImplementedError(
                    "PEFT adapter checkpoints are not supported; merge the adapter first"
                )
            cfg.device = device
            cfg.pretrained_path = Path(policy_path)
            expected_cams = {
                key.removeprefix(f"{OBS_STR}.images.")
                for key in (cfg.input_features or {})
                if key.startswith(f"{OBS_STR}.images.")
            }
            configured_cams = {
                name
                for name, src in (("top_view", self._config.top_cam), ("wrist", self._config.wrist_cam))
                if src
            }
            missing_cams = sorted(expected_cams - configured_cams)
            if missing_cams:
                logger.warning(
                    "Policy expects camera(s) %s, which are not enabled (configured: %s)",
                    missing_cams,
                    sorted(configured_cams),
                )
            # `make_policy` needs dataset or env metadata, so load the checkpoint's own class directly.
            policy = get_policy_class(cfg.type).from_pretrained(policy_path, config=cfg)
            policy.to(device)
            policy.eval()
            preprocessor, postprocessor = make_pre_post_processors(
                cfg,
                pretrained_path=policy_path,
                preprocessor_overrides={"device_processor": {"device": device}},
            )
        except Exception as error:
            logger.exception("Could not load policy %s", policy_path)
            with self._lock:
                self._loading = False
                self._last_error = f"Could not load policy: {error}"
            return
        with self._inference_lock, self._lock:
            self._policy, self._preprocessor, self._postprocessor = policy, preprocessor, postprocessor
            self._policy_type = cfg.type
            self._device = device
            self._loading = False
            self._loaded = True

    def wait_until_loaded(self, timeout: float | None = None) -> bool:
        """Wait for a background load to finish.

        Args:
            timeout: Maximum seconds to wait, or None to wait indefinitely.

        Returns:
            True if a policy is ready.
        """
        if self._load_thread is not None:
            self._load_thread.join(timeout)
        return self._loaded

    def _try_reset(self) -> None:
        """Reset the policy state now if no inference is in flight, else before the next step."""
        if self._inference_lock.acquire(blocking=False):
            try:
                self._reset_if_needed()
            finally:
                self._inference_lock.release()

    def _reset_if_needed(self) -> None:
        """Reset policy and processor state. The caller holds the inference lock."""
        if not self._needs_reset:
            return
        self._needs_reset = False
        for component in (self._policy, self._preprocessor, self._postprocessor):
            if component is None:
                continue
            try:
                component.reset()
            except Exception:
                # Stopping and E-STOP run through here, so a faulty reset must not propagate.
                logger.exception("Could not reset %s", type(component).__name__)

    def start(self, task: str | None = None) -> tuple[bool, str]:
        """Begin a rollout with fresh policy state.

        Args:
            task: Task prompt; defaults to ``config.default_task``.

        Returns:
            Tuple ``(started, message)``.
        """
        with self._lock:
            if not self._loaded:
                return False, "No policy loaded"
            if self._running:
                return False, "Policy is already running"
            self._running = True
            self._rollout += 1
            self._task = task or self._config.default_task
            self._steps = 0
            self._takeover = False
            self._last_error = None
            self._needs_reset = True
        self._try_reset()
        return True, "Policy started"

    def stop(self, takeover: bool = False) -> None:
        """Stop the rollout without waiting for any inference in flight.

        Args:
            takeover: True when a human operator interrupted the policy.
        """
        with self._lock:
            if takeover and self._running:
                self._takeover = True
            self._running = False
            self._rollout += 1
            self._needs_reset = True
        self._try_reset()

    def step(self, obs: dict[str, Any], task: str | None = None) -> dict[str, float] | None:
        """Run one inference step.

        Args:
            obs: Observation holding ``"<joint>.pos"`` values and camera frames.
            task: Task prompt; defaults to the one given to ``start``.

        Returns:
            Joint targets keyed by name, or None if not running, stopped meanwhile, or failed.
        """
        with self._lock:
            if not self._running:
                return None
            rollout = self._rollout
            prompt = task or self._task
        try:
            with self._inference_lock:
                with self._lock:
                    if not self._running or rollout != self._rollout:
                        return None
                self._reset_if_needed()
                targets = self._infer(obs, prompt)
        except Exception as error:
            logger.exception("Policy inference failed")
            with self._lock:
                if rollout == self._rollout:
                    self._running = False
                    self._last_error = f"Policy inference failed: {error}"
            return None
        with self._lock:
            if not self._running or rollout != self._rollout:
                return None
            self._steps += 1
        return targets

    def _infer(self, obs: dict[str, Any], task: str) -> dict[str, float]:
        """Call the injected function or the loaded model and validate the result."""
        if self._policy_fn is not None:
            raw = self._policy_fn(obs, task)
            targets = {name.removesuffix(".pos"): float(value) for name, value in raw.items()}
        else:
            # Imported here because it pulls in the processor and policy stacks.
            from lerobot.common.control_utils import predict_action

            action = predict_action(
                _policy_observation(obs),
                self._policy,
                torch.device(self._device or "cpu"),
                self._preprocessor,
                self._postprocessor,
                use_amp=bool(self._policy.config.use_amp),
                task=task,
                robot_type="so_follower",
            )
            values = action.squeeze(0).to("cpu").tolist()
            if len(values) != len(ALL_JOINT_NAMES):
                raise ValueError(f"Expected {len(ALL_JOINT_NAMES)} action values, got {len(values)}")
            targets = dict(zip(ALL_JOINT_NAMES, map(float, values), strict=True))
        if not all(math.isfinite(value) for value in targets.values()):
            raise ValueError("Policy produced a non-finite action")
        return targets

    def get_status(self) -> PolicyStatus:
        """Return a snapshot of the runner state."""
        with self._lock:
            return PolicyStatus(
                loaded=self._loaded,
                loading=self._loading,
                running=self._running,
                policy_path=self._policy_path,
                policy_type=self._policy_type,
                device=self._device,
                task=self._task,
                steps_executed=self._steps,
                takeover_occurred=self._takeover,
                last_error=self._last_error,
            )
