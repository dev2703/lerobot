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

"""Record joint-space SO-101 episodes into a local ``LeRobotDataset``."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lerobot.utils.constants import ACTION, HF_LEROBOT_HOME, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from lerobot.utils.import_utils import _av_available, _datasets_available

from .config import RemoteTeleopConfig
from .protocol import RecorderStatus

if TYPE_CHECKING or (_datasets_available and _av_available):
    from lerobot.datasets import LeRobotDataset
else:
    LeRobotDataset = None

logger = logging.getLogger(__name__)

_REPO_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?")
_IMAGE_WRITER_THREADS_PER_CAMERA = 4
_CLOSE_TIMEOUT_S = 60.0


class EpisodeRecorder:
    """Thread-safe episode recorder whose slow dataset work stays off the control loop.

    The internal lock only guards state; dataset creation, video encoding, and Hub uploads run outside
    it while ``busy`` or ``pushing`` keeps other dataset operations out.
    """

    def __init__(
        self,
        config: RemoteTeleopConfig,
        action_features: dict[str, type],
        observation_features: dict[str, type | tuple[int, ...]],
        robot_type: str,
    ) -> None:
        """Prepare the dataset schema without touching the disk.

        Args:
            config: Remote teleoperation settings.
            action_features: Robot action features (``"<joint>.pos"`` floats).
            observation_features: Robot observation features (joints and camera shapes).
            robot_type: Robot type stored in the dataset metadata.
        """
        self._config = config
        self._robot_type = robot_type
        self._fps = int(round(config.control_hz))
        self._features: dict[str, dict[str, Any]] = {
            **hw_to_dataset_features(action_features, ACTION, use_video=True),
            **hw_to_dataset_features(observation_features, OBS_STR, use_video=True),
        }
        self._num_cameras = sum(isinstance(ft, tuple) for ft in observation_features.values())
        self._lock = threading.Lock()
        self._dataset: LeRobotDataset | None = None
        self._finalized = False
        self._repo_id = config.dataset_repo_id
        self._task = config.default_task
        self._recording = False
        self._busy = False
        self._pushing = False
        self._episodes_saved = 0
        self._episode_frames = 0
        self._last_push_status: str | None = None
        self._last_error: str | None = None
        self._save_thread: threading.Thread | None = None
        self._push_thread: threading.Thread | None = None
        self._closed = False

    def _root_for(self, repo_id: str) -> Path:
        """Directory holding the dataset ``repo_id``."""
        base = self._config.dataset_root
        return (Path(base).expanduser() if base else HF_LEROBOT_HOME) / repo_id

    def _open_dataset(self, repo_id: str) -> LeRobotDataset:
        """Create the dataset, or resume it when it already exists on disk."""
        root = self._root_for(repo_id)
        threads = _IMAGE_WRITER_THREADS_PER_CAMERA * self._num_cameras
        if (root / "meta" / "info.json").is_file():
            dataset = LeRobotDataset.resume(repo_id, root=root, image_writer_threads=threads)
            self._check_compatible(dataset, root)
            return dataset
        if root.is_dir() and not any(root.iterdir()):
            root.rmdir()
        elif root.exists():
            raise FileExistsError(f"{root} exists and is not a LeRobot dataset")
        return LeRobotDataset.create(
            repo_id=repo_id,
            fps=self._fps,
            features=self._features,
            root=root,
            robot_type=self._robot_type,
            use_videos=True,
            image_writer_threads=threads,
        )

    def _check_compatible(self, dataset: LeRobotDataset, root: Path) -> None:
        """Reject an existing dataset whose frame rate or features differ from this robot's."""
        if dataset.fps != self._fps:
            raise ValueError(f"Dataset at {root} records at {dataset.fps} fps, not {self._fps}")
        for key, expected in self._features.items():
            found = dataset.features.get(key)
            if (
                found is None
                or found["dtype"] != expected["dtype"]
                or tuple(found["shape"]) != tuple(expected["shape"])
                or list(found["names"]) != list(expected["names"])
            ):
                raise ValueError(f"Dataset at {root} has a different '{key}' feature")
        cameras = {key for key, ft in dataset.features.items() if ft["dtype"] in ("image", "video")}
        if cameras - set(self._features):
            raise ValueError(f"Dataset at {root} has cameras this robot does not provide")

    def start_episode(self, task: str | None = None, repo_id: str | None = None) -> tuple[bool, str]:
        """Start a new episode, creating or reopening the dataset as needed.

        Args:
            task: Task description stored with every frame; defaults to ``config.default_task``.
            repo_id: Dataset repository ID; defaults to the one used last.

        Returns:
            Tuple ``(started, message)``.
        """
        if LeRobotDataset is None:
            return self._fail("Recording needs the dataset extra: pip install 'lerobot[dataset]'")
        with self._lock:
            if self._closed:
                return False, "Recorder is shutting down"
            if self._recording:
                return False, "Already recording"
            if self._busy or self._pushing:
                return False, "Recorder is busy saving or pushing"
            repo = repo_id or self._repo_id
            if not _REPO_ID_PATTERN.fullmatch(repo):
                return False, f"Invalid dataset repo_id: {repo!r}"
            self._busy = True
        try:
            if self._dataset is not None and (repo != self._repo_id or self._finalized):
                self._dataset.finalize()
                self._dataset = None
            if self._dataset is None:
                self._dataset = self._open_dataset(repo)
                self._finalized = False
            elif self._dataset.has_pending_frames():
                self._dataset.clear_episode_buffer()
        except Exception as error:
            logger.exception("Could not open dataset %s", repo)
            with self._lock:
                self._busy = False
            return self._fail(f"Could not open dataset {repo}: {error}")
        with self._lock:
            self._repo_id = repo
            self._task = task or self._config.default_task
            self._episode_frames = 0
            self._last_error = None
            self._busy = False
            self._recording = True
        return True, f"Recording episode to {repo}"

    def _fail(self, message: str) -> tuple[bool, str]:
        """Remember an error and return it."""
        with self._lock:
            self._last_error = message
        return False, message

    def add_frame(self, obs: dict[str, Any], action_joints_deg: dict[str, float]) -> None:
        """Append one frame to the active episode; does nothing when not recording.

        Args:
            obs: Observation holding ``"<joint>.pos"`` values and camera frames.
            action_joints_deg: Commanded joints keyed by joint name.
        """
        if not self._recording:
            return
        with self._lock:
            if not self._recording or self._dataset is None:
                return
            try:
                action = {f"{name.removesuffix('.pos')}.pos": v for name, v in action_joints_deg.items()}
                frame: dict[str, Any] = {
                    **build_dataset_frame(self._features, obs, OBS_STR),
                    **build_dataset_frame(self._features, action, ACTION),
                    "task": self._task,
                }
                for key, value in frame.items():
                    if key.startswith(f"{OBS_STR}.images."):
                        frame[key] = np.ascontiguousarray(value)
                self._dataset.add_frame(frame)
                self._episode_frames += 1
            except Exception as error:
                logger.exception("Could not record a frame")
                self._recording = False
                self._last_error = f"Recording stopped: {error}"

    def save_episode(self) -> tuple[bool, str]:
        """Stop recording and encode the episode on a background thread.

        Returns:
            Tuple ``(accepted, message)``.
        """
        with self._lock:
            if self._closed:
                return False, "Recorder is shutting down"
            if self._busy or self._pushing:
                return False, "Recorder is busy saving or pushing"
            self._recording = False
            if self._dataset is None or self._episode_frames == 0:
                return False, "No recorded frames to save"
            self._busy = True
            frames = self._episode_frames
            # Not a daemon: interpreter shutdown must not cut an episode off half-written.
            self._save_thread = threading.Thread(target=self._save, name="episode-save")
            self._save_thread.start()
        return True, f"Saving episode with {frames} frames"

    def _save(self) -> None:
        """Encode and write the buffered episode."""
        assert self._dataset is not None
        error_message = None
        try:
            # A process pool is unsafe to spawn from a multithreaded server, so encode serially.
            self._dataset.save_episode(parallel_encoding=False)
            # Finalize after every episode so saved data stays readable even after SIGTERM/crash.
            self._dataset.finalize()
            finalized = True
        except Exception as error:
            finalized = False
            logger.exception("Could not save the episode")
            error_message = f"Could not save episode: {error}"
            try:
                self._dataset.clear_episode_buffer()
            except Exception:
                logger.exception("Could not clear the episode buffer")
        with self._lock:
            if error_message is None:
                self._episodes_saved += 1
            if finalized:
                self._finalized = True
            self._last_error = error_message
            self._episode_frames = 0
            self._busy = False

    def discard_episode(self) -> tuple[bool, str]:
        """Stop recording and drop the buffered frames.

        Returns:
            Tuple ``(discarded, message)``.
        """
        with self._lock:
            if self._busy or self._pushing:
                return False, "Recorder is busy saving or pushing"
            if not self._recording and self._episode_frames == 0:
                return False, "No active episode"
            self._recording = False
            self._busy = True
        try:
            if self._dataset is not None and self._dataset.has_pending_frames():
                self._dataset.clear_episode_buffer()
        except Exception as error:
            logger.exception("Could not discard the episode")
            return self._fail(f"Could not discard episode: {error}")
        finally:
            with self._lock:
                self._episode_frames = 0
                self._busy = False
        return True, "Episode discarded"

    def stop_on_error(self, reason: str) -> None:
        """Stop active recording and surface ``reason`` without dropping buffered frames."""
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            self._last_error = reason

    def push_to_hub(self) -> tuple[bool, str]:
        """Finalize the dataset and upload it privately on a background thread.

        Returns:
            Tuple ``(accepted, message)``.
        """
        with self._lock:
            if self._closed:
                return False, "Recorder is shutting down"
            if self._recording:
                return False, "Save or discard the current episode first"
            if self._busy or self._pushing:
                return False, "Recorder is busy saving or pushing"
            if self._repo_id.startswith("local/"):
                return (
                    False,
                    "Cannot push a 'local/' dataset repo_id; record under '<hf_username>/<dataset>' first",
                )
            if self._dataset is None or self._dataset.meta.total_episodes == 0:
                return False, "No saved episodes to push"
            self._pushing = True
            self._last_push_status = f"Pushing {self._repo_id}"
            self._push_thread = threading.Thread(target=self._push, name="dataset-push", daemon=True)
            self._push_thread.start()
        return True, f"Pushing {self._repo_id} to the Hugging Face Hub"

    def _push(self) -> None:
        """Finalize and upload the dataset as a private Hub repository."""
        assert self._dataset is not None
        error_message = None
        try:
            self._dataset.finalize()
            with self._lock:
                self._finalized = True
            self._dataset.push_to_hub(private=True)
        except Exception as error:
            logger.exception("Could not push the dataset")
            error_message = f"Push failed: {error}"
        with self._lock:
            self._last_push_status = error_message or f"Pushed {self._repo_id} (private)"
            self._last_error = error_message
            self._pushing = False

    def get_status(self) -> RecorderStatus:
        """Return a snapshot of the recorder state."""
        with self._lock:
            return RecorderStatus(
                recording=self._recording,
                busy=self._busy,
                pushing=self._pushing,
                repo_id=self._repo_id,
                task=self._task,
                episodes_saved=self._episodes_saved,
                episode_frames=self._episode_frames,
                last_push_status=self._last_push_status,
                last_error=self._last_error,
            )

    def close(self) -> None:
        """Drop an unfinished episode, wait for a pending save, and finalize the dataset."""
        with self._lock:
            self._closed = True
            should_discard = self._recording or self._episode_frames > 0
            save_thread = self._save_thread
            push_thread = self._push_thread
        if should_discard:
            self.discard_episode()
        if save_thread is not None:
            save_thread.join(timeout=_CLOSE_TIMEOUT_S)
            if save_thread.is_alive():
                logger.warning("Episode is still encoding; leaving the dataset open for it to finish")
                return
        if push_thread is not None:
            push_thread.join(timeout=5.0)
            if push_thread.is_alive():
                logger.warning("Dataset push is still running and will be interrupted on exit")
                return
        with self._lock:
            dataset = self._dataset
        if dataset is not None:
            dataset.finalize()
            with self._lock:
                self._finalized = True
