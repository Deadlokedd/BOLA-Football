"""Runtime used by the JSON worker consumed from web/."""

from __future__ import annotations

import base64
import contextlib
import fcntl
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .session import WorkflowSession
from ..domain import settings
from ..domain.models import OffsideDecision, TeamColorProfile
from ..io import paths
from ..io.intrinsics import load_camera_intrinsics
from ..io.storage import ProjectStorage
from ..io.video import FrameWindow
from ..services.offside_pipeline import OffsidePipeline
from ..ui.qt import run_workflow_window

log = logging.getLogger(__name__)


class BootstrapInProgressError(RuntimeError):
    """Raised when another process is already bootstrapping the same source."""


class BootstrapDeferredError(RuntimeError):
    """Raised when bootstrap must be retried later without failing the worker."""


@dataclass(slots=True)
class LiveSourceState:
    """Mutable processing state for one live source."""

    pipeline: OffsidePipeline
    raw_frames: deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=settings.POSE_LIFT_WINDOW_SIZE)
    )
    team_profile: TeamColorProfile | None = None
    last_birds_eye: np.ndarray | None = None
    warmed_up: bool = False
    last_processed_frame_id: int | None = None
    bootstrap_retry_after: float = 0.0

    def reset_temporal_state(self) -> None:
        self.pipeline.reset_sequence()
        self.warmed_up = False
        self.last_processed_frame_id = None


class VisionBridgeRuntime:
    """Worker-facing runtime that owns cached pipelines and bootstrap flow."""

    def __init__(self) -> None:
        self.apply_lens_correction = (
            os.getenv("VISION_APPLY_LENS_CORRECTION", "0") == "1"
        )
        self.live_fps = float(os.getenv("VISION_LIVE_FPS", str(settings.VIDEO_FPS)))
        self.bootstrap_wait_seconds = float(
            os.getenv("VISION_BOOTSTRAP_WAIT_SECONDS", "2.0")
        )
        self.bootstrap_retry_seconds = float(
            os.getenv("VISION_BOOTSTRAP_RETRY_SECONDS", "15.0")
        )
        self.jpeg_quality = int(os.getenv("VISION_BRIDGE_JPEG_QUALITY", "92"))
        self._intrinsics = None
        self._batch_pipeline: OffsidePipeline | None = None
        self._live_states: dict[str, LiveSourceState] = {}

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Dispatch one worker request."""
        command = request.get("command")
        if command == "ping":
            return {"ok": True, "status": "ok"}
        if command == "process_live_frame":
            return self.process_live_frame(
                image_b64=request["image_b64"],
                source_id=request["source_id"],
                frame_id=_optional_int(request.get("frame_id")),
                captured_at=_optional_float(request.get("captured_at")),
                allow_gui_if_needed=bool(request.get("allow_gui_if_needed", True)),
            )
        if command == "bootstrap_live_source":
            return self.bootstrap_live_source(
                source_id=request["source_id"],
                frames_b64=list(request.get("frames_b64") or []),
            )
        if command == "warm_batch_pipeline":
            return self.warm_batch_pipeline()
        if command == "get_source_calibration_status":
            return self.get_source_calibration_status(
                source_id=request["source_id"],
            )
        if command == "get_source_calibration_artifacts":
            return self.get_source_calibration_artifacts(
                source_id=request["source_id"],
            )
        if command == "reset_source_calibration":
            return self.reset_source_calibration(
                source_id=request["source_id"],
            )
        if command == "analyze_video_frame":
            return self.analyze_video_frame(
                video_path=request["video_path"],
                time_seconds=float(request["time_seconds"]),
                source_id=str(request.get("source_id") or ""),
                allow_gui_if_needed=bool(request.get("allow_gui_if_needed", True)),
            )
        raise ValueError(f"Unsupported worker command {command!r}.")

    def process_live_frame(
        self,
        *,
        image_b64: str,
        source_id: str,
        frame_id: int | None,
        captured_at: float | None,
        allow_gui_if_needed: bool,
    ) -> dict[str, Any]:
        """Process one live frame and return the bird's-eye image."""
        del captured_at
        frame = _decode_image(image_b64)
        state = self._live_states.get(source_id)
        if state is None:
            state = LiveSourceState(pipeline=OffsidePipeline())
            self._live_states[source_id] = state

        if (
            frame_id is not None
            and state.last_processed_frame_id is not None
            and frame_id <= state.last_processed_frame_id
        ):
            state.raw_frames.clear()
            state.reset_temporal_state()

        state.raw_frames.append(frame.copy())

        try:
            if not self._ensure_live_source_ready(
                source_id=source_id,
                state=state,
                allow_gui_if_needed=allow_gui_if_needed,
            ):
                return {
                    "ok": True,
                    "status": "uncalibrated",
                    "image_b64": _encode_image(state.last_birds_eye, self.jpeg_quality),
                    "processed_frame_id": state.last_processed_frame_id,
                    "offside_decision": "uncalibrated",
                    "offside_line_x": None,
                    "last_defender_index": None,
                }

            if not state.warmed_up:
                session = self._build_live_session(
                    source_id=source_id,
                    frames=list(state.raw_frames),
                    target_frame_index=len(state.raw_frames) - 1,
                    pipeline=state.pipeline,
                )
                session.prepare()
                session.use_cached_pitch_pairs()
                profile = session.load_team_profile()
                if profile is None:
                    raise RuntimeError("Missing team profile after live bootstrap.")
                labels = session.build_labels_from_profile(profile)
                session.set_labels(labels)
                session.compute_outputs()
                processed = session.ensure_processed()
                decision = session.offside_decision
                birds_eye = _draw_live_birds_eye(
                    processed.players,
                    labels,
                    decision,
                    session.attack_direction,
                )
                state.team_profile = profile
                state.last_birds_eye = birds_eye.copy()
                state.warmed_up = True
                state.last_processed_frame_id = frame_id
                return {
                    "ok": True,
                    "status": "ok",
                    "image_b64": _encode_image(state.last_birds_eye, self.jpeg_quality),
                    "processed_frame_id": frame_id,
                    "offside_decision": _decision_token(decision),
                    "offside_line_x": (
                        float(decision.offside_x) if decision is not None else None
                    ),
                    "last_defender_index": (
                        int(decision.last_defender_index) if decision is not None else None
                    ),
                    "offside_attackers_count": _count_offside_attackers(decision),
                }

            processed_frame = self._preprocess_frame(frame)
            result = state.pipeline.process_live_frame(processed_frame)
            profile = state.team_profile
            if profile is None:
                raise RuntimeError("Team profile is unavailable for the live source.")

            labels = _classify_live_result(result.frame, result.players, profile)
            decision = _compute_live_decision(result.players, labels, profile.attack_direction)
            birds_eye = _draw_live_birds_eye(result.players, labels, decision, profile.attack_direction)
            state.last_birds_eye = birds_eye.copy()
            state.last_processed_frame_id = frame_id
            return {
                "ok": True,
                "status": "ok",
                "image_b64": _encode_image(birds_eye, self.jpeg_quality),
                "processed_frame_id": frame_id,
                "offside_decision": _decision_token(decision),
                "offside_line_x": (
                    float(decision.offside_x) if decision is not None else None
                ),
                "last_defender_index": (
                    int(decision.last_defender_index) if decision is not None else None
                ),
                "offside_attackers_count": _count_offside_attackers(decision),
            }
        except BootstrapInProgressError:
            return {
                "ok": True,
                "status": "bootstrap_in_progress",
                "image_b64": _encode_image(state.last_birds_eye, self.jpeg_quality),
                "processed_frame_id": state.last_processed_frame_id,
                "offside_decision": "uncalibrated",
                "offside_line_x": None,
                "last_defender_index": None,
            }
        except BootstrapDeferredError:
            state.bootstrap_retry_after = (
                time.monotonic() + self.bootstrap_retry_seconds
            )
            return {
                "ok": True,
                "status": "uncalibrated",
                "image_b64": _encode_image(state.last_birds_eye, self.jpeg_quality),
                "processed_frame_id": state.last_processed_frame_id,
                "offside_decision": "uncalibrated",
                "offside_line_x": None,
                "last_defender_index": None,
            }
        except Exception as exc:  # noqa: BLE001
            log.exception("Error processing live frame for %s", source_id)
            return {
                "ok": False,
                "status": "error",
                "error": str(exc),
                "image_b64": _encode_image(state.last_birds_eye, self.jpeg_quality),
                "processed_frame_id": state.last_processed_frame_id,
            }

    def bootstrap_live_source(
        self,
        *,
        source_id: str,
        frames_b64: list[str],
    ) -> dict[str, Any]:
        """Run the Qt calibration wizard explicitly for a live source."""
        frames = [_decode_image(image_b64) for image_b64 in frames_b64 if image_b64]
        if len(frames) < settings.POSE_LIFT_WINDOW_SIZE:
            return {
                "ok": True,
                "status": "waiting_for_frames",
                "frames_available": len(frames),
                "frames_required": settings.POSE_LIFT_WINDOW_SIZE,
            }

        try:
            with self._bootstrap_lock(source_id) as acquired:
                if not acquired:
                    return {
                        "ok": True,
                        "status": "calibrating",
                    }

                session = self._build_live_session(
                    source_id=source_id,
                    frames=frames,
                    target_frame_index=len(frames) - 1,
                    pipeline=self._get_batch_pipeline(),
                )
                completed = run_workflow_window(session)
                if not completed:
                    return {
                        "ok": True,
                        "status": "uncalibrated",
                    }
                session.finalize()
                session.save_team_profile(source_id=source_id)
                session.save_calibration_artifacts()
        except Exception as exc:  # noqa: BLE001
            log.exception("Error bootstrapping live source %s", source_id)
            return {
                "ok": False,
                "status": "error",
                "error": str(exc),
            }

        return self.get_source_calibration_status(source_id=source_id)

    def get_source_calibration_status(
        self,
        *,
        source_id: str,
    ) -> dict[str, Any]:
        """Report whether the reusable calibration/profile exist for a source."""
        metadata = self._cache_metadata()
        storage = ProjectStorage(f"source_{source_id}", 0.0, storage_key=source_id)
        pitch_pairs = storage.load_pitch_pairs(
            expected_frame_space=metadata["frame_space"],
            expected_intrinsics_signature=metadata["intrinsics_signature"],
        )
        team_profile = storage.load_team_profile(
            expected_frame_space=metadata["frame_space"],
            expected_intrinsics_signature=metadata["intrinsics_signature"],
        )
        return {
            "ok": True,
            "status": "calibrated" if pitch_pairs is not None and team_profile is not None else "uncalibrated",
            "has_pitch_pairs": pitch_pairs is not None,
            "has_team_profile": team_profile is not None,
            "source_id": source_id,
        }

    def get_source_calibration_artifacts(
        self,
        *,
        source_id: str,
    ) -> dict[str, Any]:
        """Return persisted calibration result images for a source."""
        storage = ProjectStorage(f"source_{source_id}", 0.0, storage_key=source_id)
        artifacts = storage.load_calibration_artifacts()
        return {
            "ok": True,
            "status": "ok",
            "source_id": source_id,
            "artifacts_b64": {
                artifact_name: base64.b64encode(payload).decode("ascii")
                for artifact_name, payload in artifacts.items()
            },
        }

    def warm_batch_pipeline(self) -> dict[str, Any]:
        """Load the shared batch pipeline ahead of the first HTTP analysis request."""
        self._get_batch_pipeline()
        if self.apply_lens_correction:
            self._get_intrinsics()
        return {
            "ok": True,
            "status": "ready",
        }

    def reset_source_calibration(
        self,
        *,
        source_id: str,
    ) -> dict[str, Any]:
        """Clear persisted calibration state for one reusable source."""
        storage = ProjectStorage(f"source_{source_id}", 0.0, storage_key=source_id)
        storage.clear_reusable_calibration()

        state = self._live_states.get(source_id)
        if state is not None:
            state.raw_frames.clear()
            state.team_profile = None
            state.last_birds_eye = None
            state.bootstrap_retry_after = 0.0
            state.reset_temporal_state()

        return {
            "ok": True,
            "status": "reset",
            "source_id": source_id,
        }

    def analyze_video_frame(
        self,
        *,
        video_path: str,
        time_seconds: float,
        source_id: str,
        allow_gui_if_needed: bool,
    ) -> dict[str, Any]:
        """Analyze one video frame and return the annotated result."""
        resolved_source_id = source_id or f"video:{Path(video_path).resolve()}"
        storage = ProjectStorage(video_path, time_seconds, storage_key=resolved_source_id)
        metadata = self._cache_metadata()
        session = self._build_video_session(
            video_path=video_path,
            time_seconds=time_seconds,
            source_id=resolved_source_id,
            pipeline=self._get_batch_pipeline(),
            reset_outputs_on_prepare=False,
        )
        session.prepare()
        pitch_pairs = storage.load_pitch_pairs(
            expected_frame_space=metadata["frame_space"],
            expected_intrinsics_signature=metadata["intrinsics_signature"],
        )
        team_profile = storage.load_team_profile(
            expected_frame_space=metadata["frame_space"],
            expected_intrinsics_signature=metadata["intrinsics_signature"],
        )

        if pitch_pairs is None or team_profile is None:
            if not allow_gui_if_needed:
                return {
                    "ok": True,
                    "status": "uncalibrated",
                    "source_id": resolved_source_id,
                    "source_frame_b64": _encode_image(session.reference_frame, self.jpeg_quality),
                    "annotated_frame_b64": None,
                    "image_b64": None,
                    "birds_eye_b64": None,
                    "offside_decision": "uncalibrated",
                    "offside_line_x": None,
                    "last_defender_index": None,
                    "attack_direction": None,
                    "players": [],
                }
            try:
                self._bootstrap_video_source(
                    video_path=video_path,
                    time_seconds=time_seconds,
                    source_id=resolved_source_id,
                )
            except (BootstrapInProgressError, BootstrapDeferredError):
                return {
                    "ok": True,
                    "status": "uncalibrated",
                    "source_id": resolved_source_id,
                    "source_frame_b64": _encode_image(session.reference_frame, self.jpeg_quality),
                    "annotated_frame_b64": None,
                    "image_b64": None,
                    "birds_eye_b64": None,
                    "offside_decision": "uncalibrated",
                    "offside_line_x": None,
                    "last_defender_index": None,
                    "attack_direction": None,
                    "players": [],
                }

        session.use_cached_pitch_pairs()
        profile = session.load_team_profile()
        if profile is None:
            raise RuntimeError("No reusable team profile is available for this source.")
        labels = session.build_labels_from_profile(profile)
        session.set_labels(labels)
        session.compute_outputs(include_debug_artifacts=False)
        return _analysis_response_from_session(
            session,
            jpeg_quality=self.jpeg_quality,
            source_id=resolved_source_id,
        )

    def _ensure_live_source_ready(
        self,
        *,
        source_id: str,
        state: LiveSourceState,
        allow_gui_if_needed: bool,
    ) -> bool:
        metadata = self._cache_metadata()
        storage = ProjectStorage(f"live_{source_id}", 0.0, storage_key=source_id)
        pitch_pairs = storage.load_pitch_pairs(
            expected_frame_space=metadata["frame_space"],
            expected_intrinsics_signature=metadata["intrinsics_signature"],
        )
        profile = storage.load_team_profile(
            expected_frame_space=metadata["frame_space"],
            expected_intrinsics_signature=metadata["intrinsics_signature"],
        )

        if pitch_pairs is not None and profile is not None and state.team_profile is None:
            session = self._build_live_session(
                source_id=source_id,
                frames=list(state.raw_frames),
                target_frame_index=max(len(state.raw_frames) - 1, 0),
                pipeline=state.pipeline,
            )
            session.prepare()
            session.use_cached_pitch_pairs()
            loaded_profile = session.load_team_profile()
            state.team_profile = loaded_profile
            state.pipeline.reset_sequence()
            state.warmed_up = False
            return loaded_profile is not None

        if pitch_pairs is not None and profile is not None:
            return True

        if time.monotonic() < state.bootstrap_retry_after:
            return False

        if len(state.raw_frames) < settings.POSE_LIFT_WINDOW_SIZE or not allow_gui_if_needed:
            return False

        self._bootstrap_live_source(source_id=source_id, state=state)
        return True

    def _bootstrap_live_source(
        self,
        *,
        source_id: str,
        state: LiveSourceState,
    ) -> None:
        with self._bootstrap_lock(source_id) as acquired:
            if not acquired:
                if self._wait_for_bootstrap(source_id):
                    return
                raise BootstrapInProgressError(
                    f"Bootstrap already running for {source_id}."
                )

            session = self._build_live_session(
                source_id=source_id,
                frames=list(state.raw_frames),
                target_frame_index=len(state.raw_frames) - 1,
                pipeline=self._get_batch_pipeline(),
            )
            completed = run_workflow_window(session)
            if not completed:
                raise BootstrapDeferredError(
                )
            session.finalize()
            session.save_team_profile(source_id=source_id)
            session.save_calibration_artifacts()

        state.team_profile = None
        state.reset_temporal_state()

    def _bootstrap_video_source(
        self,
        *,
        video_path: str,
        time_seconds: float,
        source_id: str,
    ) -> None:
        with self._bootstrap_lock(source_id) as acquired:
            if not acquired:
                if self._wait_for_bootstrap(source_id):
                    return
                raise BootstrapInProgressError(
                    f"Bootstrap already running for {source_id}."
                )

            session = self._build_video_session(
                video_path=video_path,
                time_seconds=time_seconds,
                source_id=source_id,
                pipeline=self._get_batch_pipeline(),
            )
            completed = run_workflow_window(session)
            if not completed:
                raise BootstrapDeferredError(
                )
            session.finalize()
            session.save_team_profile(source_id=source_id)
            session.save_calibration_artifacts()

    def _wait_for_bootstrap(self, source_id: str) -> bool:
        deadline = time.monotonic() + self.bootstrap_wait_seconds
        storage = ProjectStorage(f"source_{source_id}", 0.0, storage_key=source_id)
        metadata = self._cache_metadata()
        while time.monotonic() < deadline:
            pitch_pairs = storage.load_pitch_pairs(
                expected_frame_space=metadata["frame_space"],
                expected_intrinsics_signature=metadata["intrinsics_signature"],
            )
            profile = storage.load_team_profile(
                expected_frame_space=metadata["frame_space"],
                expected_intrinsics_signature=metadata["intrinsics_signature"],
            )
            if pitch_pairs is not None and profile is not None:
                return True
            time.sleep(0.2)
        return False

    def _build_video_session(
        self,
        *,
        video_path: str,
        time_seconds: float,
        source_id: str,
        pipeline: OffsidePipeline,
        reset_outputs_on_prepare: bool = True,
    ) -> WorkflowSession:
        return WorkflowSession(
            video_file=Path(video_path).name,
            target_sec=time_seconds,
            apply_lens_correction=self.apply_lens_correction,
            storage_key=source_id,
            pipeline=pipeline,
            source_video=video_path,
            reset_outputs_on_prepare=reset_outputs_on_prepare,
        )

    def _build_live_session(
        self,
        *,
        source_id: str,
        frames: list[np.ndarray],
        target_frame_index: int,
        pipeline: OffsidePipeline,
    ) -> WorkflowSession:
        frame_window = FrameWindow(
            frames=[frame.copy() for frame in frames],
            target_frame_index=target_frame_index,
            source_fps=self.live_fps,
            source_start_frame=0,
            source_target_frame=target_frame_index,
        )
        return WorkflowSession(
            video_file=f"live:{source_id}",
            target_sec=0.0,
            apply_lens_correction=self.apply_lens_correction,
            storage_key=source_id,
            pipeline=pipeline,
            preloaded_frame_window=frame_window,
            preloaded_raw_reference_frame=frames[target_frame_index].copy(),
            source_video=f"live:{source_id}",
        )

    def _cache_metadata(self) -> dict[str, str | None]:
        frame_space = (
            "undistorted_optimal_alpha0" if self.apply_lens_correction else "raw"
        )
        intrinsics_signature = None
        if self.apply_lens_correction:
            intrinsics_signature = self._get_intrinsics().signature
        return {
            "frame_space": frame_space,
            "intrinsics_signature": intrinsics_signature,
        }

    def _get_intrinsics(self):
        if self._intrinsics is None:
            self._intrinsics = load_camera_intrinsics(paths.CAMERA_INTRINSICS_PATH)
        return self._intrinsics

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.apply_lens_correction:
            return frame.copy()
        from ..domain.calibration import undistort_frame

        return undistort_frame(frame, self._get_intrinsics())

    def _get_batch_pipeline(self) -> OffsidePipeline:
        if self._batch_pipeline is None:
            self._batch_pipeline = OffsidePipeline()
        return self._batch_pipeline

    @contextlib.contextmanager
    def _bootstrap_lock(self, source_id: str):
        locks_dir = paths.PRELOAD_DIR / "locks"
        locks_dir.mkdir(parents=True, exist_ok=True)
        lock_name = ProjectStorage(
            f"source_{source_id}",
            0.0,
            storage_key=source_id,
        ).pitch_pairs_path.stem.replace("pitch_pairs_", "")
        lock_path = locks_dir / f"vision_bootstrap_{lock_name}.lock"
        with lock_path.open("a+", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _decode_image(image_b64: str) -> np.ndarray:
    buffer = np.frombuffer(base64.b64decode(image_b64), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode the image payload.")
    return image


def _encode_image(image: np.ndarray | None, jpeg_quality: int) -> str | None:
    if image is None:
        return None
    success, buffer = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)],
    )
    if not success:
        raise RuntimeError("Could not encode the output image.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return int(value)


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _analysis_response_from_session(
    session: WorkflowSession,
    jpeg_quality: int,
    source_id: str,
) -> dict[str, Any]:
    decision = session.offside_decision
    source_frame_b64 = _encode_image(session.reference_frame, jpeg_quality)
    annotated_frame_b64 = _encode_image(session.annotated_frame, jpeg_quality)
    birds_eye_b64 = _encode_image(session.birds_eye, jpeg_quality)
    return {
        "ok": True,
        "status": "ok",
        "source_id": source_id,
        "source_frame_b64": source_frame_b64,
        "annotated_frame_b64": annotated_frame_b64,
        "image_b64": annotated_frame_b64,
        "birds_eye_b64": birds_eye_b64,
        "offside_decision": _decision_token(decision),
        "offside_line_x": float(decision.offside_x) if decision is not None else None,
        "last_defender_index": (
            int(decision.last_defender_index) if decision is not None else None
        ),
        "attack_direction": int(session.attack_direction),
        "players": _serialize_players(session),
    }


def _serialize_players(session: WorkflowSession) -> list[dict[str, Any]]:
    result = session.ensure_processed()
    labels = session.labels or []
    decision = session.offside_decision
    attackers = decision.attackers if decision is not None else {}
    players_payload: list[dict[str, Any]] = []
    for player in result.players:
        label = labels[player.index] if player.index < len(labels) else None
        players_payload.append(
            {
                "index": int(player.index),
                "label": label,
                "anchor_name": player.anchor_name,
                "anchor_pitch_xy": [
                    float(player.anchor_pitch_xy[0]),
                    float(player.anchor_pitch_xy[1]),
                ],
                "leading_projected_x": float(
                    player.leading_projected_x(session.attack_direction)
                ),
                "bbox_xyxy": [
                    float(player.bbox[0]),
                    float(player.bbox[1]),
                    float(player.bbox[2]),
                    float(player.bbox[3]),
                ],
                "is_offside_attacker": bool(
                    attackers.get(player.index).is_offside
                )
                if player.index in attackers
                else False,
            }
        )
    return players_payload


def _classify_live_result(frame: np.ndarray, players, profile: TeamColorProfile) -> list[str | None]:
    from ..services.team_color_classifier import build_labels_from_color_profile

    return build_labels_from_color_profile(frame, players, profile)


def _compute_live_decision(players, labels, attack_direction: int) -> OffsideDecision | None:
    from ..domain.offside import compute_offside_decision

    return compute_offside_decision(
        players,
        labels,
        attack_direction=attack_direction,
    )


def _draw_live_birds_eye(players, labels, decision, attack_direction: int) -> np.ndarray:
    from ..rendering.visualization import draw_birds_eye

    return draw_birds_eye(
        players,
        labels=labels,
        offside_decision=decision,
        attack_direction=attack_direction,
        show_offside_line=False,
        show_attacker_tags=False,
        player_radius_scale=1.25,
    )


def _decision_token(decision: OffsideDecision | None) -> str:
    if decision is None:
        return "unknown"
    if any(state.is_offside for state in decision.attackers.values()):
        return "offside"
    return "onside"


def _count_offside_attackers(decision: OffsideDecision | None) -> int:
    if decision is None:
        return 0
    return sum(1 for state in decision.attackers.values() if state.is_offside)
