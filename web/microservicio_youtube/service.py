from __future__ import annotations

import base64
import contextlib
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import HTTPException

from web.contracts import (
    CalibrationStatusResponse,
    FreezeFrameResponse,
    LiveBufferEnvelope,
    LiveBufferStatus,
    RelayStatusResponse,
    SaveLiveBufferResponse,
)
from web.vision_bridge import VisionBridgeClient, get_vision_bridge

from .live_buffer import RollingLiveBuffer
from .models import LiveFrameSnapshot, RelaySettings, StartRequest
from .processor import process_frame_payload
from .video_ops import (
    build_preview_placeholder,
    compose_with_overlay,
    draw_debug_labels,
    encode_preview_frame,
    normalize_frame,
)


log = logging.getLogger("microservicio_youtube")


class YouTubeRelayService:
    def __init__(self, base_settings: RelaySettings):
        self.base_settings = base_settings
        self.settings = RelaySettings(**asdict(base_settings))
        self.project_root = Path(__file__).resolve().parents[2]
        self.live_buffer = RollingLiveBuffer(self.project_root)
        self._admin_bridge = get_vision_bridge()
        self._admin_bridge_ready = False
        self._admin_bridge_warmup_thread: threading.Thread | None = None
        self._calibration_window_size = max(
            1, int(os.getenv("VISION_LIVE_CALIBRATION_WINDOW_SIZE", "9"))
        )
        self._reset_source_calibration_on_startup = (
            os.getenv("VISION_RESET_SOURCE_CALIBRATION_ON_STARTUP", "1") != "0"
        )
        self._cleared_source_calibration_sources: set[str] = set()
        self._ffmpeg_restart_backoff_initial = max(
            0.5,
            float(os.getenv("FFMPEG_RESTART_BACKOFF_INITIAL_SECONDS", "1.0")),
        )
        self._ffmpeg_restart_backoff_max = max(
            self._ffmpeg_restart_backoff_initial,
            float(os.getenv("FFMPEG_RESTART_BACKOFF_MAX_SECONDS", "8.0")),
        )
        self.lock = threading.RLock()
        self._reset_runtime_state()

    def _reset_runtime_state(self) -> None:
        self.stop_event = threading.Event()
        self.stream_ready = threading.Event()
        self.source_running = False
        self.publishing_enabled = False
        self.started_at = 0.0
        self.last_error = ""
        self.width = 0
        self.height = 0
        self.source_fps = 0.0
        self.effective_fps = 30.0
        self.frames_read = 0
        self.frames_sent = 0
        self.frames_processed = 0
        self.processor_skipped_frames = 0
        self.preview_skipped_frames = 0
        self.last_processed_duration_ms = 0.0
        self.latest_source_frame: np.ndarray | None = None
        self.latest_source_seq = 0
        self.latest_source_ts = 0.0
        self.latest_processed_frame: np.ndarray | None = None
        self.latest_processed_seq = 0
        self.latest_processed_source_seq: int | None = None
        self.freeze_frame: np.ndarray | None = None
        self.freeze_until_monotonic = 0.0
        self.freeze_updated_at = 0.0
        self.calibration_state = "uncalibrated"
        self.calibration_message = ""
        self.calibration_updated_at = 0.0
        self.calibration_requested_source_seq: int | None = None
        self.calibration_requested_at = 0.0
        self.recent_source_frames: deque[LiveFrameSnapshot] = deque(
            maxlen=self._calibration_window_size
        )
        self.preview_frame_jpeg: bytes | None = None
        self.preview_frame_seq = 0
        self.preview_updated_at = 0.0
        self._preview_last_encoded_monotonic = 0.0
        self.output_frame_jpeg: bytes | None = None
        self.output_frame_seq = 0
        self.output_updated_at = 0.0
        self._output_last_encoded_monotonic = 0.0
        self.calibration_preview_jpeg: bytes | None = None
        self.calibration_preview_seq: int | None = None
        self.calibration_result_images: dict[str, bytes] = {}
        self._webrtc_preview_available = False
        self._webrtc_preview_checked_at_monotonic = 0.0
        self.cap: cv2.VideoCapture | None = None
        self.ffmpeg_process: subprocess.Popen[bytes] | None = None
        self.ffmpeg_stderr_lines: deque[str] = deque(maxlen=8)
        self.ffmpeg_stderr_thread: threading.Thread | None = None
        self._ffmpeg_restart_after_monotonic = 0.0
        self._ffmpeg_restart_backoff_seconds = 0.0
        self.capture_thread: threading.Thread | None = None
        self.processor_thread: threading.Thread | None = None
        self.output_thread: threading.Thread | None = None
        self.calibration_thread: threading.Thread | None = None

    def ensure_source_pipeline(self, *, publish: bool = False) -> RelayStatusResponse:
        desired_settings = RelaySettings(**asdict(self.base_settings))
        self._ensure_source_pipeline_started(desired_settings)
        if publish:
            return self.start(suppress_publish_errors=True)
        return self.status()

    def start(
        self,
        request: StartRequest | None = None,
        *,
        suppress_publish_errors: bool = False,
    ) -> RelayStatusResponse:
        desired_settings = RelaySettings(**asdict(self.base_settings))
        if request is not None:
            payload = request.model_dump(exclude_none=True)
            if "source_id" in payload:
                payload["vision_source_id"] = payload.pop("source_id")
            for key, value in payload.items():
                setattr(desired_settings, key, value)

        self._ensure_source_pipeline_started(desired_settings)
        publish_error = self._publish_configuration_error(desired_settings)
        if publish_error:
            with self.lock:
                self.publishing_enabled = False
                self.started_at = 0.0
            self._remember_error(publish_error)
            if suppress_publish_errors:
                return self.status()
            raise HTTPException(status_code=400, detail=publish_error)

        with self.lock:
            if not self.publishing_enabled:
                self.publishing_enabled = True
                self.started_at = time.time()
                self.last_error = ""
        log.info("Publicación a YouTube activada")
        return self.status()

    def stop(self) -> RelayStatusResponse:
        with self.lock:
            self.publishing_enabled = False
            self.started_at = 0.0
        self._stop_ffmpeg()
        log.info("Publicación a YouTube detenida")
        return self.status()

    def shutdown(self) -> RelayStatusResponse:
        with self.lock:
            if not self.source_running:
                self.publishing_enabled = False
                return self.status()
            self.publishing_enabled = False
            self.source_running = False
            self.stop_event.set()
            threads = [
                self.capture_thread,
                self.processor_thread,
                self.output_thread,
                self.calibration_thread,
            ]

        for thread in threads:
            if thread is not None and thread.is_alive():
                thread.join(timeout=5)

        self._close_capture()
        self._stop_ffmpeg()
        self.live_buffer.stop()

        with self.lock:
            self.stream_ready.clear()

        log.info("Microservicio de YouTube apagado")
        return self.status()

    def set_freeze_frame(
        self, image_bytes: bytes, content_type: str | None = None
    ) -> FreezeFrameResponse:
        if not image_bytes:
            raise HTTPException(status_code=400, detail="No se ha enviado ninguna imagen")

        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        normalized = normalize_frame(decoded)
        if normalized is None:
            raise HTTPException(status_code=400, detail="La imagen enviada no es valida")

        with self.lock:
            self.freeze_frame = normalized
            self.freeze_until_monotonic = (
                time.monotonic() + self.settings.freeze_duration_seconds
            )
            self.freeze_updated_at = time.time()

        log.info(
            "Frame congelado recibido desde la web (%s, %sx%s)",
            content_type or "application/octet-stream",
            normalized.shape[1],
            normalized.shape[0],
        )
        return FreezeFrameResponse(
            status="ok",
            duration_seconds=self.settings.freeze_duration_seconds,
        )

    def start_calibration(self) -> CalibrationStatusResponse:
        self._ensure_source_pipeline_started(self.settings)
        with self.lock:
            calibration_thread = self.calibration_thread
            frame_snapshots = [
                LiveFrameSnapshot(
                    frame=entry.frame.copy(),
                    source_seq=entry.source_seq,
                    captured_at=entry.captured_at,
                )
                for entry in self.recent_source_frames
            ]
            frames = [entry.frame for entry in frame_snapshots]
            source_id = self.settings.resolved_vision_source_id()
            requested_source_seq = (
                frame_snapshots[-1].source_seq if frame_snapshots else None
            )
            if calibration_thread is not None and calibration_thread.is_alive():
                return self.calibration_status()
            if frame_snapshots:
                self.calibration_preview_jpeg = encode_preview_frame(
                    frame_snapshots[-1].frame,
                    max_width=self.settings.preview_max_width,
                    jpeg_quality=self.settings.preview_jpeg_quality,
                )
                self.calibration_preview_seq = requested_source_seq
            else:
                self.calibration_preview_jpeg = None
                self.calibration_preview_seq = None
            self.calibration_result_images = {}
            if len(frames) < self._calibration_window_size:
                self.calibration_state = "waiting_for_frames"
                self.calibration_message = "Esperando más frames del directo."
                self.calibration_updated_at = time.time()
                self.calibration_requested_source_seq = requested_source_seq
                return self.calibration_status()

            self.calibration_state = "calibrating"
            self.calibration_message = ""
            self.calibration_updated_at = time.time()
            self.calibration_requested_source_seq = requested_source_seq
            self.calibration_requested_at = self.calibration_updated_at
            self.calibration_thread = threading.Thread(
                target=self._run_calibration,
                args=(source_id, frames),
                name="youtube-live-calibration",
                daemon=True,
            )
            self.calibration_thread.start()
        return self.calibration_status()

    def calibration_status(self) -> CalibrationStatusResponse:
        with self.lock:
            calibration_thread = self.calibration_thread
            transient_state = self.calibration_state
            transient_message = self.calibration_message
            updated_at = self.calibration_updated_at
            frames_available = len(self.recent_source_frames)
            source_id = self.settings.resolved_vision_source_id()
            admin_bridge_ready = self._admin_bridge_ready
            requested_source_seq = self.calibration_requested_source_seq
            frozen_preview_available = self.calibration_preview_jpeg is not None
            result_image_names = tuple(self.calibration_result_images.keys())

        service_base_url = self.settings.resolved_service_base_url()
        cache_token = int(updated_at * 1000) if updated_at else 0
        frozen_preview_url = (
            f"{service_base_url}/preview/frozen.jpg?seq={requested_source_seq or 0}&t={cache_token}"
            if frozen_preview_available
            else ""
        )
        result_images = self._calibration_result_urls(
            result_image_names,
            cache_token=cache_token,
        )

        if calibration_thread is not None and calibration_thread.is_alive():
            return CalibrationStatusResponse(
                status="calibrating",
                message=transient_message or "",
                source_id=source_id,
                requested_source_seq=requested_source_seq,
                frames_available=frames_available,
                frames_required=self._calibration_window_size,
                updated_at=updated_at,
                frozen_preview_url=frozen_preview_url,
                result_images=result_images,
            )

        if not admin_bridge_ready:
            self._schedule_admin_bridge_warmup(source_id)
            return CalibrationStatusResponse(
                status=transient_state,
                message=transient_message or "Inicializando el estado de visión.",
                source_id=source_id,
                requested_source_seq=requested_source_seq,
                frames_available=frames_available,
                frames_required=self._calibration_window_size,
                updated_at=updated_at,
                frozen_preview_url=frozen_preview_url,
                result_images=result_images,
            )

        try:
            persisted_status = self._admin_bridge.get_source_calibration_status(
                source_id=source_id
            )
        except Exception as exc:  # noqa: BLE001
            return CalibrationStatusResponse(
                status="error",
                message=str(exc),
                source_id=source_id,
                requested_source_seq=requested_source_seq,
                frames_available=frames_available,
                frames_required=self._calibration_window_size,
                updated_at=updated_at,
                frozen_preview_url=frozen_preview_url,
                result_images=result_images,
            )
        else:
            with self.lock:
                self._admin_bridge_ready = True

        if persisted_status.get("status") == "calibrated":
            if not result_image_names:
                loaded_images = self._load_calibration_result_images(source_id=source_id)
                if not loaded_images:
                    loaded_images = self._build_calibration_result_fallback_images()
                if loaded_images:
                    with self.lock:
                        self.calibration_result_images = loaded_images
                        result_image_names = tuple(loaded_images.keys())
                    result_images = self._calibration_result_urls(
                        result_image_names,
                        cache_token=cache_token,
                    )
            return CalibrationStatusResponse(
                status="calibrated",
                message="",
                source_id=source_id,
                requested_source_seq=requested_source_seq,
                frames_available=frames_available,
                frames_required=self._calibration_window_size,
                updated_at=updated_at,
                frozen_preview_url=frozen_preview_url,
                result_images=result_images,
            )

        return CalibrationStatusResponse(
            status=transient_state,
            message=transient_message,
            source_id=source_id,
            requested_source_seq=requested_source_seq,
            frames_available=frames_available,
            frames_required=self._calibration_window_size,
            updated_at=updated_at,
            frozen_preview_url=frozen_preview_url,
            result_images=result_images,
        )

    def save_live_buffer_clip(self) -> SaveLiveBufferResponse:
        try:
            self.live_buffer.request_save_current_clip()
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        timeout = max(
            5.0,
            float(os.getenv("LIVE_BUFFER_SAVE_WAIT_TIMEOUT_SECONDS", "45")),
        )
        finished = self.live_buffer.wait_for_save_completion(timeout=timeout)
        buffer_status = LiveBufferStatus.model_validate(self.live_buffer.status())
        if not finished:
            self.live_buffer.abort_pending_save(
                reason=(
                    f"El guardado del clip excedió {timeout:.0f}s y fue abortado."
                )
            )
            buffer_status = LiveBufferStatus.model_validate(self.live_buffer.status())
            raise HTTPException(
                status_code=504,
                detail=buffer_status.save_error
                or f"El guardado del clip excedió {timeout:.0f}s.",
            )
        if buffer_status.save_error:
            raise HTTPException(status_code=500, detail=buffer_status.save_error)
        if not buffer_status.latest_saved_clip:
            raise HTTPException(
                status_code=500,
                detail="El guardado terminó sin un clip válido.",
            )
        return SaveLiveBufferResponse(
            status="ok",
            clip_path=buffer_status.latest_saved_clip,
            source_id=self.settings.resolved_vision_source_id(),
            live_buffer=buffer_status,
        )

    def live_buffer_status(self) -> LiveBufferEnvelope:
        return LiveBufferEnvelope(
            status="ok",
            source_id=self.settings.resolved_vision_source_id(),
            live_buffer=LiveBufferStatus.model_validate(self.live_buffer.status()),
        )

    def preview_mjpeg_stream(self):
        boundary = b"--frame\r\n"
        interval = 1.0 / max(self.settings.preview_fps, 1.0)
        frame_clock = time.monotonic()

        while True:
            with self.lock:
                encoded = self.preview_frame_jpeg

            if not encoded:
                encoded = encode_preview_frame(
                    build_preview_placeholder(),
                    max_width=max(240, int(self.settings.preview_max_width)),
                    jpeg_quality=self.settings.preview_jpeg_quality,
                )
                if not encoded:
                    time.sleep(0.1)
                    continue

            headers = (
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(encoded)}\r\n".encode("ascii")
                + b"Cache-Control: no-store\r\n\r\n"
            )
            yield boundary + headers + encoded + b"\r\n"

            frame_clock += interval
            sleep_for = frame_clock - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                frame_clock = time.monotonic()

    def status(self) -> RelayStatusResponse:
        preview_webrtc_url, preview_backend = self._resolve_preview_transport()
        preview_mjpeg_url = self.settings.resolved_mjpeg_url()
        with self.lock:
            seconds_remaining = max(
                0.0,
                self.freeze_until_monotonic - time.monotonic(),
            )
            publish_configuration_error = self._publish_configuration_error(self.settings)
            ffmpeg_running = (
                self.ffmpeg_process is not None and self.ffmpeg_process.poll() is None
            )
            return RelayStatusResponse(
                running=self.publishing_enabled,
                source_running=self.source_running,
                source_rtsp=self.settings.resolved_source_description(),
                source_kind=self.settings.source_kind(),
                source_id=self.settings.resolved_vision_source_id(),
                vision_source_id=self.settings.resolved_vision_source_id(),
                youtube_output=self.settings.masked_output_url(),
                youtube_ready=publish_configuration_error is None,
                youtube_configuration_error=publish_configuration_error or "",
                preview_url=preview_webrtc_url or preview_mjpeg_url,
                preview_webrtc_url=preview_webrtc_url,
                preview_mjpeg_url=preview_mjpeg_url,
                preview_backend=preview_backend,
                live_buffer=LiveBufferStatus.model_validate(self.live_buffer.status()),
                width=self.width,
                height=self.height,
                source_fps=round(self.source_fps, 2),
                output_fps=round(self.effective_fps, 2),
                frames_read=self.frames_read,
                frames_sent=self.frames_sent,
                frames_processed=self.frames_processed,
                latest_source_seq=self.latest_source_seq,
                latest_processed_seq=self.latest_processed_seq,
                latest_processed_source_seq=self.latest_processed_source_seq,
                last_processed_duration_ms=round(self.last_processed_duration_ms, 2),
                freeze_active=seconds_remaining > 0,
                freeze_seconds_remaining=round(seconds_remaining, 2),
                freeze_updated_at=self.freeze_updated_at,
                started_at=self.started_at,
                last_error=self.last_error,
                processor_target_fps=self.settings.vision_live_max_process_fps,
                processor_skipped_frames=self.processor_skipped_frames,
                preview_target_fps=self.settings.preview_encode_fps,
                preview_skipped_frames=self.preview_skipped_frames,
                ffmpeg_running=ffmpeg_running,
            )

    def _resolve_preview_transport(self) -> tuple[str, str]:
        if self._webrtc_preview_is_available():
            return self.settings.resolved_webrtc_url(), "webrtc"
        return "", "mjpeg"

    def _webrtc_preview_is_available(self) -> bool:
        if not self.settings.is_rtsp_like_source():
            return False

        now = time.monotonic()
        with self.lock:
            if now - self._webrtc_preview_checked_at_monotonic < 1.0:
                return self._webrtc_preview_available

        available = self._endpoint_is_reachable(
            self.settings.media_webrtc_base_url.strip()
        )
        with self.lock:
            self._webrtc_preview_available = available
            self._webrtc_preview_checked_at_monotonic = now
        return available

    def _endpoint_is_reachable(self, endpoint: str) -> bool:
        if not endpoint:
            return False

        parsed = urlparse(endpoint)
        hostname = parsed.hostname
        if not hostname:
            return False

        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            with socket.create_connection((hostname, port), timeout=0.25):
                return True
        except OSError:
            return False

    def _ensure_source_pipeline_started(self, desired_settings: RelaySettings) -> None:
        self._validate_source(desired_settings)

        with self.lock:
            source_running = self.source_running
            needs_restart = source_running and desired_settings != self.settings
            if source_running and not needs_restart:
                return

        if needs_restart:
            self._restart_source_pipeline(desired_settings)
            return

        self._maybe_reset_source_calibration_cache(
            desired_settings.resolved_vision_source_id()
        )

        with self.lock:
            if self.source_running:
                return
            self.settings = desired_settings
            self._reset_runtime_state()
            self.settings = desired_settings
            self.source_running = True
            self.capture_thread = threading.Thread(
                target=self._capture_loop,
                name="youtube-relay-capture",
                daemon=True,
            )
            self.processor_thread = threading.Thread(
                target=self._processor_loop,
                name="youtube-relay-processor",
                daemon=True,
            )
            self.output_thread = threading.Thread(
                target=self._output_loop,
                name="youtube-relay-output",
                daemon=True,
            )
            self.capture_thread.start()
            self.processor_thread.start()
            self.output_thread.start()

        self._schedule_admin_bridge_warmup(desired_settings.resolved_vision_source_id())
        log.info("Fuente viva del microservicio de YouTube activada")

    def _restart_source_pipeline(self, desired_settings: RelaySettings) -> None:
        self.shutdown()
        with self.lock:
            self._admin_bridge_ready = False
            self._admin_bridge_warmup_thread = None
            self.settings = desired_settings
        self._ensure_source_pipeline_started(desired_settings)

    def _schedule_admin_bridge_warmup(self, source_id: str) -> None:
        with self.lock:
            thread = self._admin_bridge_warmup_thread
            if self._admin_bridge_ready or (thread is not None and thread.is_alive()):
                return
            self._admin_bridge_warmup_thread = threading.Thread(
                target=self._warm_admin_bridge,
                args=(source_id,),
                name="youtube-admin-bridge-warmup",
                daemon=True,
            )
            self._admin_bridge_warmup_thread.start()

    def _warm_admin_bridge(self, source_id: str) -> None:
        try:
            self._admin_bridge.get_source_calibration_status(source_id=source_id)
        except Exception as exc:  # noqa: BLE001
            log.debug("No se pudo precalentar el bridge de visión: %s", exc)
            return

        with self.lock:
            self._admin_bridge_ready = True

    def _maybe_reset_source_calibration_cache(self, source_id: str) -> None:
        if not self._reset_source_calibration_on_startup or not source_id:
            return

        with self.lock:
            if source_id in self._cleared_source_calibration_sources:
                return

        try:
            self._admin_bridge.reset_source_calibration(source_id=source_id)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "No se pudo limpiar la calibración persistida para %s: %s",
                source_id,
                exc,
            )
            return

        with self.lock:
            self._cleared_source_calibration_sources.add(source_id)
            self._admin_bridge_ready = False
        log.info("Calibración persistida reiniciada para %s", source_id)

    def _validate_source(self, desired_settings: RelaySettings) -> None:
        if (
            not desired_settings.is_rtsp_like_source()
            and not Path(desired_settings.source_rtsp).expanduser().exists()
        ):
            raise HTTPException(
                status_code=400,
                detail=f"No existe el archivo de video {desired_settings.source_rtsp}",
            )
        if shutil.which("ffmpeg") is None:
            raise HTTPException(
                status_code=500,
                detail="No se ha encontrado ffmpeg en el sistema",
            )

    def _publish_configuration_error(
        self,
        desired_settings: RelaySettings | None = None,
    ) -> str | None:
        settings = desired_settings or self.settings
        if settings.youtube_stream_key.strip():
            return None
        return (
            "Falta YOUTUBE_STREAM_KEY. Configura la stream key de YouTube antes "
            "de iniciar el streaming."
        )

    def _run_calibration(
        self,
        source_id: str,
        frames: list[np.ndarray],
    ) -> None:
        status = "uncalibrated"
        message = ""
        try:
            response = self._admin_bridge.bootstrap_live_source(
                source_id=source_id,
                frames=frames,
            )
            status = str(response.get("status") or "uncalibrated")
            message = str(response.get("message") or "")
            if status == "calibrated" and not message:
                message = "Calibración completada correctamente."
            if status == "waiting_for_frames" and not message:
                message = "Esperando más frames para lanzar la GUI."
        except Exception as exc:  # noqa: BLE001
            status = "error"
            message = str(exc)
            log.exception("No se pudo completar la calibración del directo")

        result_images: dict[str, bytes] = {}
        if status == "calibrated":
            result_images = self._load_calibration_result_images(source_id=source_id)

        with self.lock:
            self.calibration_state = status
            self.calibration_message = message
            self.calibration_updated_at = time.time()
            self.calibration_result_images = result_images

    def calibration_preview_jpeg_bytes(self) -> bytes | None:
        with self.lock:
            return self.calibration_preview_jpeg

    def calibration_result_image_bytes(self, artifact_name: str) -> bytes | None:
        with self.lock:
            payload = self.calibration_result_images.get(artifact_name)
            source_id = self.settings.resolved_vision_source_id()
        if payload is not None:
            return payload

        loaded_images = self._load_calibration_result_images(source_id=source_id)
        if loaded_images:
            with self.lock:
                self.calibration_result_images.update(loaded_images)
                return self.calibration_result_images.get(artifact_name)
        return None

    def _calibration_result_urls(
        self,
        artifact_names: tuple[str, ...],
        *,
        cache_token: int,
    ) -> dict[str, str]:
        service_base_url = self.settings.resolved_service_base_url()
        return {
            artifact_name.removesuffix(".jpg"): (
                f"{service_base_url}/calibration/result/{artifact_name}?t={cache_token}"
            )
            for artifact_name in artifact_names
        }

    def _build_calibration_result_fallback_images(self) -> dict[str, bytes]:
        with self.lock:
            preview_jpeg = self.calibration_preview_jpeg
        if not preview_jpeg:
            return {}
        return {
            "homography_plane.jpg": preview_jpeg,
            "teams_cluster.jpg": preview_jpeg,
        }

    def _load_calibration_result_images(self, *, source_id: str) -> dict[str, bytes]:
        try:
            response = self._admin_bridge.get_source_calibration_artifacts(
                source_id=source_id
            )
        except Exception as exc:  # noqa: BLE001
            log.debug(
                "No se pudieron cargar los artefactos persistidos de calibración para %s: %s",
                source_id,
                exc,
            )
            return {}

        encoded_artifacts = response.get("artifacts_b64")
        if not isinstance(encoded_artifacts, dict):
            return {}

        artifacts: dict[str, bytes] = {}
        for artifact_name, encoded_payload in encoded_artifacts.items():
            if not isinstance(artifact_name, str) or not isinstance(encoded_payload, str):
                continue
            try:
                artifacts[artifact_name] = base64.b64decode(encoded_payload)
            except (ValueError, TypeError):
                continue
        return artifacts

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        file_pacing_deadline: float | None = None

        while not self.stop_event.is_set():
            cap = self._get_or_open_capture()
            if cap is None:
                time.sleep(self.settings.reconnect_delay_seconds)
                file_pacing_deadline = None
                continue

            success, frame = cap.read()
            if not success or frame is None:
                if not self.settings.is_rtsp_like_source():
                    log.info("Fin del video local alcanzado. Reiniciando desde el inicio...")
                    self._close_capture()
                    consecutive_failures = 0
                    file_pacing_deadline = None
                    time.sleep(0.05)
                    continue
                consecutive_failures += 1
                if consecutive_failures >= self.settings.max_failed_reads:
                    log.warning("RTSP sin datos. Cerrando y reintentando conexion...")
                    self._close_capture()
                    consecutive_failures = 0
                    time.sleep(self.settings.reconnect_delay_seconds)
                else:
                    time.sleep(0.02)
                continue

            consecutive_failures = 0
            frame_h, frame_w = frame.shape[:2]

            if not self.settings.is_rtsp_like_source():
                with self.lock:
                    pacing_fps = (
                        self.source_fps if self.source_fps > 0 else self.effective_fps
                    )
                if pacing_fps > 0:
                    now = time.monotonic()
                    if file_pacing_deadline is None:
                        file_pacing_deadline = now
                    else:
                        delay = file_pacing_deadline - now
                        if delay > 0:
                            time.sleep(delay)
                    file_pacing_deadline += 1.0 / pacing_fps

            with self.lock:
                if self.width == 0 or self.height == 0:
                    self.width = frame_w
                    self.height = frame_h
                    self.source_fps = self._read_fps(cap)
                    self.effective_fps = (
                        self.settings.output_fps
                        if self.settings.output_fps > 0
                        else self.source_fps
                    )
                    log.info(
                        "Fuente de video detectada: %sx%s @ %.2f FPS",
                        self.width,
                        self.height,
                        self.effective_fps,
                    )
                    self.live_buffer.configure(
                        width=self.width,
                        height=self.height,
                        fps=self.source_fps if self.source_fps > 0 else self.effective_fps,
                    )

                captured_at = time.time()
                self.latest_source_frame = frame
                self.latest_source_seq += 1
                self.latest_source_ts = captured_at
                self.frames_read += 1
                self.recent_source_frames.append(
                    LiveFrameSnapshot(
                        frame=frame.copy(),
                        source_seq=self.latest_source_seq,
                        captured_at=captured_at,
                    )
                )
                current_source_seq = self.latest_source_seq

            if not self._maybe_update_preview_frame(frame, source_seq=current_source_seq):
                with self.lock:
                    self.preview_skipped_frames += 1
            self.live_buffer.enqueue(frame)
            self.stream_ready.set()

    def _processor_loop(self) -> None:
        last_processed_source_seq = 0
        last_throttled_source_seq = 0
        last_dispatched_at = 0.0

        while not self.stop_event.is_set():
            if not self.stream_ready.wait(timeout=0.2):
                continue

            with self.lock:
                source_seq = self.latest_source_seq
                source_frame = self.latest_source_frame
                source_id = self.settings.resolved_vision_source_id()
                target_fps = self.settings.vision_live_max_process_fps

            if source_frame is None or source_seq == last_processed_source_seq:
                time.sleep(0.01)
                continue

            if target_fps > 0:
                min_interval = 1.0 / max(target_fps, 0.1)
                now = time.monotonic()
                if now - last_dispatched_at < min_interval:
                    if source_seq != last_throttled_source_seq:
                        with self.lock:
                            self.processor_skipped_frames += 1
                        last_throttled_source_seq = source_seq
                    time.sleep(min(min_interval / 4.0, 0.02))
                    continue

            frame_to_process = source_frame.copy()
            started_at = time.monotonic()

            try:
                processed_payload = process_frame_payload(
                    frame_to_process,
                    frame_id=source_seq,
                    captured_at=time.time(),
                    source_id=source_id,
                )
            except Exception as exc:  # noqa: BLE001
                self._remember_error(f"Error en el procesador: {exc}")
                log.exception("Error procesando frame")
                time.sleep(0.05)
                continue

            processed_frame = processed_payload.get("image")
            normalized = normalize_frame(processed_frame)
            duration_ms = (time.monotonic() - started_at) * 1000
            processed_frame_id = processed_payload.get("processed_frame_id")
            if processed_frame_id is not None:
                processed_frame_id = int(processed_frame_id)

            with self.lock:
                if normalized is not None:
                    self.latest_processed_frame = normalized
                    if processed_frame_id is not None:
                        self.latest_processed_seq = processed_frame_id
                    self.latest_processed_source_seq = processed_frame_id
                self.frames_processed += 1
                self.last_processed_duration_ms = duration_ms

            last_processed_source_seq = source_seq
            last_throttled_source_seq = 0
            last_dispatched_at = time.monotonic()

    def _output_loop(self) -> None:
        frame_clock = time.monotonic()

        while not self.stop_event.is_set():
            if not self.stream_ready.wait(timeout=0.2):
                continue

            with self.lock:
                width = self.width
                height = self.height
                fps = self.effective_fps if self.effective_fps > 0 else 30.0
                source_frame = self.latest_source_frame
                source_seq = self.latest_source_seq
                processed_frame = self.latest_processed_frame
                processed_seq = self.latest_processed_source_seq
                freeze_frame = self.freeze_frame
                freeze_active = time.monotonic() < self.freeze_until_monotonic
                publishing_enabled = self.publishing_enabled

            if width <= 0 or height <= 0 or source_frame is None:
                time.sleep(0.02)
                continue

            if not publishing_enabled:
                self._stop_ffmpeg()
                time.sleep(0.1)
                frame_clock = time.monotonic()
                continue

            if not self._ensure_ffmpeg_started(width=width, height=height, fps=fps):
                time.sleep(1.0)
                continue

            if freeze_active and freeze_frame is not None:
                output_frame = cv2.resize(freeze_frame, (width, height))
                output_frame, overlay_rect = compose_with_overlay(
                    base_frame=output_frame,
                    overlay_frame=source_frame,
                    overlay_scale=self.settings.overlay_scale,
                    overlay_margin_px=self.settings.overlay_margin_px,
                )
            else:
                output_frame = source_frame.copy()
                if processed_frame is not None:
                    output_frame, overlay_rect = compose_with_overlay(
                        base_frame=output_frame,
                        overlay_frame=processed_frame,
                        overlay_scale=self.settings.overlay_scale,
                        overlay_margin_px=self.settings.overlay_margin_px,
                    )
                else:
                    overlay_rect = None

            output_frame = draw_debug_labels(
                output_frame,
                source_seq=source_seq,
                processed_seq=processed_seq,
                overlay_rect=overlay_rect,
            )

            self._maybe_update_output_frame(output_frame, source_seq=source_seq)

            if not self._write_to_ffmpeg(output_frame):
                time.sleep(0.1)
                continue

            frame_interval = 1.0 / max(fps, 1.0)
            frame_clock += frame_interval
            sleep_for = frame_clock - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                frame_clock = time.monotonic()

    def _read_fps(self, cap: cv2.VideoCapture) -> float:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or np.isnan(fps):
            return 25.0
        return fps

    def _get_or_open_capture(self) -> cv2.VideoCapture | None:
        with self.lock:
            if self.cap is not None and self.cap.isOpened():
                return self.cap

        if self.settings.is_rtsp_like_source():
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{self.settings.rtsp_transport}"
            )
            cap = cv2.VideoCapture(self.settings.source_rtsp, cv2.CAP_FFMPEG)
        else:
            source_path = str(Path(self.settings.source_rtsp).expanduser().resolve())
            cap = cv2.VideoCapture(source_path)

        if not cap.isOpened():
            self._remember_error(
                f"No se pudo abrir la fuente {self.settings.resolved_source_description()}"
            )
            log.warning("No se pudo abrir la fuente de video, reintentando...")
            cap.release()
            return None

        with self.lock:
            self.cap = cap
        log.info("Conectado a %s", self.settings.resolved_source_description())
        return cap

    def _close_capture(self) -> None:
        with self.lock:
            cap = self.cap
            self.cap = None

        if cap is not None:
            cap.release()

    def _ensure_ffmpeg_started(self, width: int, height: int, fps: float) -> bool:
        with self.lock:
            current = self.ffmpeg_process

        publish_error = self._publish_configuration_error(self.settings)
        if publish_error:
            self._remember_error(publish_error)
            return False

        if current is not None and current.poll() is None:
            return True

        if current is not None and current.poll() is not None:
            self._remember_error(
                self._format_ffmpeg_runtime_error("FFmpeg terminó de forma inesperada")
            )
            self._schedule_ffmpeg_restart_backoff()
            self._stop_ffmpeg()

        with self.lock:
            restart_after = self._ffmpeg_restart_after_monotonic
        if restart_after and time.monotonic() < restart_after:
            return False

        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{fps:.2f}",
            "-i",
            "-",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            self.settings.ffmpeg_preset,
            "-tune",
            "zerolatency",
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(max(int(round(fps)), 1)),
            "-b:v",
            self.settings.video_bitrate,
            "-c:a",
            "aac",
            "-b:a",
            self.settings.audio_bitrate,
            "-ar",
            "44100",
            "-f",
            "flv",
            self.settings.resolved_output_url(),
        ]

        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            self._remember_error(f"No se pudo iniciar ffmpeg: {exc}")
            self._schedule_ffmpeg_restart_backoff()
            log.exception("No se pudo iniciar ffmpeg")
            return False

        with self.lock:
            self.ffmpeg_process = process
            self.ffmpeg_stderr_lines.clear()
            self.ffmpeg_stderr_thread = threading.Thread(
                target=self._drain_ffmpeg_stderr,
                args=(process,),
                name="youtube-relay-ffmpeg-stderr",
                daemon=True,
            )
            self.ffmpeg_stderr_thread.start()

        log.info("FFmpeg publicando a %s", self.settings.masked_output_url())
        return True

    def _stop_ffmpeg(self) -> None:
        with self.lock:
            process = self.ffmpeg_process
            self.ffmpeg_process = None
            self.ffmpeg_stderr_thread = None

        if process is None:
            return

        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        if process.stderr is not None:
            with contextlib.suppress(OSError):
                process.stderr.close()

        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

    def _write_to_ffmpeg(self, frame: np.ndarray) -> bool:
        with self.lock:
            process = self.ffmpeg_process

        if process is None or process.stdin is None:
            return False

        if process.poll() is not None:
            self._remember_error(
                self._format_ffmpeg_runtime_error("FFmpeg terminó de forma inesperada")
            )
            self._schedule_ffmpeg_restart_backoff()
            self._stop_ffmpeg()
            return False

        try:
            process.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError) as exc:
            self._remember_error(
                self._format_ffmpeg_runtime_error(
                    f"Error enviando frame a FFmpeg: {exc}"
                )
            )
            self._schedule_ffmpeg_restart_backoff()
            log.warning("FFmpeg ha dejado de aceptar frames, reiniciando...")
            self._stop_ffmpeg()
            return False

        with self.lock:
            self.frames_sent += 1
            self._ffmpeg_restart_after_monotonic = 0.0
            self._ffmpeg_restart_backoff_seconds = 0.0
            if "FFmpeg" in self.last_error:
                self.last_error = ""
        return True

    def _drain_ffmpeg_stderr(self, process: subprocess.Popen[bytes]) -> None:
        stderr = process.stderr
        if stderr is None:
            return

        try:
            for raw_line in iter(stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                with self.lock:
                    if process is self.ffmpeg_process:
                        self.ffmpeg_stderr_lines.append(line)
        except Exception:  # noqa: BLE001
            return

    def _format_ffmpeg_runtime_error(self, message: str) -> str:
        with self.lock:
            stderr_lines = list(self.ffmpeg_stderr_lines)
        if not stderr_lines:
            return message
        return f"{message}. {stderr_lines[-1]}"

    def _schedule_ffmpeg_restart_backoff(self) -> None:
        with self.lock:
            if self._ffmpeg_restart_backoff_seconds <= 0:
                self._ffmpeg_restart_backoff_seconds = self._ffmpeg_restart_backoff_initial
            else:
                self._ffmpeg_restart_backoff_seconds = min(
                    self._ffmpeg_restart_backoff_seconds * 2.0,
                    self._ffmpeg_restart_backoff_max,
                )
            self._ffmpeg_restart_after_monotonic = (
                time.monotonic() + self._ffmpeg_restart_backoff_seconds
            )

    def _maybe_update_output_frame(self, frame: np.ndarray, *, source_seq: int) -> None:
        target_fps = max(self.settings.preview_encode_fps, 0.0)
        now = time.monotonic()
        with self.lock:
            if target_fps > 0:
                min_interval = 1.0 / max(target_fps, 0.1)
                if (
                    self.output_frame_jpeg is not None
                    and now - self._output_last_encoded_monotonic < min_interval
                ):
                    return

        encoded = encode_preview_frame(
            frame,
            max_width=max(240, int(self.settings.preview_max_width)),
            jpeg_quality=self.settings.preview_jpeg_quality,
        )
        if not encoded:
            return

        with self.lock:
            self.output_frame_jpeg = encoded
            self.output_frame_seq = source_seq
            self.output_updated_at = time.time()
            self._output_last_encoded_monotonic = now

    def output_mjpeg_stream(self):
        boundary = b"--frame\r\n"
        interval = 1.0 / max(self.settings.preview_fps, 1.0)
        frame_clock = time.monotonic()

        while True:
            with self.lock:
                encoded = self.output_frame_jpeg

            if not encoded:
                encoded = encode_preview_frame(
                    build_preview_placeholder(),
                    max_width=max(240, int(self.settings.preview_max_width)),
                    jpeg_quality=self.settings.preview_jpeg_quality,
                )
                if not encoded:
                    time.sleep(0.1)
                    continue

            headers = (
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(encoded)}\r\n".encode("ascii")
                + b"Cache-Control: no-store\r\n\r\n"
            )
            yield boundary + headers + encoded + b"\r\n"

            frame_clock += interval
            sleep_for = frame_clock - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                frame_clock = time.monotonic()

    def _maybe_update_preview_frame(self, frame: np.ndarray, *, source_seq: int) -> bool:
        target_fps = max(self.settings.preview_encode_fps, 0.0)
        now = time.monotonic()
        with self.lock:
            if target_fps > 0:
                min_interval = 1.0 / max(target_fps, 0.1)
                if (
                    self.preview_frame_jpeg is not None
                    and now - self._preview_last_encoded_monotonic < min_interval
                ):
                    return False

        encoded = encode_preview_frame(
            frame,
            max_width=max(240, int(self.settings.preview_max_width)),
            jpeg_quality=self.settings.preview_jpeg_quality,
        )
        if not encoded:
            return False

        with self.lock:
            self.preview_frame_jpeg = encoded
            self.preview_frame_seq = source_seq
            self.preview_updated_at = time.time()
            self._preview_last_encoded_monotonic = now
        return True

    def _remember_error(self, message: str) -> None:
        with self.lock:
            self.last_error = message
