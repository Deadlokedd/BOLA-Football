from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import time
from collections.abc import Mapping
from pathlib import Path

import paho.mqtt.publish as publish
import reflex as rx
from reflex.utils.prerequisites import get_app

from web.contracts import AnalyzeFrameRequest, CalibrationStatusResponse, RelayStatusResponse

from .formatters import (
    format_bbox,
    format_float,
    format_pitch_point,
    pretty_attack_direction,
    pretty_calibration_status,
    pretty_decision,
    pretty_label,
    resolve_calibration_preview,
    resolve_live_preview_urls,
)
from .runtime_service import get_dashboard_runtime_service


log = logging.getLogger(__name__)
_PENDING_SAVE_VISIBILITY_TOKEN = "__pending_live_buffer_save__"
_FRAMES_ANALIZADOS_SUBDIR = "frames_analizados"


def should_keep_selected_video(
    selected_video: str,
    latest_saved_clip: str,
    library_videos: set[str],
    asset_exists: bool,
) -> bool:
    if not selected_video:
        return False
    return (
        selected_video in library_videos
        or selected_video == latest_saved_clip
        or asset_exists
    )


def parse_arbitration_capture_payload(
    payload: object,
) -> tuple[float | None, str | None]:
    if isinstance(payload, Mapping):
        error = payload.get("error")
        if isinstance(error, str) and error.strip():
            return None, error.strip()
        current_time = payload.get("current_time")
    else:
        current_time = payload

    if current_time is None:
        return None, "No se pudo leer la posición actual del reproductor."

    try:
        return float(current_time), None
    except (TypeError, ValueError):
        return None, "La posición del reproductor no es válida."


def describe_live_buffer_window(
    available_seconds: float,
    window_seconds: float,
) -> str:
    try:
        available = max(0.0, float(available_seconds))
    except (TypeError, ValueError):
        available = 0.0
    try:
        window = max(0.0, float(window_seconds))
    except (TypeError, ValueError):
        window = 0.0

    clip_seconds = min(available, window) if window > 0 else available
    rounded_seconds = max(0, int(round(clip_seconds)))
    if rounded_seconds <= 0:
        return "Guardando el vídeo disponible..."
    if rounded_seconds >= 60 and rounded_seconds % 60 == 0:
        minutes = rounded_seconds // 60
        unit = "minuto" if minutes == 1 else "minutos"
        return f"Guardando los últimos {minutes} {unit} disponibles..."
    unit = "segundo" if rounded_seconds == 1 else "segundos"
    return f"Guardando los últimos {rounded_seconds} {unit} disponibles..."


def extract_live_buffer_saved_count(payload: object) -> int | None:
    live_buffer: object | None = None
    if isinstance(payload, Mapping):
        live_buffer = payload.get("live_buffer")
    else:
        live_buffer = getattr(payload, "live_buffer", None)

    if live_buffer is None:
        return None

    if isinstance(live_buffer, Mapping):
        raw_saved_count = live_buffer.get("saved_count")
    else:
        raw_saved_count = getattr(live_buffer, "saved_count", None)

    if raw_saved_count is None:
        return None

    try:
        return max(0, int(raw_saved_count))
    except (TypeError, ValueError):
        return None


class VideoState(rx.State):
    biblioteca: dict[str, list[str]] = {}
    video_actual: str = ""
    video_actual_url: str = ""
    buffer_actual: str = ""
    buffer_actual_url: str = ""
    frame_actual: str = ""
    birds_eye_actual: str = ""
    frame_listo_para_enviar: bool = False
    analisis_status: str = ""
    analisis_decision: str = "--"
    analisis_linea_fuera_juego: str = "--"
    analisis_ultimo_defensor: str = "--"
    analisis_direccion_ataque: str = "--"
    analisis_jugadores: list[dict[str, str]] = []
    analysis_history: list[dict[str, str]] = []
    analysis_history_loaded: bool = False
    selected_analysis_index: int = -1
    current_displayed_frame: str = ""
    current_displayed_birds_eye: str = ""
    current_displayed_decision: str = "--"
    current_displayed_linea: str = "--"
    current_displayed_defensor: str = "--"
    current_displayed_ataque: str = "--"
    current_displayed_tiempo: str = "--"
    current_displayed_offside_count: str = "--"
    current_displayed_players_count: str = "--"
    current_displayed_confianza: str = "--"
    streaming_running: bool = False
    source_running: bool = False
    streaming_source: str = "--"
    streaming_preview_url: str = ""
    streaming_preview_webrtc_url: str = ""
    streaming_preview_mjpeg_url: str = ""
    streaming_preview_output_url: str = ""
    streaming_preview_backend: str = "webrtc"
    streaming_resolucion: str = "--"
    streaming_fps: str = "--"
    streaming_frames_processed: int = 0
    streaming_last_error: str = ""
    live_buffer_saving: bool = False
    frame_analyzing: bool = False
    live_buffer_save_error: str = ""
    live_buffer_window_seconds: float = 0.0
    live_buffer_available_seconds: float = 0.0
    live_buffer_saved_count: int = 0
    live_buffer_last_save_completed_at: float = 0.0
    awaiting_saved_clip_visibility: str = ""
    latest_saved_clip: str = ""
    calibration_status_value: str = "uncalibrated"
    calibration_status_message: str = ""
    calibration_frames_info: str = ""
    calibration_loading: bool = False
    calibration_requested_source_seq: str = "--"
    calibration_status_label: str = "Sin calibrar"
    calibration_preview_url: str = ""
    calibration_preview_kind: str = "none"
    calibration_preview_image_url: str = ""
    calibration_homography_url: str = ""
    calibration_team_cluster_url: str = ""
    ui_status_message: str = ""
    background_started: bool = False
    live_sync_active: bool = False

    @rx.var
    def total_clips(self) -> int:
        return sum(len(clips) for clips in self.biblioteca.values())

    def _client_is_connected(self) -> bool:
        client_token = getattr(
            getattr(self.router, "session", None),
            "client_token",
            "",
        )
        if not client_token:
            return False
        try:
            app = get_app().app
        except Exception:  # noqa: BLE001
            return True
        token_manager = getattr(getattr(app, "event_namespace", None), "_token_manager", None)
        token_to_socket = getattr(token_manager, "token_to_socket", None)
        if token_to_socket is None:
            return True
        return client_token in token_to_socket

    @rx.event
    def reset_app(self):
        self.video_actual = ""
        self.video_actual_url = ""
        self.buffer_actual = ""
        self.buffer_actual_url = ""
        self.frame_actual = ""
        self.birds_eye_actual = ""
        self.frame_listo_para_enviar = False
        self.analisis_status = ""
        self.analisis_decision = "--"
        self.analisis_linea_fuera_juego = "--"
        self.analisis_ultimo_defensor = "--"
        self.analisis_direccion_ataque = "--"
        self.analisis_jugadores = []
        self.live_buffer_saving = False
        self.live_buffer_save_error = ""
        self.live_buffer_window_seconds = 0.0
        self.live_buffer_available_seconds = 0.0
        self.live_buffer_saved_count = 0
        self.live_buffer_last_save_completed_at = 0.0
        self.awaiting_saved_clip_visibility = ""
        self.latest_saved_clip = ""
        self.calibration_loading = False
        self.calibration_status_label = "Sin calibrar"
        self.calibration_preview_url = ""
        self.calibration_preview_kind = "none"
        self.calibration_preview_image_url = ""
        self.calibration_homography_url = ""
        self.calibration_team_cluster_url = ""
        self.ui_status_message = ""

    def _mqtt_port(self) -> int:
        return int(os.getenv("MQTT_PORT", "1883"))

    def _media_stream_path(self) -> str:
        return os.getenv("MEDIA_STREAM_PATH", "video").strip("/") or "video"

    def _default_webrtc_preview_url(self) -> str:
        base = os.getenv("MEDIA_WEBRTC_BASE_URL", "http://localhost:8889").rstrip("/")
        return f"{base}/{self._media_stream_path()}/"

    def _default_mjpeg_preview_url(self) -> str:
        base = os.getenv("YOUTUBE_SERVICE_URL", "http://localhost:8003").rstrip("/")
        return f"{base}/preview.mjpg"

    def _default_output_preview_url(self) -> str:
        base = os.getenv("YOUTUBE_SERVICE_URL", "http://localhost:8003").rstrip("/")
        return f"{base}/output.mjpg"

    def _live_buffer_prefixes(self) -> tuple[str, str]:
        directo = os.getenv("LIVE_BUFFER_CATEGORY", "directo").strip("/") or "directo"
        arbitraje = (
            os.getenv("ARBITRATION_BUFFER_CATEGORY", "arbitraje").strip("/")
            or "arbitraje"
        )
        return f"videos/{directo}/", f"videos/{arbitraje}/"

    def _assets_root(self) -> Path:
        return Path(__file__).resolve().parents[1] / "assets"

    def _public_assets_root(self) -> Path:
        return Path(__file__).resolve().parents[1] / ".web" / "public"

    def _asset_relative_to_absolute(self, relative_path: str) -> str:
        return str((self._assets_root() / relative_path).resolve())

    def _asset_relative_to_public_absolute(self, relative_path: str) -> str:
        return str((self._public_assets_root() / relative_path).resolve())

    def _asset_relative_to_public_url(self, relative_path: str) -> str:
        if not relative_path:
            return ""
        return f"/{relative_path.lstrip('/')}"

    # ── Analysis frame persistence ──────────────────────────────────
    def _frames_analizados_assets_dir(self) -> Path:
        return self._assets_root() / _FRAMES_ANALIZADOS_SUBDIR

    def _frames_analizados_public_dir(self) -> Path:
        return self._public_assets_root() / _FRAMES_ANALIZADOS_SUBDIR

    def _ensure_frames_analizados_dirs(self) -> None:
        self._frames_analizados_assets_dir().mkdir(parents=True, exist_ok=True)
        self._frames_analizados_public_dir().mkdir(parents=True, exist_ok=True)

    def _mirror_frame_to_public(self, src: Path) -> None:
        dst = self._frames_analizados_public_dir() / src.name
        try:
            if dst.exists():
                return
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
        except FileExistsError:
            pass
        except OSError as exc:
            log.warning("No se pudo reflejar %s en %s: %s", src, dst, exc)

    @staticmethod
    def _decode_data_url(value: str) -> bytes | None:
        if not value:
            return None
        encoded = value.split(",", 1)[1] if "," in value else value
        try:
            return base64.b64decode(encoded)
        except (ValueError, binascii.Error):
            return None

    def _frame_url(self, filename: str) -> str:
        if not filename:
            return ""
        return f"/{_FRAMES_ANALIZADOS_SUBDIR}/{filename}"

    def _persist_analysis_entry(
        self,
        entry_id: str,
        frame_b64: str,
        birds_eye_b64: str,
        metadata: dict[str, str],
    ) -> tuple[str, str]:
        self._ensure_frames_analizados_dirs()
        base_dir = self._frames_analizados_assets_dir()

        frame_url = ""
        birds_url = ""

        frame_bytes = self._decode_data_url(frame_b64)
        if frame_bytes:
            frame_path = base_dir / f"{entry_id}_frame.jpg"
            frame_path.write_bytes(frame_bytes)
            self._mirror_frame_to_public(frame_path)
            frame_url = self._frame_url(frame_path.name)

        birds_bytes = self._decode_data_url(birds_eye_b64)
        if birds_bytes:
            birds_path = base_dir / f"{entry_id}_birds.jpg"
            birds_path.write_bytes(birds_bytes)
            self._mirror_frame_to_public(birds_path)
            birds_url = self._frame_url(birds_path.name)

        payload = {
            **metadata,
            "frame": frame_url,
            "birds_eye": birds_url,
            "entry_id": entry_id,
        }
        meta_path = base_dir / f"{entry_id}.json"
        meta_path.write_text(json.dumps(payload, ensure_ascii=False))
        return frame_url, birds_url

    def _load_analysis_history_from_disk(self) -> list[dict[str, str]]:
        base_dir = self._frames_analizados_assets_dir()
        if not base_dir.exists():
            return []
        entries: list[tuple[str, dict[str, str]]] = []
        for meta_path in base_dir.glob("*.json"):
            try:
                raw = json.loads(meta_path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            entry = {str(k): str(v) for k, v in raw.items()}
            entry.setdefault("entry_id", meta_path.stem)
            for suffix in ("_frame.jpg", "_birds.jpg"):
                src = base_dir / f"{meta_path.stem}{suffix}"
                if src.exists():
                    self._mirror_frame_to_public(src)
            entries.append((meta_path.stem, entry))
        entries.sort(key=lambda item: item[0])
        return [entry for _, entry in entries]

    def _build_clip_preview_url(self, relative_path: str) -> str:
        """Build a preview URL with a cache-busting token.

        The same arbitration filename can be reused across saves if two events
        land in the same microsecond. A ``?t=`` suffix forces the browser to
        refetch the ``<video>`` source even when the path hasn't changed.
        """
        base = self._asset_relative_to_public_url(relative_path)
        if not base:
            return ""
        return f"{base}?t={int(time.time() * 1000)}"

    def _active_video_relative_path(self) -> str:
        if self.video_actual:
            return self.video_actual
        return self.latest_saved_clip

    def _selected_video_absolute_path(self) -> str:
        return self._asset_relative_to_absolute(self._active_video_relative_path())

    def _selected_video_source_id(self) -> str:
        active_path = self._active_video_relative_path()
        directo_prefix, arbitraje_prefix = self._live_buffer_prefixes()
        if active_path.startswith(directo_prefix) or active_path.startswith(
            arbitraje_prefix
        ):
            return os.getenv(
                "VISION_SOURCE_ID",
                f"rtsp:{os.getenv('SOURCE_RTSP_URL', f'rtsp://localhost:8554/{self._media_stream_path()}')}",
            )
        return f"video:{self._selected_video_absolute_path()}"

    async def _apply_library_snapshot(
        self,
        nuevo_diccionario: dict[str, list[str]],
    ) -> None:
        all_videos = {video for videos in nuevo_diccionario.values() for video in videos}
        selected_video = self.video_actual
        latest_saved_clip = self.latest_saved_clip
        asset_exists = False
        if selected_video:
            try:
                asset_exists = Path(
                    self._asset_relative_to_absolute(selected_video)
                ).exists()
            except OSError:
                asset_exists = False
        keep_selected_video = should_keep_selected_video(
            selected_video,
            latest_saved_clip,
            all_videos,
            asset_exists,
        )

        library_changed = nuevo_diccionario != self.biblioteca
        needs_drop_selection = bool(self.video_actual) and not keep_selected_video
        needs_clear_frame = (not self.video_actual) and (
            bool(self.frame_actual)
            or bool(self.birds_eye_actual)
            or self.frame_listo_para_enviar
        )
        clip_became_visible = bool(self.awaiting_saved_clip_visibility) and (
            self.awaiting_saved_clip_visibility in all_videos
        )
        if not (
            library_changed
            or needs_drop_selection
            or needs_clear_frame
            or clip_became_visible
        ):
            return

        async with self:
            if library_changed:
                self.biblioteca = nuevo_diccionario
            if self.video_actual and not keep_selected_video:
                self.video_actual = ""
                self.video_actual_url = ""
            if not self.video_actual:
                if self.frame_actual:
                    self.frame_actual = ""
                if self.birds_eye_actual:
                    self.birds_eye_actual = ""
                if self.frame_listo_para_enviar:
                    self.frame_listo_para_enviar = False

    async def _wait_until_saved_clip_visible(self, clip_path: str) -> bool:
        if not clip_path:
            return False
        timeout_seconds = max(
            2.0,
            float(os.getenv("WEB_SAVE_VISIBILITY_TIMEOUT_SECONDS", "15.0")),
        )
        poll_seconds = max(
            0.2,
            float(os.getenv("WEB_SAVE_VISIBILITY_POLL_SECONDS", "0.25")),
        )
        deadline = time.monotonic() + timeout_seconds

        while True:
            all_videos = {video for videos in self.biblioteca.values() for video in videos}
            if clip_path in all_videos:
                return True
            if time.monotonic() >= deadline:
                return False
            try:
                await self.actualizar_biblioteca(force=True)
            except Exception:  # noqa: BLE001
                log.debug(
                    "No se pudo refrescar la biblioteca mientras se esperaba el clip %s",
                    clip_path,
                    exc_info=True,
                )
            await asyncio.sleep(poll_seconds)

    async def _apply_operational_snapshot(
        self,
        relay_status: RelayStatusResponse | None,
        calibration_status: CalibrationStatusResponse,
        last_error: str,
    ) -> None:
        default_webrtc_url = self._default_webrtc_preview_url()
        default_mjpeg_url = self._default_mjpeg_preview_url()
        webrtc_url, mjpeg_url = resolve_live_preview_urls(
            relay_status,
            default_webrtc_url=default_webrtc_url,
            default_mjpeg_url=default_mjpeg_url,
        )
        preview_kind, calibration_preview_url = resolve_calibration_preview(
            relay_status,
            calibration_status,
            default_webrtc_url=default_webrtc_url,
            default_mjpeg_url=default_mjpeg_url,
        )

        streaming_preview_url = webrtc_url or mjpeg_url
        calibration_preview_image_url = (
            calibration_preview_url if preview_kind == "image" else ""
        )

        calibration_status_label = pretty_calibration_status(calibration_status.status)
        calibration_requested_source_seq = (
            str(int(calibration_status.requested_source_seq))
            if calibration_status.requested_source_seq is not None
            else "--"
        )
        calibration_homography_url = str(
            calibration_status.result_images.get("homography_plane") or ""
        )
        calibration_team_cluster_url = str(
            calibration_status.result_images.get("teams_cluster") or ""
        )
        calibration_loading = calibration_status.status == "calibrating"
        calibration_frames_info = (
            f"{int(calibration_status.frames_available)} / "
            f"{int(calibration_status.frames_required)} frames"
        )

        if relay_status is not None:
            live_buffer = relay_status.live_buffer
            latest_clip = (
                live_buffer.latest_clip if live_buffer.public_clip_enabled else ""
            )
            latest_saved_clip = live_buffer.latest_saved_clip
            latest_clip_url = self._asset_relative_to_public_url(latest_clip)
            streaming_resolucion = (
                f"{relay_status.width} x {relay_status.height}"
                if relay_status.width > 0 and relay_status.height > 0
                else "--"
            )
            streaming_fps = (
                f"{relay_status.source_fps:.0f}"
                if relay_status.source_fps > 0
                else "--"
            )
        else:
            live_buffer = None
            latest_clip = ""
            latest_saved_clip = ""
            latest_clip_url = ""
            streaming_resolucion = "--"
            streaming_fps = "--"

        output_url = self._default_output_preview_url()

        async with self:
            if self.streaming_preview_webrtc_url != webrtc_url:
                self.streaming_preview_webrtc_url = webrtc_url
            if self.streaming_preview_mjpeg_url != mjpeg_url:
                self.streaming_preview_mjpeg_url = mjpeg_url
            if self.streaming_preview_output_url != output_url:
                self.streaming_preview_output_url = output_url
            if self.streaming_preview_url != streaming_preview_url:
                self.streaming_preview_url = streaming_preview_url
            if self.calibration_preview_kind != preview_kind:
                self.calibration_preview_kind = preview_kind
            if self.calibration_preview_url != calibration_preview_url:
                self.calibration_preview_url = calibration_preview_url
            if self.calibration_preview_image_url != calibration_preview_image_url:
                self.calibration_preview_image_url = calibration_preview_image_url

            if relay_status is not None and live_buffer is not None:
                known_saved_count = max(0, int(self.live_buffer_saved_count))
                incoming_saved_count = max(0, int(live_buffer.saved_count or 0))
                stale_live_buffer_snapshot = incoming_saved_count < known_saved_count
                recent_save_confirmation = (
                    self.live_buffer_last_save_completed_at > 0.0
                    and (time.monotonic() - self.live_buffer_last_save_completed_at) < 3.0
                )
                saving_flag_is_stale = (
                    live_buffer.saving
                    and recent_save_confirmation
                    and incoming_saved_count <= known_saved_count
                )
                if self.streaming_running != relay_status.running:
                    self.streaming_running = relay_status.running
                if self.source_running != relay_status.source_running:
                    self.source_running = relay_status.source_running
                if self.streaming_source != relay_status.source_rtsp:
                    self.streaming_source = relay_status.source_rtsp
                if self.streaming_preview_backend != relay_status.preview_backend:
                    self.streaming_preview_backend = relay_status.preview_backend
                if self.buffer_actual != latest_clip:
                    self.buffer_actual = latest_clip
                if self.buffer_actual_url != latest_clip_url:
                    self.buffer_actual_url = latest_clip_url
                if not stale_live_buffer_snapshot:
                    if latest_saved_clip != self.latest_saved_clip:
                        self.latest_saved_clip = latest_saved_clip
                    if self.live_buffer_saved_count != incoming_saved_count:
                        self.live_buffer_saved_count = incoming_saved_count
                if (
                    not self.awaiting_saved_clip_visibility
                    and not stale_live_buffer_snapshot
                    and not saving_flag_is_stale
                    and self.live_buffer_saving != live_buffer.saving
                ):
                    self.live_buffer_saving = live_buffer.saving
                if (
                    not self.awaiting_saved_clip_visibility
                    and not stale_live_buffer_snapshot
                    and self.live_buffer_save_error != live_buffer.save_error
                ):
                    self.live_buffer_save_error = live_buffer.save_error
                live_buffer_window = float(live_buffer.window_seconds or 0)
                if self.live_buffer_window_seconds != live_buffer_window:
                    self.live_buffer_window_seconds = live_buffer_window
                live_buffer_available = float(live_buffer.available_seconds or 0)
                if self.live_buffer_available_seconds != live_buffer_available:
                    self.live_buffer_available_seconds = live_buffer_available
                if self.live_buffer_save_error:
                    self.ui_status_message = (
                        f"No se pudo guardar el clip de arbitraje: {self.live_buffer_save_error}"
                    )
                if self.streaming_resolucion != streaming_resolucion:
                    self.streaming_resolucion = streaming_resolucion
                if self.streaming_fps != streaming_fps:
                    self.streaming_fps = streaming_fps
                if self.streaming_frames_processed != relay_status.frames_processed:
                    self.streaming_frames_processed = relay_status.frames_processed
                if self.streaming_last_error != last_error:
                    self.streaming_last_error = last_error
            else:
                if self.streaming_running:
                    self.streaming_running = False
                if self.source_running:
                    self.source_running = False
                if self.streaming_source != "--":
                    self.streaming_source = "--"
                if self.streaming_preview_backend != "webrtc":
                    self.streaming_preview_backend = "webrtc"
                if self.buffer_actual:
                    self.buffer_actual = ""
                if self.buffer_actual_url:
                    self.buffer_actual_url = ""
                if self.live_buffer_saving:
                    self.live_buffer_saving = False
                if self.live_buffer_save_error:
                    self.live_buffer_save_error = ""
                if self.live_buffer_window_seconds != 0.0:
                    self.live_buffer_window_seconds = 0.0
                if self.live_buffer_available_seconds != 0.0:
                    self.live_buffer_available_seconds = 0.0
                if self.live_buffer_saved_count != 0:
                    self.live_buffer_saved_count = 0
                if self.live_buffer_last_save_completed_at != 0.0:
                    self.live_buffer_last_save_completed_at = 0.0
                if self.awaiting_saved_clip_visibility:
                    self.awaiting_saved_clip_visibility = ""
                if self.streaming_resolucion != "--":
                    self.streaming_resolucion = "--"
                if self.streaming_fps != "--":
                    self.streaming_fps = "--"
                if self.streaming_frames_processed != 0:
                    self.streaming_frames_processed = 0
                if self.streaming_last_error != last_error:
                    self.streaming_last_error = last_error

            if self.calibration_status_value != calibration_status.status:
                self.calibration_status_value = calibration_status.status
            if self.calibration_status_label != calibration_status_label:
                self.calibration_status_label = calibration_status_label
            if self.calibration_status_message != calibration_status.message:
                self.calibration_status_message = calibration_status.message
            if self.calibration_requested_source_seq != calibration_requested_source_seq:
                self.calibration_requested_source_seq = calibration_requested_source_seq
            if self.calibration_homography_url != calibration_homography_url:
                self.calibration_homography_url = calibration_homography_url
            if self.calibration_team_cluster_url != calibration_team_cluster_url:
                self.calibration_team_cluster_url = calibration_team_cluster_url
            if self.calibration_loading != calibration_loading:
                self.calibration_loading = calibration_loading
            if self.calibration_frames_info != calibration_frames_info:
                self.calibration_frames_info = calibration_frames_info

    async def _sync_from_runtime(self, *, force: bool = False) -> None:
        runtime = get_dashboard_runtime_service()
        await runtime.ensure_started()
        if force:
            await runtime.refresh_library(force=True)
            await runtime.refresh_operational(force=True)
        snapshot = await runtime.get_snapshot()
        await self._apply_library_snapshot(snapshot.library)
        await self._apply_operational_snapshot(
            snapshot.relay_status,
            snapshot.calibration_status,
            snapshot.last_error,
        )

    async def actualizar_biblioteca(self, *, force: bool = True):
        runtime = get_dashboard_runtime_service()
        await runtime.ensure_started()
        await runtime.refresh_library(force=force)
        snapshot = await runtime.get_snapshot()
        await self._apply_library_snapshot(snapshot.library)

    async def refresh_operational_state(self, *, force: bool = True):
        runtime = get_dashboard_runtime_service()
        await runtime.ensure_started()
        await runtime.refresh_operational(force=force)
        snapshot = await runtime.get_snapshot()
        await self._apply_operational_snapshot(
            snapshot.relay_status,
            snapshot.calibration_status,
            snapshot.last_error,
        )

    async def _run_live_sync_loop(self, *, poll_interval_seconds: float | None = None) -> None:
        if poll_interval_seconds is None:
            poll_interval_seconds = max(
                0.5,
                float(os.getenv("WEB_LIVE_SYNC_POLL_SECONDS", "2.0")),
            )
        await self._sync_from_runtime(force=False)
        try:
            while True:
                async with self:
                    if not self.live_sync_active:
                        break
                if not self._client_is_connected():
                    break
                snapshot = await get_dashboard_runtime_service().get_snapshot()
                async with self:
                    if not self.live_sync_active:
                        break
                if not self._client_is_connected():
                    break
                await self._apply_library_snapshot(snapshot.library)
                await self._apply_operational_snapshot(
                    snapshot.relay_status,
                    snapshot.calibration_status,
                    snapshot.last_error,
                )
                await asyncio.sleep(poll_interval_seconds)
        finally:
            if self._client_is_connected():
                async with self:
                    self.background_started = False

    @rx.event(background=True)
    async def start_live_sync(self):
        async with self:
            self.live_sync_active = True
            if self.background_started:
                return
            self.background_started = True

        await self._run_live_sync_loop()

    @rx.event
    def stop_live_sync(self):
        self.live_sync_active = False

    @rx.event
    def seleccionar_video(self, ruta: str):
        self.video_actual = ruta
        self.video_actual_url = self._asset_relative_to_public_url(ruta)
        self.frame_actual = ""
        self.birds_eye_actual = ""
        self.frame_listo_para_enviar = False
        self.analisis_status = ""
        self.analisis_decision = "--"
        self.analisis_linea_fuera_juego = "--"
        self.analisis_ultimo_defensor = "--"
        self.analisis_direccion_ataque = "--"
        self.analisis_jugadores = []
        self.selected_analysis_index = -1
        self.current_displayed_frame = ""
        self.current_displayed_birds_eye = ""
        self.current_displayed_decision = "--"
        self.current_displayed_linea = "--"
        self.current_displayed_defensor = "--"
        self.current_displayed_ataque = "--"
        self.current_displayed_tiempo = "--"
        self.current_displayed_offside_count = "--"
        self.current_displayed_players_count = "--"
        self.current_displayed_confianza = "--"
        self.ui_status_message = ""

    @rx.event
    def deseleccionar_video(self):
        self.video_actual = ""
        self.video_actual_url = ""

    @rx.event
    async def borrar_clip(self, ruta: str):
        abs_path = Path(self._asset_relative_to_absolute(ruta))
        public_path = Path(self._asset_relative_to_public_absolute(ruta))
        for path in (abs_path, public_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if self.video_actual == ruta:
            self.video_actual = ""
            self.video_actual_url = ""
        if self.latest_saved_clip == ruta:
            self.latest_saved_clip = ""
        await self.actualizar_biblioteca()

    @rx.event
    def seleccionar_analisis(self, idx: int):
        if 0 <= idx < len(self.analysis_history):
            entry = self.analysis_history[idx]
            self.selected_analysis_index = idx
            self.current_displayed_frame = entry.get("frame", "")
            self.current_displayed_birds_eye = entry.get("birds_eye", "")
            self.current_displayed_decision = entry.get("decision", "--")
            self.current_displayed_linea = entry.get("linea", "--")
            self.current_displayed_defensor = entry.get("defensor", "--")
            self.current_displayed_ataque = entry.get("ataque", "--")
            self.current_displayed_tiempo = entry.get("tiempo", "--")
            self.current_displayed_offside_count = entry.get("offside_count", "--")
            self.current_displayed_players_count = entry.get("players_count", "--")
            self.current_displayed_confianza = entry.get("confianza", "--")

    @rx.event
    def volver_al_video(self):
        self.selected_analysis_index = -1
        self.current_displayed_frame = ""
        self.current_displayed_birds_eye = ""

    @rx.event
    def load_persisted_analysis_history(self):
        if self.analysis_history_loaded:
            return
        entries = self._load_analysis_history_from_disk()
        if entries:
            self.analysis_history = entries
        self.analysis_history_loaded = True

    @rx.event
    async def borrar_analisis(self, idx: int):
        if not (0 <= idx < len(self.analysis_history)):
            return
        entry = self.analysis_history[idx]
        entry_id = entry.get("entry_id", "")
        if entry_id:
            base_dir = self._frames_analizados_assets_dir()
            public_dir = self._frames_analizados_public_dir()
            for suffix in ("_frame.jpg", "_birds.jpg", ".json"):
                for path in (
                    base_dir / f"{entry_id}{suffix}",
                    public_dir / f"{entry_id}{suffix}",
                ):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
        new_history = [e for i, e in enumerate(self.analysis_history) if i != idx]
        self.analysis_history = new_history
        if self.selected_analysis_index == idx:
            self.selected_analysis_index = -1
            self.current_displayed_frame = ""
            self.current_displayed_birds_eye = ""
        elif self.selected_analysis_index > idx:
            self.selected_analysis_index -= 1

    @rx.event
    def iniciar_grabacion(self):
        try:
            publish.single(
                topic="raspi/grabacion",
                payload="grabar",
                hostname="localhost",
                port=self._mqtt_port(),
            )
            self.ui_status_message = "Mensaje MQTT de grabación enviado."
        except Exception as exc:
            self.ui_status_message = f"Error enviando mensaje MQTT: {exc}"

    @rx.event
    async def iniciar_streaming_youtube(self):
        try:
            await get_dashboard_runtime_service().start_streaming()
            await self._sync_from_runtime(force=True)
            async with self:
                self.ui_status_message = "Streaming a YouTube iniciado."
        except Exception as exc:
            async with self:
                self.ui_status_message = f"Error iniciando el streaming de YouTube: {exc}"

    @rx.event
    async def iniciar_calibracion(self):
        async with self:
            self.calibration_loading = True
            self.calibration_homography_url = ""
            self.calibration_team_cluster_url = ""
            self.ui_status_message = ""
        try:
            await get_dashboard_runtime_service().start_calibration()
            await self._sync_from_runtime(force=True)
            async with self:
                if self.calibration_status_value != "calibrating":
                    self.calibration_loading = False
                self.ui_status_message = "Solicitud de calibración enviada."
        except Exception as exc:
            async with self:
                self.calibration_loading = False
                self.ui_status_message = f"No se pudo iniciar la calibración: {exc}"

    @rx.event
    async def consultar_estado_calibracion(self):
        await self._sync_from_runtime(force=True)

    async def _do_save_clip_arbitraje(self) -> None:
        async with self:
            if self.live_buffer_saving:
                return
            initial_message = describe_live_buffer_window(
                self.live_buffer_available_seconds,
                self.live_buffer_window_seconds,
            )
            self.live_buffer_saving = True
            self.live_buffer_save_error = ""
            self.awaiting_saved_clip_visibility = _PENDING_SAVE_VISIBILITY_TOKEN
            self.ui_status_message = initial_message

        error_message: str | None = None
        payload = None
        try:
            payload = await get_dashboard_runtime_service().save_live_buffer()
        except Exception as exc:  # noqa: BLE001
            error_message = f"No se pudo guardar el buffer de arbitraje: {exc}"

        async with self:
            if error_message is not None:
                self.ui_status_message = error_message
                self.awaiting_saved_clip_visibility = ""
                self.live_buffer_saving = False
                return
            if payload is None or not payload.clip_path:
                self.ui_status_message = (
                    "El guardado terminó sin un clip válido. Inténtalo otra vez."
                )
                self.awaiting_saved_clip_visibility = ""
                self.live_buffer_saving = False
                return
            saved_count = extract_live_buffer_saved_count(payload)
            self.video_actual = ""
            self.video_actual_url = ""
            self.latest_saved_clip = payload.clip_path
            self.awaiting_saved_clip_visibility = payload.clip_path
            if saved_count is not None:
                self.live_buffer_saved_count = max(
                    self.live_buffer_saved_count,
                    saved_count,
                )
            else:
                self.live_buffer_saved_count = max(
                    1,
                    self.live_buffer_saved_count + 1,
                )
            self.live_buffer_last_save_completed_at = time.monotonic()
            self.ui_status_message = "Guardando clip..."
            self.live_buffer_saving = True

        assert payload is not None
        clip_visible = await self._wait_until_saved_clip_visible(payload.clip_path)
        if clip_visible:
            ui_settle_seconds = max(
                0.0,
                float(os.getenv("WEB_SAVE_VISIBILITY_UI_SETTLE_SECONDS", "1.0")),
            )
            if ui_settle_seconds > 0:
                await asyncio.sleep(ui_settle_seconds)
        async with self:
            if self.awaiting_saved_clip_visibility == payload.clip_path:
                self.awaiting_saved_clip_visibility = ""
            self.live_buffer_saving = False
            if self.live_buffer_save_error:
                return
            if clip_visible:
                self.ui_status_message = "Clip de arbitraje guardado."
            else:
                self.ui_status_message = "Clip guardado, actualizando biblioteca..."

    @rx.event(background=True)
    async def guardar_clip_arbitraje(self):
        await self._do_save_clip_arbitraje()

    async def _capture_frame_at_time(self, tiempo: float) -> None:
        try:
            capture_time = float(tiempo)
        except (TypeError, ValueError):
            async with self:
                self.ui_status_message = "No se pudo interpretar el instante seleccionado."
            return

        if not self._active_video_relative_path():
            async with self:
                self.ui_status_message = "Selecciona primero un vídeo de arbitraje."
            return

        async with self:
            self.frame_analyzing = True

        request = AnalyzeFrameRequest(
            asset_path=self._active_video_relative_path(),
            time_seconds=capture_time,
            format="jpeg",
            source_id=self._selected_video_source_id(),
            allow_gui_if_needed=True,
        )

        try:
            result = await get_dashboard_runtime_service().analyze_frame(request)
        except Exception as exc:
            async with self:
                self.frame_analyzing = False
                self.ui_status_message = f"No se pudo analizar el frame: {exc}"
            return

        players = [
            {
                "jugador": f"P{int(player.index):02d}",
                "rol": pretty_label(player.label),
                "anchor": player.anchor_name or "--",
                "posicion": format_pitch_point(player.anchor_pitch_xy),
                "avance_x": format_float(player.leading_projected_x),
                "bbox": format_bbox(player.bbox_xyxy),
                "fuera_juego": "Sí" if player.is_offside_attacker else "No",
            }
            for player in result.players
        ]

        frame_data = str(result.annotated_frame_b64 or "")
        birds_eye_data = str(result.birds_eye_b64 or "")
        decision_label = pretty_decision(result.offside_decision)
        linea_value = format_float(result.offside_line_x)
        defensor_value = (
            f"P{int(result.last_defender):02d}"
            if result.last_defender is not None
            else "--"
        )
        ataque_value = pretty_attack_direction(result.attack_direction)

        offside_players = sum(1 for p in result.players if p.is_offside_attacker)
        total_players = len(result.players)
        tiempo_label = f"{capture_time:.2f}s"
        offside_count_label = str(offside_players)
        players_count_label = str(total_players)
        if result.offside_decision in ("offside", "onside"):
            confianza_label = "Alta" if result.offside_line_x is not None else "Media"
        else:
            confianza_label = "--"

        frame_url = ""
        birds_url = ""
        entry_id = ""
        if frame_data:
            entry_id = f"{int(time.time() * 1000)}"
            metadata = {
                "decision": decision_label,
                "linea": linea_value,
                "defensor": defensor_value,
                "ataque": ataque_value,
                "tiempo": tiempo_label,
                "offside_count": offside_count_label,
                "players_count": players_count_label,
                "confianza": confianza_label,
            }
            try:
                frame_url, birds_url = self._persist_analysis_entry(
                    entry_id, frame_data, birds_eye_data, metadata
                )
            except OSError as exc:
                log.warning("No se pudo persistir el frame analizado: %s", exc)

        async with self:
            self.frame_actual = frame_data
            self.birds_eye_actual = birds_eye_data
            self.frame_listo_para_enviar = bool(self.frame_actual)
            self.analisis_status = result.status
            self.analisis_decision = decision_label
            self.analisis_linea_fuera_juego = linea_value
            self.analisis_ultimo_defensor = defensor_value
            self.analisis_direccion_ataque = ataque_value
            self.analisis_jugadores = players
            if frame_url:
                entry = {
                    "entry_id": entry_id,
                    "frame": frame_url,
                    "birds_eye": birds_url,
                    "decision": decision_label,
                    "linea": linea_value,
                    "defensor": defensor_value,
                    "ataque": ataque_value,
                    "tiempo": tiempo_label,
                    "offside_count": offside_count_label,
                    "players_count": players_count_label,
                    "confianza": confianza_label,
                }
                self.analysis_history = self.analysis_history + [entry]
                self.selected_analysis_index = len(self.analysis_history) - 1
                self.current_displayed_frame = frame_url
                self.current_displayed_birds_eye = birds_url
                self.current_displayed_decision = decision_label
                self.current_displayed_linea = linea_value
                self.current_displayed_defensor = defensor_value
                self.current_displayed_ataque = ataque_value
                self.current_displayed_tiempo = tiempo_label
                self.current_displayed_offside_count = offside_count_label
                self.current_displayed_players_count = players_count_label
                self.current_displayed_confianza = confianza_label
            self.frame_analyzing = False
            self.ui_status_message = "Análisis de fuera de juego completado."

        if frame_data:
            await self._push_freeze_frame_to_youtube(frame_data)

    @rx.event
    async def capturar_frame(self, tiempo: float):
        await self._capture_frame_at_time(tiempo)

    @rx.event
    async def capturar_frame_desde_reproductor(self, payload: object):
        current_time, error = parse_arbitration_capture_payload(payload)
        if error:
            async with self:
                self.ui_status_message = error
            return

        assert current_time is not None
        await self._capture_frame_at_time(current_time)

    async def _push_freeze_frame_to_youtube(self, frame_data: str) -> None:
        try:
            _, encoded = frame_data.split(",", 1)
            image_bytes = base64.b64decode(encoded)
            response = await get_dashboard_runtime_service().freeze_frame(image_bytes)
        except Exception as exc:
            async with self:
                self.ui_status_message = f"Error enviando el frame congelado: {exc}"
            return

        duration = int(round(float(getattr(response, "duration_seconds", 0) or 0)))
        async with self:
            self.ui_status_message = (
                f"Frame enviado a YouTube durante {duration} segundos."
            )

    @rx.event
    async def enviar_frame_youtube(self):
        if not self.frame_actual:
            self.ui_status_message = "No hay frame anotado para enviar."
            return
        await self._push_freeze_frame_to_youtube(self.frame_actual)
