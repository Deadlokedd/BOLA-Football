from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from .processor import process_frame
except ImportError:
    from processor import process_frame


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_SLATE_PATH = PROJECT_ROOT / "Web" / "assets" / "logo.png"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("microservicio_youtube")


@dataclass(slots=True)
class RelaySettings:
    source_rtsp: str = os.getenv("SOURCE_RTSP_URL", "rtsp://localhost:8554/video")
    youtube_rtmp_url: str = os.getenv(
        "YOUTUBE_RTMP_URL", "rtmp://a.rtmp.youtube.com/live2"
    )
    youtube_stream_key: str = os.getenv("YOUTUBE_STREAM_KEY", "")
    slate_image_path: str = os.getenv("SLATE_IMAGE_PATH", str(DEFAULT_SLATE_PATH))
    overlay_scale: float = float(os.getenv("OVERLAY_SCALE", "0.28"))
    overlay_margin_px: int = int(os.getenv("OVERLAY_MARGIN_PX", "24"))
    output_fps: float = float(os.getenv("OUTPUT_FPS", "0"))
    reconnect_delay_seconds: float = float(os.getenv("RECONNECT_DELAY_SECONDS", "2"))
    max_failed_reads: int = int(os.getenv("MAX_FAILED_READS", "30"))
    rtsp_transport: str = os.getenv("RTSP_TRANSPORT", "tcp")
    ffmpeg_preset: str = os.getenv("FFMPEG_PRESET", "veryfast")
    video_bitrate: str = os.getenv("VIDEO_BITRATE", "4500k")
    audio_bitrate: str = os.getenv("AUDIO_BITRATE", "128k")
    default_slate_seconds: float = float(os.getenv("DEFAULT_SLATE_SECONDS", "5"))
    listen_host: str = os.getenv("YOUTUBE_SERVICE_HOST", "0.0.0.0")
    listen_port: int = int(os.getenv("YOUTUBE_SERVICE_PORT", "8003"))

    def resolved_output_url(self) -> str:
        base = self.youtube_rtmp_url.rstrip("/")
        if self.youtube_stream_key:
            return f"{base}/{self.youtube_stream_key}"
        return base

    def masked_output_url(self) -> str:
        url = self.resolved_output_url()
        if not self.youtube_stream_key:
            return url
        return f"{self.youtube_rtmp_url.rstrip('/')}/***"


class StartRequest(BaseModel):
    source_rtsp: str | None = None
    youtube_rtmp_url: str | None = None
    youtube_stream_key: str | None = None
    slate_image_path: str | None = None
    output_fps: float | None = Field(default=None, gt=0)


class InterruptRequest(BaseModel):
    seconds: float = Field(default=5.0, ge=0.5, le=30.0)
    image_path: str | None = None


class YouTubeRelayService:
    def __init__(self, base_settings: RelaySettings):
        self.base_settings = base_settings
        self.settings = RelaySettings(**asdict(base_settings))
        self.lock = threading.RLock()
        self._reset_runtime_state()

    def _reset_runtime_state(self) -> None:
        self.stop_event = threading.Event()
        self.stream_ready = threading.Event()
        self.running = False
        self.started_at = 0.0
        self.last_error = ""
        self.width = 0
        self.height = 0
        self.source_fps = 0.0
        self.effective_fps = 30.0
        self.frames_read = 0
        self.frames_sent = 0
        self.frames_processed = 0
        self.last_processed_duration_ms = 0.0
        self.latest_source_frame: np.ndarray | None = None
        self.latest_source_seq = 0
        self.latest_source_ts = 0.0
        self.latest_processed_frame: np.ndarray | None = None
        self.latest_processed_seq = 0
        self.interrupt_until_monotonic = 0.0
        self.interrupt_image_path: str | None = None
        self.slate_cache_key: tuple[int, int, str] | None = None
        self.slate_cache_frame: np.ndarray | None = None
        self.cap: cv2.VideoCapture | None = None
        self.ffmpeg_process: subprocess.Popen[bytes] | None = None
        self.capture_thread: threading.Thread | None = None
        self.processor_thread: threading.Thread | None = None
        self.output_thread: threading.Thread | None = None

    def start(self, request: StartRequest | None = None) -> dict[str, Any]:
        with self.lock:
            if self.running:
                return self.status()

            settings = RelaySettings(**asdict(self.base_settings))
            if request is not None:
                for key, value in request.model_dump(exclude_none=True).items():
                    setattr(settings, key, value)

            if shutil.which("ffmpeg") is None:
                raise HTTPException(
                    status_code=500,
                    detail="No se ha encontrado ffmpeg en el sistema",
                )

            self.settings = settings
            self._reset_runtime_state()
            self.running = True
            self.started_at = time.time()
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

        log.info("Microservicio de YouTube arrancado")
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self.lock:
            if not self.running:
                return self.status()
            self.running = False
            self.stop_event.set()
            threads = [
                self.capture_thread,
                self.processor_thread,
                self.output_thread,
            ]

        for thread in threads:
            if thread is not None:
                thread.join(timeout=5)

        self._close_capture()
        self._stop_ffmpeg()

        with self.lock:
            self.stream_ready.clear()

        log.info("Microservicio de YouTube detenido")
        return self.status()

    def trigger_interrupt(
        self, seconds: float | None = None, image_path: str | None = None
    ) -> dict[str, Any]:
        duration = seconds or self.settings.default_slate_seconds
        resolved_path = self._resolve_image_path(image_path)
        if resolved_path is not None and not resolved_path.exists():
            raise HTTPException(
                status_code=400,
                detail=f"No existe la imagen solicitada: {resolved_path}",
            )

        with self.lock:
            self.interrupt_until_monotonic = time.monotonic() + duration
            self.interrupt_image_path = str(resolved_path) if resolved_path else None
            self.slate_cache_key = None
            self.slate_cache_frame = None

        log.info("Imagen estática activada durante %.1f segundos", duration)
        return self.status()

    def status(self) -> dict[str, Any]:
        with self.lock:
            seconds_remaining = max(
                0.0, self.interrupt_until_monotonic - time.monotonic()
            )
            return {
                "running": self.running,
                "source_rtsp": self.settings.source_rtsp,
                "youtube_output": self.settings.masked_output_url(),
                "width": self.width,
                "height": self.height,
                "source_fps": round(self.source_fps, 2),
                "output_fps": round(self.effective_fps, 2),
                "frames_read": self.frames_read,
                "frames_sent": self.frames_sent,
                "frames_processed": self.frames_processed,
                "latest_source_seq": self.latest_source_seq,
                "latest_processed_seq": self.latest_processed_seq,
                "last_processed_duration_ms": round(
                    self.last_processed_duration_ms, 2
                ),
                "interrupt_active": seconds_remaining > 0,
                "interrupt_seconds_remaining": round(seconds_remaining, 2),
                "started_at": self.started_at,
                "last_error": self.last_error,
            }

    def _capture_loop(self) -> None:
        consecutive_failures = 0

        while not self.stop_event.is_set():
            cap = self._get_or_open_capture()
            if cap is None:
                time.sleep(self.settings.reconnect_delay_seconds)
                continue

            success, frame = cap.read()
            if not success or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= self.settings.max_failed_reads:
                    log.warning("RTSP sin datos. Cerrando y reintentando conexión...")
                    self._close_capture()
                    consecutive_failures = 0
                    time.sleep(self.settings.reconnect_delay_seconds)
                else:
                    time.sleep(0.02)
                continue

            consecutive_failures = 0
            frame_h, frame_w = frame.shape[:2]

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
                        "Fuente RTSP detectada: %sx%s @ %.2f FPS",
                        self.width,
                        self.height,
                        self.effective_fps,
                    )

                self.latest_source_frame = frame
                self.latest_source_seq += 1
                self.latest_source_ts = time.time()
                self.frames_read += 1

            self.stream_ready.set()

    def _processor_loop(self) -> None:
        last_processed_source_seq = 0

        while not self.stop_event.is_set():
            if not self.stream_ready.wait(timeout=0.2):
                continue

            with self.lock:
                source_seq = self.latest_source_seq
                source_frame = self.latest_source_frame

            if source_frame is None or source_seq == last_processed_source_seq:
                time.sleep(0.01)
                continue

            frame_to_process = source_frame.copy()
            started_at = time.monotonic()

            try:
                processed_frame = process_frame(
                    frame_to_process,
                    frame_id=source_seq,
                    captured_at=time.time(),
                )
            except Exception as exc:
                self._remember_error(f"Error en el procesador: {exc}")
                log.exception("Error procesando frame")
                time.sleep(0.05)
                continue

            duration_ms = (time.monotonic() - started_at) * 1000
            normalized = self._normalize_frame(processed_frame)

            with self.lock:
                if normalized is not None:
                    self.latest_processed_frame = normalized
                    self.latest_processed_seq = source_seq
                self.frames_processed += 1
                self.last_processed_duration_ms = duration_ms

            last_processed_source_seq = source_seq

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
                processed_frame = self.latest_processed_frame
                interrupt_active = time.monotonic() < self.interrupt_until_monotonic
                custom_interrupt_path = self.interrupt_image_path

            if width <= 0 or height <= 0 or source_frame is None:
                time.sleep(0.02)
                continue

            if not self._ensure_ffmpeg_started(width=width, height=height, fps=fps):
                time.sleep(1.0)
                continue

            if interrupt_active:
                output_frame = self._get_slate_frame(
                    width=width,
                    height=height,
                    image_path=custom_interrupt_path or self.settings.slate_image_path,
                )
            else:
                output_frame = source_frame.copy()
                if processed_frame is not None:
                    output_frame = self._compose_with_overlay(
                        base_frame=output_frame,
                        processed_frame=processed_frame,
                    )

            if output_frame.shape[1] != width or output_frame.shape[0] != height:
                output_frame = cv2.resize(output_frame, (width, height))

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

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{self.settings.rtsp_transport}"
        )

        cap = cv2.VideoCapture(self.settings.source_rtsp, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            self._remember_error(
                f"No se pudo abrir el stream RTSP {self.settings.source_rtsp}"
            )
            log.warning("No se pudo abrir el stream RTSP, reintentando...")
            cap.release()
            return None

        with self.lock:
            self.cap = cap
        log.info("Conectado a %s", self.settings.source_rtsp)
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

        if current is not None and current.poll() is None:
            return True

        if current is not None and current.poll() is not None:
            self._stop_ffmpeg()

        output_url = self.settings.resolved_output_url()
        gop = max(int(round(fps)), 1)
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
            str(gop),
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
            output_url,
        ]

        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self._remember_error(f"No se pudo iniciar ffmpeg: {exc}")
            log.exception("No se pudo iniciar ffmpeg")
            return False

        with self.lock:
            self.ffmpeg_process = process

        log.info("FFmpeg publicando a %s", self.settings.masked_output_url())
        return True

    def _stop_ffmpeg(self) -> None:
        with self.lock:
            process = self.ffmpeg_process
            self.ffmpeg_process = None

        if process is None:
            return

        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass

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
            self._remember_error("FFmpeg terminó de forma inesperada")
            self._stop_ffmpeg()
            return False

        try:
            process.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError) as exc:
            self._remember_error(f"Error enviando frame a FFmpeg: {exc}")
            log.warning("FFmpeg ha dejado de aceptar frames, reiniciando...")
            self._stop_ffmpeg()
            return False

        with self.lock:
            self.frames_sent += 1
        return True

    def _compose_with_overlay(
        self, base_frame: np.ndarray, processed_frame: np.ndarray
    ) -> np.ndarray:
        output = base_frame.copy()
        overlay = self._normalize_frame(processed_frame)
        if overlay is None:
            return output

        base_h, base_w = output.shape[:2]
        target_w = max(160, int(base_w * self.settings.overlay_scale))
        scale = target_w / max(overlay.shape[1], 1)
        target_h = max(90, int(overlay.shape[0] * scale))

        max_overlay_h = int(base_h * 0.35)
        if target_h > max_overlay_h:
            scale = max_overlay_h / max(overlay.shape[0], 1)
            target_w = max(120, int(overlay.shape[1] * scale))
            target_h = max(80, int(overlay.shape[0] * scale))

        overlay_resized = cv2.resize(overlay, (target_w, target_h))

        padding = 10
        title_h = 28
        panel_w = target_w + padding * 2
        panel_h = target_h + padding * 2 + title_h
        x0 = min(self.settings.overlay_margin_px, max(base_w - panel_w, 0))
        y0 = max(base_h - panel_h - self.settings.overlay_margin_px, 0)
        x1 = min(x0 + panel_w, base_w)
        y1 = min(y0 + panel_h, base_h)

        cv2.rectangle(output, (x0, y0), (x1, y1), (18, 18, 18), thickness=-1)
        cv2.rectangle(output, (x0, y0), (x1, y1), (59, 104, 64), thickness=2)
        cv2.putText(
            output,
            "Procesado",
            (x0 + padding, y0 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )

        roi_y0 = y0 + title_h + padding
        roi_y1 = roi_y0 + target_h
        roi_x0 = x0 + padding
        roi_x1 = roi_x0 + target_w
        output[roi_y0:roi_y1, roi_x0:roi_x1] = overlay_resized
        return output

    def _get_slate_frame(self, width: int, height: int, image_path: str) -> np.ndarray:
        key = (width, height, image_path)
        with self.lock:
            if self.slate_cache_key == key and self.slate_cache_frame is not None:
                return self.slate_cache_frame.copy()

        slate = self._build_slate_frame(width=width, height=height, image_path=image_path)

        with self.lock:
            self.slate_cache_key = key
            self.slate_cache_frame = slate

        return slate.copy()

    def _build_slate_frame(self, width: int, height: int, image_path: str) -> np.ndarray:
        background = np.full((height, width, 3), 12, dtype=np.uint8)
        cv2.putText(
            background,
            "Emision temporal",
            (40, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (240, 240, 240),
            3,
            cv2.LINE_AA,
        )

        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            cv2.putText(
                background,
                "Imagen no disponible",
                (40, height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (220, 220, 220),
                2,
                cv2.LINE_AA,
            )
            return background

        image_bgr = self._to_bgr(image)
        scale = min((width * 0.6) / image_bgr.shape[1], (height * 0.6) / image_bgr.shape[0])
        scale = max(scale, 0.1)
        target_w = max(1, int(image_bgr.shape[1] * scale))
        target_h = max(1, int(image_bgr.shape[0] * scale))
        resized = cv2.resize(image_bgr, (target_w, target_h))

        x0 = (width - target_w) // 2
        y0 = (height - target_h) // 2
        y1 = y0 + target_h
        x1 = x0 + target_w

        has_alpha = image.ndim == 3 and image.shape[2] == 4
        if has_alpha:
            alpha = cv2.resize(image[:, :, 3], (target_w, target_h)).astype(np.float32) / 255.0
            alpha = alpha[:, :, None]
            roi = background[y0:y1, x0:x1].astype(np.float32)
            blended = resized.astype(np.float32) * alpha + roi * (1.0 - alpha)
            background[y0:y1, x0:x1] = blended.astype(np.uint8)
        else:
            background[y0:y1, x0:x1] = resized

        return background

    def _normalize_frame(self, frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None:
            return None
        if not isinstance(frame, np.ndarray):
            return None
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim != 3:
            return None
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if frame.shape[2] == 3:
            return frame
        return None

    def _to_bgr(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame

    def _resolve_image_path(self, image_path: str | None) -> Path | None:
        if not image_path:
            return None
        candidate = Path(image_path)
        if candidate.is_absolute():
            return candidate
        return (BASE_DIR / candidate).resolve()

    def _remember_error(self, message: str) -> None:
        with self.lock:
            self.last_error = message


settings = RelaySettings()
relay_service = YouTubeRelayService(settings)

app = FastAPI(title="Microservicio YouTube RTSP->RTMP")


@app.on_event("startup")
def on_startup() -> None:
    if os.getenv("YOUTUBE_AUTO_START", "0") == "1":
        relay_service.start()


@app.on_event("shutdown")
def on_shutdown() -> None:
    relay_service.stop()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "service": relay_service.status(),
    }


@app.get("/status")
def status() -> dict[str, Any]:
    return relay_service.status()


@app.post("/start")
def start_relay(request: StartRequest | None = None) -> dict[str, Any]:
    return relay_service.start(request=request)


@app.post("/stop")
def stop_relay() -> dict[str, Any]:
    return relay_service.stop()


@app.post("/interrupt")
def interrupt_stream(request: InterruptRequest | None = None) -> dict[str, Any]:
    if request is None:
        return relay_service.trigger_interrupt()
    return relay_service.trigger_interrupt(
        seconds=request.seconds,
        image_path=request.image_path,
    )


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.listen_host,
        port=settings.listen_port,
    )
