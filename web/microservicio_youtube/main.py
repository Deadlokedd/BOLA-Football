from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

try:
    from .processor import process_frame
except ImportError:
    from processor import process_frame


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
    overlay_scale: float = float(os.getenv("OVERLAY_SCALE", "0.28"))
    overlay_margin_px: int = int(os.getenv("OVERLAY_MARGIN_PX", "24"))
    output_fps: float = float(os.getenv("OUTPUT_FPS", "0"))
    reconnect_delay_seconds: float = float(os.getenv("RECONNECT_DELAY_SECONDS", "2"))
    max_failed_reads: int = int(os.getenv("MAX_FAILED_READS", "30"))
    rtsp_transport: str = os.getenv("RTSP_TRANSPORT", "tcp")
    ffmpeg_preset: str = os.getenv("FFMPEG_PRESET", "veryfast")
    video_bitrate: str = os.getenv("VIDEO_BITRATE", "4500k")
    audio_bitrate: str = os.getenv("AUDIO_BITRATE", "128k")
    freeze_duration_seconds: float = float(os.getenv("FREEZE_DURATION_SECONDS", "5"))
    listen_host: str = os.getenv("YOUTUBE_SERVICE_HOST", "0.0.0.0")
    listen_port: int = int(os.getenv("YOUTUBE_SERVICE_PORT", "8003"))

    def resolved_output_url(self) -> str:
        base = self.youtube_rtmp_url.rstrip("/")
        if self.youtube_stream_key:
            return f"{base}/{self.youtube_stream_key}"
        return base

    def masked_output_url(self) -> str:
        if not self.youtube_stream_key:
            return self.youtube_rtmp_url.rstrip("/")
        return f"{self.youtube_rtmp_url.rstrip('/')}/***"


class StartRequest(BaseModel):
    source_rtsp: str | None = None
    youtube_rtmp_url: str | None = None
    youtube_stream_key: str | None = None
    output_fps: float | None = Field(default=None, gt=0)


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
        self.freeze_frame: np.ndarray | None = None
        self.freeze_until_monotonic = 0.0
        self.freeze_updated_at = 0.0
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

    def set_freeze_frame(
        self, image_bytes: bytes, content_type: str | None = None
    ) -> dict[str, Any]:
        if not image_bytes:
            raise HTTPException(status_code=400, detail="No se ha enviado ninguna imagen")

        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        normalized = self._normalize_frame(decoded)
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
        return self.status()

    def status(self) -> dict[str, Any]:
        with self.lock:
            seconds_remaining = max(
                0.0, self.freeze_until_monotonic - time.monotonic()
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
                "freeze_active": seconds_remaining > 0,
                "freeze_seconds_remaining": round(seconds_remaining, 2),
                "freeze_updated_at": self.freeze_updated_at,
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
                    log.warning("RTSP sin datos. Cerrando y reintentando conexion...")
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

            normalized = self._normalize_frame(processed_frame)
            duration_ms = (time.monotonic() - started_at) * 1000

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
                freeze_frame = self.freeze_frame
                freeze_active = time.monotonic() < self.freeze_until_monotonic

            if width <= 0 or height <= 0 or source_frame is None:
                time.sleep(0.02)
                continue

            if not self._ensure_ffmpeg_started(width=width, height=height, fps=fps):
                time.sleep(1.0)
                continue

            if freeze_active and freeze_frame is not None:
                output_frame = cv2.resize(freeze_frame, (width, height))
            else:
                output_frame = source_frame.copy()
                if processed_frame is not None:
                    output_frame = self._compose_with_overlay(
                        base_frame=output_frame,
                        overlay_frame=processed_frame,
                    )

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
            self._remember_error("FFmpeg termino de forma inesperada")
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
        self, base_frame: np.ndarray, overlay_frame: np.ndarray
    ) -> np.ndarray:
        output = base_frame.copy()
        overlay = self._normalize_frame(overlay_frame)
        if overlay is None:
            return output

        base_h, base_w = output.shape[:2]
        margin = max(self.settings.overlay_margin_px, 0)
        max_w = max(1, base_w - margin * 2)
        max_h = max(1, int(base_h * 0.35))
        desired_w = max(1, int(base_w * self.settings.overlay_scale))

        scale = min(
            desired_w / max(overlay.shape[1], 1),
            max_w / max(overlay.shape[1], 1),
            max_h / max(overlay.shape[0], 1),
        )
        scale = max(scale, 0.01)

        target_w = max(1, int(overlay.shape[1] * scale))
        target_h = max(1, int(overlay.shape[0] * scale))
        overlay_resized = cv2.resize(overlay, (target_w, target_h))

        x0 = max(min(margin, base_w - target_w), 0)
        y0 = max(base_h - target_h - margin, 0)
        x1 = min(x0 + target_w, base_w)
        y1 = min(y0 + target_h, base_h)
        overlay_crop = overlay_resized[: y1 - y0, : x1 - x0]
        output[y0:y1, x0:x1] = overlay_crop
        return output

    def _normalize_frame(self, frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None or not isinstance(frame, np.ndarray):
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


@app.post("/freeze-frame")
async def set_freeze_frame(request: Request) -> dict[str, Any]:
    image_bytes = await request.body()
    return relay_service.set_freeze_frame(
        image_bytes=image_bytes,
        content_type=request.headers.get("content-type"),
    )


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.listen_host,
        port=settings.listen_port,
    )
