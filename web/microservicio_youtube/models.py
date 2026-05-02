from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field


_DEFAULT_STREAM_PATH = os.getenv("MEDIA_STREAM_PATH", "video").strip("/") or "video"


@dataclass(slots=True)
class RelaySettings:
    source_rtsp: str = os.getenv(
        "SOURCE_RTSP_URL",
        f"rtsp://localhost:8554/{_DEFAULT_STREAM_PATH}",
    )
    youtube_rtmp_url: str = os.getenv(
        "YOUTUBE_RTMP_URL",
        "rtmps://a.rtmps.youtube.com/live2",
    )
    youtube_stream_key: str = os.getenv("YOUTUBE_STREAM_KEY", "")
    vision_source_id: str = os.getenv("VISION_SOURCE_ID", "")
    media_stream_path: str = os.getenv("MEDIA_STREAM_PATH", _DEFAULT_STREAM_PATH)
    media_webrtc_base_url: str = os.getenv(
        "MEDIA_WEBRTC_BASE_URL",
        "http://localhost:8889",
    )
    overlay_scale: float = float(os.getenv("OVERLAY_SCALE", "0.24"))
    overlay_margin_px: int = int(os.getenv("OVERLAY_MARGIN_PX", "24"))
    output_fps: float = float(os.getenv("OUTPUT_FPS", "0"))
    reconnect_delay_seconds: float = float(os.getenv("RECONNECT_DELAY_SECONDS", "2"))
    max_failed_reads: int = int(os.getenv("MAX_FAILED_READS", "30"))
    rtsp_transport: str = os.getenv("RTSP_TRANSPORT", "tcp")
    ffmpeg_preset: str = os.getenv("FFMPEG_PRESET", "veryfast")
    video_bitrate: str = os.getenv("VIDEO_BITRATE", "4500k")
    audio_bitrate: str = os.getenv("AUDIO_BITRATE", "128k")
    freeze_duration_seconds: float = float(os.getenv("FREEZE_DURATION_SECONDS", "30"))
    preview_fps: float = float(os.getenv("PREVIEW_FPS", "12"))
    preview_encode_fps: float = float(os.getenv("PREVIEW_ENCODE_FPS", "4"))
    preview_max_width: int = int(os.getenv("PREVIEW_MAX_WIDTH", "960"))
    preview_jpeg_quality: int = int(os.getenv("PREVIEW_JPEG_QUALITY", "78"))
    vision_live_max_process_fps: float = float(
        os.getenv("VISION_LIVE_MAX_PROCESS_FPS", "5")
    )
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

    def is_rtsp_like_source(self) -> bool:
        source = self.source_rtsp.lower()
        return source.startswith(
            ("rtsp://", "rtsps://", "rtmp://", "http://", "https://")
        )

    def source_kind(self) -> str:
        return "stream" if self.is_rtsp_like_source() else "file"

    def resolved_source_description(self) -> str:
        if self.is_rtsp_like_source():
            return self.source_rtsp
        return str(Path(self.source_rtsp).expanduser().resolve())

    def resolved_vision_source_id(self) -> str:
        if self.vision_source_id:
            return self.vision_source_id
        if self.is_rtsp_like_source():
            return f"rtsp:{self.source_rtsp}"
        return f"video:{Path(self.source_rtsp).expanduser().resolve()}"

    def resolved_mjpeg_url(self) -> str:
        return f"{self.resolved_service_base_url()}/preview.mjpg"

    def resolved_webrtc_url(self) -> str:
        base = self.media_webrtc_base_url.rstrip("/")
        return f"{base}/{self.media_stream_path.strip('/')}/"

    def resolved_preview_url(self) -> str:
        return self.resolved_mjpeg_url()

    def resolved_service_base_url(self) -> str:
        base = os.getenv(
            "YOUTUBE_SERVICE_URL",
            f"http://localhost:{self.listen_port}",
        ).rstrip("/")
        return base


@dataclass(slots=True)
class LiveFrameSnapshot:
    frame: np.ndarray
    source_seq: int
    captured_at: float


class StartRequest(BaseModel):
    source_rtsp: str | None = None
    youtube_rtmp_url: str | None = None
    youtube_stream_key: str | None = None
    source_id: str | None = None
    output_fps: float | None = Field(default=None, gt=0)
