from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class LiveBufferStatus(ContractModel):
    enabled: bool = False
    category: str = ""
    saved_category: str = ""
    latest_clip: str = ""
    latest_saved_clip: str = ""
    segment_count: int = 0
    published_count: int = 0
    saved_count: int = 0
    saving: bool = False
    save_error: str = ""
    pending_segments: int = 0
    window_seconds: int = 0
    available_seconds: float = 0.0
    dropped_frames: int = 0
    public_clip_enabled: bool = False


class RelayStatusResponse(ContractModel):
    running: bool = False
    source_running: bool = False
    source_rtsp: str = "--"
    source_kind: str = "stream"
    source_id: str = ""
    vision_source_id: str = ""
    youtube_output: str = ""
    youtube_ready: bool = False
    youtube_configuration_error: str = ""
    preview_url: str = ""
    preview_webrtc_url: str = ""
    preview_mjpeg_url: str = ""
    preview_backend: Literal["webrtc", "mjpeg"] = "webrtc"
    live_buffer: LiveBufferStatus = Field(default_factory=LiveBufferStatus)
    width: int = 0
    height: int = 0
    source_fps: float = 0.0
    output_fps: float = 0.0
    frames_read: int = 0
    frames_sent: int = 0
    frames_processed: int = 0
    latest_source_seq: int = 0
    latest_processed_seq: int = 0
    latest_processed_source_seq: int | None = None
    last_processed_duration_ms: float = 0.0
    freeze_active: bool = False
    freeze_seconds_remaining: float = 0.0
    freeze_updated_at: float = 0.0
    started_at: float = 0.0
    last_error: str = ""
    processor_target_fps: float = 0.0
    processor_skipped_frames: int = 0
    preview_target_fps: float = 0.0
    preview_skipped_frames: int = 0
    ffmpeg_running: bool = False


class CalibrationStatusResponse(ContractModel):
    status: str = "uncalibrated"
    message: str = ""
    source_id: str = ""
    requested_source_seq: int | None = None
    frames_available: int = 0
    frames_required: int = 0
    updated_at: float = 0.0
    frozen_preview_url: str = ""
    result_images: dict[str, str] = Field(default_factory=dict)


class LiveBufferEnvelope(ContractModel):
    status: str = "ok"
    source_id: str = ""
    live_buffer: LiveBufferStatus = Field(default_factory=LiveBufferStatus)


class SaveLiveBufferResponse(ContractModel):
    status: str = "ok"
    clip_path: str = ""
    source_id: str = ""
    live_buffer: LiveBufferStatus = Field(default_factory=LiveBufferStatus)


class UploadResponse(ContractModel):
    camera_id: str
    filename: str
    status: str
    asset_id: str
    asset_path: str


class AnalyzeFramePlayer(ContractModel):
    index: int = 0
    label: str = ""
    anchor_name: str = ""
    anchor_pitch_xy: list[float] | None = None
    leading_projected_x: float | None = None
    bbox_xyxy: list[float] | None = None
    is_offside_attacker: bool = False


class AnalyzeFrameResponse(ContractModel):
    status: str = "unknown"
    source_id: str = ""
    asset_id: str = ""
    asset_path: str = ""
    offside_decision: str = "unknown"
    offside_line_x: float | None = None
    last_defender: int | None = None
    attack_direction: int | None = None
    players: list[AnalyzeFramePlayer] = Field(default_factory=list)
    annotated_frame_b64: str | None = None
    birds_eye_b64: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)


class AnalyzeFrameRequest(ContractModel):
    asset_path: str | None = None
    video_path: str | None = None
    time_seconds: float
    format: str = "jpeg"
    source_id: str | None = None
    allow_gui_if_needed: bool = True


class GraphPoint(ContractModel):
    time: float | int | str
    value: float | int


class FreezeFrameResponse(ContractModel):
    status: str = "ok"
    duration_seconds: float = 0.0
