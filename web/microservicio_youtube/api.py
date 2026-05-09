from __future__ import annotations

import logging
import os
import shutil
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from web.contracts import (
    CalibrationStatusResponse,
    FreezeFrameResponse,
    LiveBufferEnvelope,
    RelayStatusResponse,
    SaveLiveBufferResponse,
)

from .models import RelaySettings, StartRequest
from .service import YouTubeRelayService


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

settings = RelaySettings()
relay_service = YouTubeRelayService(settings)

app = FastAPI(title="Microservicio YouTube RTSP->RTMP")


@app.on_event("startup")
def on_startup() -> None:
    relay_service.ensure_source_pipeline(
        publish=os.getenv("YOUTUBE_AUTO_START", "0") == "1"
    )


@app.on_event("shutdown")
def on_shutdown() -> None:
    relay_service.shutdown()


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "service": relay_service.status().model_dump(),
    }


@app.get("/status", response_model=RelayStatusResponse)
def status() -> RelayStatusResponse:
    return relay_service.status()


@app.post("/start", response_model=RelayStatusResponse)
def start_relay(request: StartRequest | None = None) -> RelayStatusResponse:
    return relay_service.start(request=request)


@app.post("/stop", response_model=RelayStatusResponse)
def stop_relay() -> RelayStatusResponse:
    return relay_service.stop()


@app.get("/calibration/status", response_model=CalibrationStatusResponse)
def calibration_status() -> CalibrationStatusResponse:
    return relay_service.calibration_status()


@app.post("/calibration/start", response_model=CalibrationStatusResponse)
def start_calibration() -> CalibrationStatusResponse:
    return relay_service.start_calibration()


@app.get("/live-buffer/status", response_model=LiveBufferEnvelope)
def live_buffer_status() -> LiveBufferEnvelope:
    return relay_service.live_buffer_status()


@app.post("/live-buffer/save", response_model=SaveLiveBufferResponse)
def save_live_buffer() -> SaveLiveBufferResponse:
    return relay_service.save_live_buffer_clip()


@app.get("/preview.mjpg")
def preview_mjpeg() -> StreamingResponse:
    return StreamingResponse(
        relay_service.preview_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/output.mjpg")
def output_mjpeg() -> StreamingResponse:
    return StreamingResponse(
        relay_service.output_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/preview/frozen.jpg")
def preview_frozen() -> Response:
    payload = relay_service.calibration_preview_jpeg_bytes()
    if payload is None:
        raise HTTPException(status_code=404, detail="No hay frame congelado disponible.")
    return Response(content=payload, media_type="image/jpeg")


@app.get("/calibration/result/{artifact_name}")
def calibration_result_image(artifact_name: str) -> Response:
    allowed = {
        "homography_plane.jpg": "image/jpeg",
        "homography_plane.png": "image/png",
        "teams_cluster.jpg": "image/jpeg",
        "teams_cluster.png": "image/png",
    }
    media_type = allowed.get(artifact_name)
    if media_type is None:
        raise HTTPException(status_code=404, detail="Artefacto de calibración no soportado.")
    payload = relay_service.calibration_result_image_bytes(artifact_name)
    if payload is None:
        raise HTTPException(status_code=404, detail="El artefacto solicitado no está disponible.")
    return Response(content=payload, media_type=media_type)


@app.post("/freeze-frame", response_model=FreezeFrameResponse)
async def set_freeze_frame(request: Request) -> FreezeFrameResponse:
    image_bytes = await request.body()
    return relay_service.set_freeze_frame(
        image_bytes=image_bytes,
        content_type=request.headers.get("content-type"),
    )
