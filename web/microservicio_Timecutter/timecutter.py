from __future__ import annotations

import asyncio
import base64
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

from web.assets import InvalidVideoAsset, ResolvedVideoAsset, resolve_video_request
from web.contracts import AnalyzeFrameRequest, AnalyzeFrameResponse
from web.vision_bridge import get_vision_bridge


app = FastAPI()
log = logging.getLogger(__name__)


executor = ThreadPoolExecutor(max_workers=4)
_PREWARM_THREAD: threading.Thread | None = None


@app.on_event("startup")
async def prewarm_vision_bridge() -> None:
    """Hide the heavy model bootstrap before the first frame-analysis request."""
    global _PREWARM_THREAD
    if os.getenv("TIMECUTTER_PREWARM_VISION", "1") == "0":
        return

    if _PREWARM_THREAD is not None and _PREWARM_THREAD.is_alive():
        return

    def _runner() -> None:
        log.info("Precalentando el pipeline batch de vision para analyze-frame")
        try:
            get_vision_bridge().warm_batch_pipeline()
        except Exception:  # noqa: BLE001
            log.exception("No se pudo precalentar el worker de vision para timecutter")
        else:
            log.info("Pipeline batch de vision listo para analyze-frame")

    _PREWARM_THREAD = threading.Thread(
        target=_runner,
        name="timecutter-vision-prewarm",
        daemon=True,
    )
    _PREWARM_THREAD.start()


def extract_frame_blocking(
    asset: ResolvedVideoAsset,
    time_seconds: float,
    fmt: str,
    source_id: str | None,
    allow_gui_if_needed: bool,
):
    frame, vision_response = analyze_frame_blocking(
        asset=asset,
        time_seconds=time_seconds,
        source_id=source_id,
        allow_gui_if_needed=allow_gui_if_needed,
    )

    processed_frame = _preferred_frame(
        vision_response.get("annotated_frame"),
        vision_response.get("image"),
    )
    if isinstance(processed_frame, np.ndarray):
        frame = processed_frame

    response_headers = _build_analysis_headers(vision_response)

    if fmt.lower() == "png":
        _, buffer = cv2.imencode(".png", frame)
        media_type = "image/png"
    else:
        _, buffer = cv2.imencode(".jpeg", frame)
        media_type = "image/jpeg"

    log.info("Frame extraido para %s en %.3fs", asset.asset_path, time_seconds)
    return buffer.tobytes(), media_type, response_headers


def _fallback_read_frame(asset: ResolvedVideoAsset, time_seconds: float) -> np.ndarray:
    if not os.path.exists(asset.absolute_path):
        raise HTTPException(status_code=404, detail="Video no encontrado")

    cap = cv2.VideoCapture(str(asset.absolute_path))
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="No se pudo abrir el video")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = total_frames / fps if fps > 0 else 0
        if time_seconds > duration or time_seconds < 0:
            raise HTTPException(status_code=400, detail="Tiempo fuera de rango")

        frame_number = int(time_seconds * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()
        if not success:
            raise HTTPException(status_code=400, detail="No se pudo extraer el frame")
    finally:
        cap.release()

    return frame


def analyze_frame_blocking(
    asset: ResolvedVideoAsset,
    time_seconds: float,
    source_id: str | None,
    allow_gui_if_needed: bool,
):
    log.info("Analizando asset %s en %.3fs", asset.asset_path, time_seconds)

    resolved_source_id = source_id or f"video:{asset.absolute_path}"
    bridge = get_vision_bridge()
    vision_response = bridge.analyze_video_frame(
        video_path=str(asset.absolute_path),
        time_seconds=time_seconds,
        source_id=resolved_source_id,
        allow_gui_if_needed=allow_gui_if_needed,
    )

    source_frame = vision_response.get("source_frame")
    if not isinstance(source_frame, np.ndarray):
        source_frame = _fallback_read_frame(asset, time_seconds)
    vision_response["source_frame"] = source_frame

    if not isinstance(vision_response.get("annotated_frame"), np.ndarray) and isinstance(
        vision_response.get("image"),
        np.ndarray,
    ):
        vision_response["annotated_frame"] = vision_response["image"]
    if not isinstance(vision_response.get("annotated_frame"), np.ndarray):
        vision_response["annotated_frame"] = source_frame
    return source_frame, vision_response


def _build_analysis_headers(vision_response: dict[str, object]) -> dict[str, str]:
    response_headers: dict[str, str] = {}
    offside_decision = str(vision_response.get("offside_decision") or "unknown")
    offside_line_x = vision_response.get("offside_line_x")
    last_defender_index = vision_response.get("last_defender_index")
    if vision_response.get("status") == "uncalibrated":
        offside_decision = "uncalibrated"

    response_headers["X-Offside-Decision"] = offside_decision
    if offside_line_x is not None:
        response_headers["X-Offside-Line-X"] = f"{float(offside_line_x):.4f}"
    if last_defender_index is not None:
        response_headers["X-Last-Defender"] = str(int(last_defender_index))
    return response_headers


def _preferred_frame(*candidates: object) -> np.ndarray | None:
    for candidate in candidates:
        if isinstance(candidate, np.ndarray):
            return candidate
    return None


def _encode_data_url(frame: np.ndarray | None) -> str | None:
    if not isinstance(frame, np.ndarray):
        return None
    success, buffer = cv2.imencode(".jpeg", frame)
    if not success:
        return None
    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _resolve_request_asset(request: AnalyzeFrameRequest) -> ResolvedVideoAsset:
    try:
        return resolve_video_request(
            asset_path=request.asset_path,
            video_path=request.video_path,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Asset no encontrado: {exc}") from exc
    except InvalidVideoAsset as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/extract-frame")
async def extract_frame(request: AnalyzeFrameRequest):
    asset = _resolve_request_asset(request)
    buffer, media_type, response_headers = await asyncio.get_event_loop().run_in_executor(
        executor,
        extract_frame_blocking,
        asset,
        request.time_seconds,
        request.format,
        request.source_id,
        request.allow_gui_if_needed,
    )

    return Response(
        content=buffer,
        media_type=media_type,
        headers=response_headers,
    )


@app.post("/analyze-frame", response_model=AnalyzeFrameResponse)
async def analyze_frame(request: AnalyzeFrameRequest):
    asset = _resolve_request_asset(request)
    frame, vision_response = await asyncio.get_event_loop().run_in_executor(
        executor,
        analyze_frame_blocking,
        asset,
        request.time_seconds,
        request.source_id,
        request.allow_gui_if_needed,
    )

    annotated_frame = _preferred_frame(
        vision_response.get("annotated_frame"),
        vision_response.get("image"),
    )
    birds_eye = vision_response.get("birds_eye")

    return AnalyzeFrameResponse(
        status=str(vision_response.get("status", "unknown")),
        source_id=request.source_id or f"video:{asset.absolute_path}",
        asset_id=asset.asset_path,
        asset_path=asset.asset_path,
        offside_decision=str(vision_response.get("offside_decision", "unknown")),
        offside_line_x=(
            float(vision_response["offside_line_x"])
            if vision_response.get("offside_line_x") is not None
            else None
        ),
        last_defender=(
            int(vision_response["last_defender_index"])
            if vision_response.get("last_defender_index") is not None
            else None
        ),
        attack_direction=(
            int(vision_response["attack_direction"])
            if vision_response.get("attack_direction") is not None
            else None
        ),
        players=list(vision_response.get("players", [])),
        annotated_frame_b64=_encode_data_url(
            annotated_frame if isinstance(annotated_frame, np.ndarray) else frame
        ),
        birds_eye_b64=_encode_data_url(
            birds_eye if isinstance(birds_eye, np.ndarray) else None
        ),
        headers=_build_analysis_headers(vision_response),
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    uvicorn.run(
        app,
        host=os.getenv("TIMECUTTER_HOST", "0.0.0.0"),
        port=int(os.getenv("TIMECUTTER_PORT", "8001")),
    )
