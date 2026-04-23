from __future__ import annotations

from datetime import datetime
import logging
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile

from web.assets import InvalidVideoAsset, build_upload_destination, sanitize_camera_id
from web.contracts import UploadResponse


log = logging.getLogger(__name__)

UPLOAD_MAX_BYTES = int(os.getenv("UPLOAD_MAX_BYTES", str(512 * 1024 * 1024)))
UPLOAD_CHUNK_BYTES = 1024 * 1024

app = FastAPI()


def _ensure_mp4_signature(header: bytes) -> None:
    if len(header) < 12 or b"ftyp" not in header[4:16]:
        raise HTTPException(status_code=400, detail="El archivo no es un MP4 valido")


async def _store_upload(file: UploadFile, destination: Path) -> int:
    bytes_written = 0
    try:
        with destination.open("wb") as handle:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > UPLOAD_MAX_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"El archivo supera el limite de {UPLOAD_MAX_BYTES} bytes",
                    )
                handle.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return bytes_written


@app.post("/upload", response_model=UploadResponse)
async def upload_video(camera_id: str, file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Solo se permiten archivos mp4")

    if file.content_type not in {"video/mp4", "application/mp4", "application/octet-stream", None}:
        raise HTTPException(status_code=400, detail="Content-Type no soportado para un MP4")

    try:
        sanitized_camera_id = sanitize_camera_id(camera_id)
    except InvalidVideoAsset as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    header = await file.read(32)
    await file.seek(0)
    _ensure_mp4_signature(header)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"{sanitized_camera_id}_{timestamp}.mp4"
    destination = build_upload_destination(sanitized_camera_id, filename)
    bytes_written = await _store_upload(file, destination.absolute_path)

    log.info(
        "Upload almacenado en %s (%s bytes)",
        destination.asset_path,
        bytes_written,
    )

    return UploadResponse(
        camera_id=sanitized_camera_id,
        filename=filename,
        status="guardado",
        asset_id=destination.asset_path,
        asset_path=destination.asset_path,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    uvicorn.run(
        app,
        host=os.getenv("UPLOAD_HOST", "0.0.0.0"),
        port=int(os.getenv("UPLOAD_PORT", "8002")),
    )
