import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

app = FastAPI()


# -----------------------------
# MODELO DE PETICIÓN
# -----------------------------
class VideoRequest(BaseModel):
    video_path: str
    time_seconds: float
    format: str = "jpeg"


# -----------------------------
# THREAD POOL
# -----------------------------
executor = ThreadPoolExecutor(max_workers=4)


# -----------------------------
# FUNCION BLOQUEANTE
# -----------------------------
def extract_frame_blocking(video_path: str, time_seconds: float, fmt: str):

    print("\n----- PETICION RECIBIDA EN TIMECUTTER -----")
    print("VIDEO PATH:", video_path)
    print("TIEMPO RECIBIDO:", time_seconds)

    # comprobar video
    if not os.path.exists(video_path):
        print("ERROR: VIDEO NO EXISTE")
        raise HTTPException(status_code=404, detail="Video no encontrado")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("ERROR: NO SE PUDO ABRIR VIDEO")
        raise HTTPException(status_code=500, detail="No se pudo abrir el video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    duration = total_frames / fps if fps > 0 else 0

    print("FPS:", fps)
    print("TOTAL FRAMES:", total_frames)
    print("DURACION:", duration)

    if time_seconds > duration or time_seconds < 0:
        cap.release()
        print("ERROR: TIEMPO FUERA DE RANGO")
        raise HTTPException(status_code=400, detail="Tiempo fuera de rango")

    # ----------- CLAVE -------------
    frame_number = int(time_seconds * fps)

    print("FRAME CALCULADO:", frame_number)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    success, frame = cap.read()

    cap.release()

    if not success:
        print("ERROR: NO SE PUDO LEER FRAME")
        raise HTTPException(status_code=400, detail="No se pudo extraer el frame")

    ## TODO: Procesado

    # codificar imagen
    if fmt.lower() == "png":
        _, buffer = cv2.imencode(".png", frame)
        media_type = "image/png"
    else:
        _, buffer = cv2.imencode(".jpeg", frame)
        media_type = "image/jpeg"

    print("FRAME EXTRAIDO CORRECTAMENTE\n")

    return buffer.tobytes(), media_type


# -----------------------------
# ENDPOINT
# -----------------------------
@app.post("/extract-frame")
async def extract_frame(request: VideoRequest):

    print("PETICION HTTP RECIBIDA")

    buffer, media_type = await asyncio.get_event_loop().run_in_executor(
        executor,
        extract_frame_blocking,
        request.video_path,
        request.time_seconds,
        request.format,
    )

    return Response(content=buffer, media_type=media_type)


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
