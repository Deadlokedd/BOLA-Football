from fastapi import FastAPI, File, UploadFile, HTTPException
import shutil
from datetime import datetime
import uvicorn
import os

app = FastAPI()

@app.post("/upload")
async def upload_video(camera_id: str, file: UploadFile = File(...)):
    
    # Validar formato del archivo
    if not file.filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Solo se permiten archivos mp4")

    # Generar timestamp legible
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Nombre final del archivo
    filename = f"{camera_id}_{timestamp}.mp4"

    # Ruta del proyecto
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)

    # Carpeta por cámara
    video_dir = os.path.join(project_root, "Web", "assets", "videos", camera_id)
    os.makedirs(video_dir, exist_ok=True)

    # Ruta completa del archivo
    file_path = os.path.join(video_dir, filename)

    # Guardar archivo
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "camera_id": camera_id,
        "filename": filename,
        "status": "guardado",
        "path": f"videos/{camera_id}/{filename}"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)