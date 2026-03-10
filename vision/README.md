# Vision

<p align="center">
  <img src="https://github.com/user-attachments/assets/05b06217-6995-4ee5-878f-7d57e270c40c" width="45%" alt="Resultado 1">
  <img src="https://github.com/user-attachments/assets/5dd0208d-fe0a-41ea-8b2e-130e2184521c" width="45%" alt="Resultado 2">
</p>

## Estructura

```
vision/
├── pyproject.toml                     # Paquete instalable con pip
├── scripts/
│   └── setup.sh                       # Creación de venv + instalación
├── src/                               
│   ├── __init__.py                    # API pública del módulo
│   ├── config.py                      # Parámetros de modelos, vídeo, campo y homografía
│   ├── paths.py                       # Rutas I/O (solo para CLI)
│   ├── main.py                        # Script CLI
│   ├── pipeline.py                    # Orquestador del pipeline de detección de fuera de juego
│   ├── pose2d.py                      # Estimación de pose 2D 
│   ├── pose3d.py                      # Lifting 3D con MotionBERT
│   ├── homography.py                  # Calibración de homografía (manual / hardcoded)
│   ├── projection.py                  # Proyección de keypoints elevados sobre el campo
│   ├── visualization.py               # Visualización
│   └── utils/
│       ├── io_handler.py              # I/O de archivos y directorios
│       └── video.py                   # Extracción de clips y lectura de frames con ffmpeg/OpenCV
└── extras/                            
    ├── gpu_info.py                    # Información de GPU
    └── field.html                     # Visualización HTML del campo
```

## Instalación

### Requisitos previos

- Ubuntu / Debian (u otro sistema basado en APT)
- Python 3.11
- GPU con CUDA (recomendado) o CPU
- `ffmpeg` instalado en el sistema

### Crear entorno e instalar dependencias

```bash
cd vision
bash scripts/setup.sh          # GPU con CUDA 12.1 (por defecto)
bash scripts/setup.sh --cpu    # Sin GPU
source .venv/bin/activate
```

El script `setup.sh` instala Python 3.11 (si no está disponible), crea el entorno virtual e instala todas las dependencias.

## Uso

### CLI

```bash
python -m src.main
```

Los vídeos de entrada se leen de `data/raw/videos/` y los resultados se guardan en `data/results/visualization/`.
