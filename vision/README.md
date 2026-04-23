# Vision

Pipeline de calibración, inferencia de pose y detección de fuera de juego. Corre en un proceso Python 3.10 separado y se expone al resto del sistema mediante un protocolo JSON-line sobre stdin/stdout.

## Runtime

El entorno canónico es `vision/venv/` con Python 3.10 (exigido por MMPose/mmcv). Se crea con:

```bash
bash install.sh   # desde la raíz del repositorio
```

Si los binarios Python tienen otro nombre en tu sistema:

```bash
PYTHON_VISION=python3.10 bash install.sh
```

## Ejecución aislada

Flujo interactivo con interfaz Qt (calibración + etiquetado + análisis):

```bash
INPUT_VIDEO_PATH="$PWD/data/raw/videos/match3_1.mp4" \
INPUT_TARGET_SEC=91 \
./vision/venv/bin/python -m vision.src.main
```

Sin corrección de lente:

```bash
... ./vision/venv/bin/python -m vision.src.main --nlc
```

Worker JSON-line (usado por `web.vision_bridge`):

```bash
./vision/venv/bin/python -m vision.src.worker
```

## Integración con el sistema

- `web.vision_bridge.client` mantiene el worker como subproceso persistente.
- El launcher `run_all.sh` resuelve el intérprete vía `VISION_PYTHON_EXECUTABLE` o `vision/venv/bin/python`.
- `INPUT_VIDEO_PATH` e `INPUT_TARGET_SEC` los exporta `run_all.sh`; sin ellas el proceso falla explícitamente.

## Estructura de módulos

| Ruta | Contenido |
|---|---|
| `src/main.py` | Entrada CLI del flujo interactivo |
| `src/worker.py` | Worker JSON-line para la web |
| `src/app/` | Orquestación, sesión y bridge runtime |
| `src/domain/` | Modelos, regla de fuera de juego, proyección y configuración |
| `src/services/` | MMPoseBackend (RTMPose-M 2D + MotionBERT 3D), pipeline y clasificador de equipos |
| `src/io/` | Persistencia, paths e intrínsecos de cámara |
| `src/rendering/` | Bird's-eye, frame anotado y visualizaciones de debug |
| `src/ui/` | Wizard PySide6 para calibración y etiquetado |
| `tests/` | Cobertura del pipeline visual y sus componentes |

## Tests

```bash
make test-vision
# o directamente:
QT_QPA_PLATFORM=offscreen ./vision/venv/bin/python -m pytest vision/tests -q
```
