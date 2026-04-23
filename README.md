# BOLA — Sistema de asistencia arbitral para fútbol amateur

Captura vídeo en directo o pregrabado, ejecuta estimación de pose sobre los jugadores, proyecta sus posiciones en una vista cenital del campo, decide fuera de juego en tiempo real y publica todo en un dashboard web. Puede retransmitir con overlays a YouTube y guardar clips de arbitraje.

## Estructura

| Directorio | Responsabilidad |
|---|---|
| `vision/` | Calibración, inferencia de pose, proyección y decisión de fuera de juego |
| `web/` | App Reflex, bridge hacia visión y microservicios HTTP |
| `mqtt/` | Broker local para el canal de datos de la interfaz |
| `scripts/` | Preflight, smoke tests y limpieza |
| `data/` | Vídeos de entrada, resultados y artefactos de calibración |

## Dos entornos Python

El sistema exige dos entornos separados porque MMPose solo es compatible con Python 3.10 mientras que Reflex requiere 3.12.

| Ruta | Python | Uso |
|---|---|---|
| `.venv/` | 3.12 | Web, microservicios, tests de integración |
| `vision/venv/` | 3.10 | Worker de visión |

## Instalación desde cero

```bash
bash install.sh
```

Crea ambos entornos e instala todas las dependencias. Requiere `python3.12` y `python3.10` en el sistema. Si los binarios tienen otro nombre, expórtalos antes:

```bash
PYTHON_WEB=python3.12 PYTHON_VISION=python3.10 bash install.sh
```

## Arranque

```bash
# Solo app web (sin streaming RTSP/WebRTC)
./run_all.sh

# App web + streaming local con el vídeo configurado en INPUT_VIDEO_PATH
./run_all.sh streaming

# Validar dependencias sin arrancar servicios
./run_all.sh --preflight-only

# Detener todos los procesos gestionados
./stop_all.sh
```

## Servicios y puertos por defecto

| Servicio | URL |
|---|---|
| Dashboard web | `http://localhost:9094` |
| Backend Reflex | `http://localhost:9095` |
| Timecutter | `http://localhost:8001` |
| Upload | `http://localhost:8002` |
| YouTube relay | `http://localhost:8003` |
| WebRTC preview | `http://localhost:8889/video/` |
| RTSP | `rtsp://localhost:8554/video` |
| MQTT broker | `localhost:1883` |

Si algún puerto HTTP está ocupado, `run_all.sh` reasigna dinámicamente. Los puertos fijos de transporte (8554, 8889, 1935) deben estar libres.

## Flujo del sistema

```
[Vídeo / RTSP]
  → MediaMTX ──────────────────────────────► WebRTC preview → Browser
  → YouTubeRelayService
      → VisionBridgeClient (5 fps)
          → vision.src.worker (Python 3.10)
              → RTMPose-M (2D) + MotionBERT (3D)
              → proyección en plano del campo
              → decisión de fuera de juego
              → bird's-eye overlay (JPEG/base64)
      → FFmpeg → RTMP → YouTube
      → RollingLiveBuffer (buffer 120 s, guardado bajo demanda)
  → MQTT (graph/data) → GraficaState → gráfica en vivo
  → DashboardRuntimeService → VideoState → UI calibración + arbitraje
```

## Variables de entorno principales

| Variable | Descripción |
|---|---|
| `INPUT_VIDEO_PATH` | Ruta al vídeo local de entrada |
| `INPUT_TARGET_SEC` | Segundo inicial del análisis |
| `SOURCE_RTSP_URL` | URL RTSP de la fuente en vivo |
| `VISION_PYTHON_EXECUTABLE` | Ruta al intérprete de visión (por defecto `vision/venv/bin/python`) |
| `VISION_APPLY_LENS_CORRECTION` | `1` para aplicar corrección de lente |
| `VISION_LIVE_MAX_PROCESS_FPS` | Frecuencia máxima de análisis en vivo (por defecto 5) |
| `YOUTUBE_STREAM_KEY` | Clave de retransmisión a YouTube |
| `YOUTUBE_AUTO_START` | `1` para iniciar el relay al arrancar |
| `MQTT_PORT` | Puerto del broker (por defecto 1883) |

`run_all.sh` persiste la configuración efectiva en `.run/last_env.sh` tras cada arranque.

## Comandos de desarrollo

```bash
make preflight          # valida runtimes y módulos críticos
make test               # todos los tests
make test-web           # solo tests del subsistema web
make test-vision        # solo tests del subsistema de visión
make check-imports      # verifica imports de ambos runtimes
make smoke-bridge       # smoke del bridge visión↔web
make smoke-web-browser  # smoke end-to-end con Firefox headless
make clean-runtime      # elimina .run/, .states/ y caches
make clean-results      # elimina data/results/
make clean-web-build    # elimina web/Web/.web/
```

El smoke de navegador requiere Firefox y `geckodriver` accesibles en el sistema (o en `FIREFOX_BINARY` / `GECKODRIVER`).
