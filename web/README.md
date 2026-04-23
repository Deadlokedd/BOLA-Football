# Web

Interfaz de usuario y servicios HTTP del sistema. Incluye la app Reflex, el bridge hacia el worker de visión y los microservicios de streaming, recorte y subida.

## Runtime

Entorno canónico: `.venv/` con Python 3.12. Se crea junto al entorno de visión con:

```bash
bash install.sh   # desde la raíz del repositorio
```

## Componentes

| Directorio | Puerto | Responsabilidad |
|---|---|---|
| `Web/` | 9094 / 9095 | App Reflex `BOLA` (frontend + backend) |
| `vision_bridge/` | — | Cliente JSON-RPC que gestiona el subproceso de visión |
| `microservicio_youtube/` | 8003 | Captura RTSP → overlay → RTMP + buffer de arbitraje |
| `microservicio_Timecutter/` | 8001 | Extrae frame de vídeo y lanza análisis de visión |
| `microservicio_upload/` | 8002 | Subida de archivos y activos |
| `microservicio_streaming/` | 8554 / 8889 / 1935 | MediaMTX: RTSP, WebRTC, RTMP |

## Arranque

La forma recomendada es desde la raíz con `run_all.sh` (ver README raíz). Para arrancar solo la app Reflex manualmente:

```bash
source .venv/bin/activate
cd web/Web
reflex run
```

## Rutas de la app

| Ruta | Descripción |
|---|---|
| `/` | Página de inicio |
| `/calibracion` | Calibración del campo y vista previa WebRTC |
| `/arbitraje` | Streaming, análisis de frames, biblioteca de clips |

## Transporte MediaMTX

| Protocolo | URL |
|---|---|
| RTSP | `rtsp://localhost:8554/video` |
| WebRTC preview | `http://localhost:8889/video/` |
| RTMP (entrada) | `rtmp://localhost:1935` |
| API MediaMTX | `http://localhost:9997` |

## Endpoints del relay de YouTube (`:8003`)

```
GET  /health
GET  /status
POST /start
POST /stop
GET  /calibration/status
POST /calibration/start
GET  /live-buffer/status
POST /live-buffer/save
GET  /preview.mjpg
POST /freeze-frame
```

## Variables de entorno relevantes

| Variable | Descripción |
|---|---|
| `SOURCE_RTSP_URL` | URL RTSP de la fuente en vivo |
| `YOUTUBE_RTMP_URL` / `YOUTUBE_STREAM_KEY` | Destino de retransmisión |
| `YOUTUBE_AUTO_START` | `1` para iniciar el relay al arrancar |
| `VISION_LIVE_MAX_PROCESS_FPS` | Frecuencia máxima de análisis en vivo |
| `LIVE_BUFFER_CATEGORY` | Categoría de destino del buffer en vivo |
| `ARBITRATION_BUFFER_CATEGORY` | Categoría de clips de arbitraje |
| `WEB_STATUS_POLL_SECONDS` | Intervalo de polling del dashboard (por defecto 2 s) |
| `REFLEX_FRONTEND_PORT` / `REFLEX_BACKEND_PORT` | Puertos de la app Reflex |

## Tests

```bash
make test-web           # tests del subsistema web
make smoke-bridge       # smoke del bridge visión↔web
make smoke-web-browser  # smoke end-to-end con Firefox headless
```
