# Web

Subsistema de interfaz y servicios HTTP del proyecto. Reune la app Reflex, el bridge hacia vision y los microservicios auxiliares para streaming, recorte, subida y publicacion del directo.

## Componentes

- `Web/`: app Reflex `BOLA`, con frontend y backend en los puertos `9094` y `9095`.
- `vision_bridge/`: cliente que mantiene un worker persistente de `vision`.
- `microservicio_streaming/`: MediaMTX para RTSP, RTMP, WebRTC y API local.
- `microservicio_youtube/`: relay RTSP -> overlay -> RTMP con endpoints de control.
- `microservicio_Timecutter/`: recorte de clips para arbitraje.
- `microservicio_upload/`: subida de archivos y activos relacionados.
- `tests/`: pruebas del runtime web, contratos y bridge.

## Runtime

El runtime canonico de este subsistema es `./.venv` y actualmente usa Python `3.12`.

Instalacion recomendada desde la raiz:

```bash
bash vision/scripts/setup.sh
source .venv/bin/activate
```

## Arranque

La forma recomendada de levantar todos los componentes coordinados es desde la raiz:

```bash
./run_all.sh
```

Si quieres levantar el stack con streaming local RTSP/WebRTC:

```bash
./run_all.sh streaming
```

Si solo quieres validar dependencias:

```bash
./run_all.sh --preflight-only
```

## App Reflex

La app principal vive en `web/Web/BOLA`. Usa Reflex y registra estas rutas:

- `/`
- `/calibracion`
- `/streaming`
- `/arbitraje`
- `/grafica`

Puertos por defecto:

- frontend: `9094`
- backend: `9095`

Variables de entorno relevantes:

- `REFLEX_FRONTEND_PORT`
- `REFLEX_BACKEND_PORT`
- `WEB_STATUS_POLL_SECONDS`
- `WEB_LIBRARY_DEBOUNCE_MS`

## Streaming y directo

MediaMTX se usa como capa de transporte local:

- RTSP: `rtsp://localhost:8554/video`
- RTMP: `rtmp://localhost:1935`
- WebRTC: `http://localhost:8889/video/`
- API: `http://localhost:9997`

El preview principal de la web usa WebRTC. El MJPEG expuesto por el relay de YouTube queda como fallback tecnico y de diagnostico.

El microservicio de YouTube expone por defecto:

- `GET /health`
- `GET /status`
- `POST /start`
- `POST /stop`
- `GET /calibration/status`
- `POST /calibration/start`
- `GET /live-buffer/status`
- `POST /live-buffer/save`
- `GET /preview.mjpg`
- `POST /freeze-frame`

## Variables de entorno habituales

- `SOURCE_RTSP_URL`
- `MEDIA_STREAM_PATH`
- `MEDIA_WEBRTC_BASE_URL`
- `YOUTUBE_RTMP_URL`
- `YOUTUBE_STREAM_KEY`
- `YOUTUBE_AUTO_START`
- `YOUTUBE_SERVICE_PORT`
- `TIMECUTTER_PORT`
- `UPLOAD_PORT`
- `MQTT_PORT`
- `LIVE_BUFFER_CATEGORY`
- `ARBITRATION_BUFFER_CATEGORY`
- `LIVE_BUFFER_PUBLISH_PUBLIC_CLIP`
- `VISION_LIVE_MAX_PROCESS_FPS`
- `PREVIEW_ENCODE_FPS`

## Desarrollo y pruebas

Tests del subsistema web:

```bash
make test-web
```

Smoke del bridge con vision:

```bash
make smoke-bridge
```

Smoke end-to-end de navegador:

```bash
make smoke-web-browser
```

## Documentacion relacionada

- [microservicio_streaming/README.md](/home/alfre/universidad/lpro/LPRO-25_26/web/microservicio_streaming/README.md)
- [microservicio_youtube/README.md](/home/alfre/universidad/lpro/LPRO-25_26/web/microservicio_youtube/README.md)

Los directorios `microservicio_Timecutter/` y `microservicio_upload/` contienen ejemplos y codigo fuente, aunque hoy no tenian un README dedicado.
