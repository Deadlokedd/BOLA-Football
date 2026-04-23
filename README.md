# LPRO-25_26

Sistema de asistencia arbitral para futbol amateur. El repositorio une captura y transporte de video, una interfaz web para operacion arbitral y un worker de vision que genera anotaciones y estado de calibracion.

## Estructura

- `vision/`: pipeline de calibracion, etiquetado y deteccion de fuera de juego.
- `web/`: app Reflex, bridge con vision y microservicios HTTP.
- `mqtt/`: broker local usado por la interfaz y por el stack de servicios.
- `scripts/`: utilidades de preflight, smoke tests y limpieza.
- `data/`: entradas locales, resultados y artefactos temporales del flujo.

Cada subdirectorio principal tiene su propia guia:

- [vision/README.md](/home/alfre/universidad/lpro/LPRO-25_26/vision/README.md)
- [web/README.md](/home/alfre/universidad/lpro/LPRO-25_26/web/README.md)
- [mqtt/README.md](/home/alfre/universidad/lpro/LPRO-25_26/mqtt/README.md)
- [scripts/README.md](/home/alfre/universidad/lpro/LPRO-25_26/scripts/README.md)

## Runtimes

El proyecto trabaja con dos entornos Python separados:

- `./.venv`: runtime de web, microservicios y tests de integracion. Actualmente Python `3.12`.
- `./vision/venv`: runtime del worker de vision. Actualmente Python `3.10`.

El arranque canonico usa `run_all.sh`, que valida ambos runtimes antes de levantar servicios.

## Instalacion

```bash
bash vision/scripts/setup.sh
source .venv/bin/activate
```

El `setup.sh` prepara el entorno web y el de vision con las dependencias esperadas por el stack local.

## Arranque rapido

Validar dependencias sin arrancar servicios:

```bash
./run_all.sh --preflight-only
```

Levantar la app en local, sin preparar streaming RTSP/WebRTC:

```bash
./run_all.sh
```

Levantar la app con streaming local usando `data/raw/videos/match3_1.mp4`:

```bash
./run_all.sh streaming
```

Detener procesos gestionados por el launcher:

```bash
./stop_all.sh
```

## Servicios esperados

- Web Reflex: `http://localhost:9094`
- Backend Reflex: `http://localhost:9095`
- Timecutter: `http://localhost:8001`
- Upload: `http://localhost:8002`
- YouTube relay: `http://localhost:8003`
- MediaMTX WebRTC: `http://localhost:8889/video/`
- MQTT broker: `localhost:1883`

Si alguno de esos puertos ya esta ocupado, `run_all.sh` intenta reasignar puertos dinamicos para los servicios HTTP y falla temprano en los puertos fijos del transporte.

## Flujo del sistema

1. MediaMTX recibe la fuente RTSP y expone el preview por WebRTC.
2. La app web consume el preview, el estado del directo y las operaciones de arbitraje.
3. `web.vision_bridge` mantiene un worker persistente de `vision`.
4. `vision` devuelve anotaciones, bird's-eye, clasificacion y estado de calibracion.
5. El microservicio de YouTube compone overlays, publica a RTMP y mantiene el buffer de arbitraje.
6. MQTT sirve como canal local de coordinacion entre partes del stack.

## Comandos utiles

```bash
make preflight
make test
make test-web
make test-vision
make check-imports
make smoke-bridge
make smoke-web-browser
make clean-runtime
make clean-results
make clean-web-build
```

## Modos de `run_all.sh`

```text
local
streaming
--local
--streaming
--preflight-only
-h, --help
```

Ejemplos:

```bash
./run_all.sh
./run_all.sh local
./run_all.sh streaming
./run_all.sh --preflight-only
```

## Variables de entorno principales

- `VISION_PYTHON_EXECUTABLE`
- `VISION_SOURCE_ID`
- `VISION_ALLOW_GUI_IF_NEEDED`
- `VISION_APPLY_LENS_CORRECTION`
- `INPUT_VIDEO_PATH`
- `INPUT_TARGET_SEC`
- `SOURCE_RTSP_URL`
- `YOUTUBE_STREAM_KEY`
- `YOUTUBE_RTMP_URL`
- `YOUTUBE_AUTO_START`
- `YOUTUBE_SERVICE_PORT`
- `TIMECUTTER_PORT`
- `UPLOAD_PORT`
- `MQTT_PORT`
- `MEDIA_STREAM_PATH`
- `MEDIA_WEBRTC_BASE_URL`
- `LIVE_BUFFER_CATEGORY`
- `ARBITRATION_BUFFER_CATEGORY`
- `LIVE_BUFFER_PUBLISH_PUBLIC_CLIP`
- `VISION_LIVE_MAX_PROCESS_FPS`
- `PREVIEW_ENCODE_FPS`
- `WEB_STATUS_POLL_SECONDS`
- `WEB_LIBRARY_DEBOUNCE_MS`

`run_all.sh` define la fuente operativa unica del sistema y exporta:

- `INPUT_VIDEO_PATH`
- `INPUT_TARGET_SEC`

Si el fichero configurado no existe, el launcher falla antes de arrancar servicios.

El launcher persiste parte de la ultima configuracion efectiva en `.run/last_env.sh`.

## Validacion automatizada

Smoke end-to-end con Firefox headless:

```bash
make smoke-web-browser
```

Artefactos generados:

- `.run/logs/`: logs de arranque y servicios.
- `.run/manual_validation/`: capturas y resultados del smoke de navegador.

Requisitos locales del smoke:

- Firefox accesible desde `FIREFOX_BINARY` o desde el sistema.
- `geckodriver` accesible desde `GECKODRIVER` o una ruta conocida.
- `selenium` instalado en `./.venv`.
