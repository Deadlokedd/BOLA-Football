# Microservicio YouTube

Microservicio para:

- leer el flujo RTSP `rtsp://localhost:8554/video`
- mantener en la esquina inferior izquierda el ultimo frame procesado disponible
- emitir el resultado a YouTube por RTMP
- congelar un frame enviado desde la web durante 5 segundos
- exponer MJPEG solo como fallback/diagnóstico mientras la web usa WebRTC de MediaMTX

## Comportamiento del procesado

El servicio desacopla tres tareas:

1. Captura RTSP
2. Procesado
3. Salida RTMP

La base del directo siempre es el RTSP original. El procesado de la esquina inferior izquierda no bloquea el stream principal: cuando termina, coge el frame mas reciente disponible. Mientras no haya un nuevo resultado procesado, se mantiene el ultimo overlay valido.

Si desde la web se pulsa `Enviar frame`, ese frame capturado pasa a ocupar toda la salida de YouTube durante 5 segundos. La captura RTSP y el procesado siguen vivos por debajo, asi que al terminar vuelve al momento actual del directo.

## Estructura

- `api.py`: endpoints FastAPI
- `service.py`: orquestacion RTSP -> overlay -> RTMP
- `models.py`: configuracion y modelos de entrada
- `video_ops.py`: operaciones puras de vídeo testeables
- `main.py`: punto de arranque `python -m`
- `processor.py`: punto de enganche para vuestro algoritmo real
- `requirements.txt`: dependencias Python

## Requisitos

- Python 3.10
- `ffmpeg` instalado en el sistema
- acceso al RTSP de origen
- URL RTMP de YouTube y, normalmente, `stream key`

## Variables de entorno utiles

```bash
export SOURCE_RTSP_URL="rtsp://localhost:8554/video"
export YOUTUBE_RTMP_URL="rtmp://a.rtmp.youtube.com/live2"
export YOUTUBE_STREAM_KEY="xxxx-xxxx-xxxx-xxxx-xxxx"
export YOUTUBE_SERVICE_PORT="8003"
export YOUTUBE_AUTO_START="1"
export FREEZE_DURATION_SECONDS="5"
export MEDIA_WEBRTC_BASE_URL="http://localhost:8889"
export VISION_LIVE_MAX_PROCESS_FPS="5"
export PREVIEW_ENCODE_FPS="4"
```

Si `YOUTUBE_STREAM_KEY` esta definido, el destino final sera:

```text
rtmp://a.rtmp.youtube.com/live2/<stream_key>
```

## Arranque

```bash
cd web/microservicio_youtube
source ../../.venv/bin/activate
python -m web.microservicio_youtube.main
```

## Endpoints

- `GET /health`: estado rapido
- `GET /status`: estado detallado
- `POST /start`: arranca la retransmision
- `POST /stop`: detiene la retransmision
- `GET /calibration/status`: estado de calibración del directo
- `POST /calibration/start`: solicita calibración
- `GET /live-buffer/status`: estado del buffer de arbitraje
- `POST /live-buffer/save`: guarda un clip de arbitraje
- `GET /preview.mjpg`: fallback MJPEG
- `POST /freeze-frame`: congela el frame enviado durante 5 segundos

## Ejemplos

Arrancar con la configuracion por defecto:

```bash
curl -X POST http://localhost:8003/start
```

Congelar un frame durante 5 segundos:

```bash
curl -X POST http://localhost:8003/freeze-frame \
  -H "Content-Type: image/jpeg" \
  --data-binary "@/ruta/a/frame.jpg"
```

## Integracion con la web

La web ya esta preparada para:

- mostrar el directo por WebRTC desde MediaMTX
- usar este microservicio para publicar a YouTube, calibrar y congelar frames
- capturar un frame de un clip guardado para arbitraje
