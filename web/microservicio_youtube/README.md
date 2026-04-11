# Microservicio YouTube

Microservicio para:

- leer el flujo RTSP `rtsp://localhost:8554/video`
- mantener en la esquina inferior izquierda el ultimo frame procesado disponible
- emitir el resultado a YouTube por RTMP
- congelar un frame enviado desde la web durante 5 segundos

## Comportamiento del procesado

El servicio desacopla tres tareas:

1. Captura RTSP
2. Procesado
3. Salida RTMP

La base del directo siempre es el RTSP original. El procesado de la esquina inferior izquierda no bloquea el stream principal: cuando termina, coge el frame mas reciente disponible. Mientras no haya un nuevo resultado procesado, se mantiene el ultimo overlay valido.

Si desde la web se pulsa `Enviar frame`, ese frame capturado pasa a ocupar toda la salida de YouTube durante 5 segundos. La captura RTSP y el procesado siguen vivos por debajo, asi que al terminar vuelve al momento actual del directo.

## Estructura

- `main.py`: API FastAPI y orquestacion RTSP -> overlay -> RTMP
- `processor.py`: punto de enganche para vuestro algoritmo real
- `requirements.txt`: dependencias Python

## Requisitos

- Python 3.12+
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
```

Si `YOUTUBE_STREAM_KEY` esta definido, el destino final sera:

```text
rtmp://a.rtmp.youtube.com/live2/<stream_key>
```

## Arranque

```bash
cd web/microservicio_youtube
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 main.py
```

## Endpoints

- `GET /health`: estado rapido
- `GET /status`: estado detallado
- `POST /start`: arranca la retransmision
- `POST /stop`: detiene la retransmision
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

- iniciar el stream a YouTube mediante un boton
- capturar un frame del video seleccionado
- enviar ese frame manualmente para congelarlo 5 segundos en YouTube
