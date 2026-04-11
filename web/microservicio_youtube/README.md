# Microservicio YouTube

Microservicio para:

- leer el flujo RTSP `rtsp://localhost:8554/video`
- procesar frames sin bloquear la entrada
- mantener en la esquina inferior izquierda el ultimo resultado procesado valido
- emitir el resultado a YouTube por RTMP
- mostrar una imagen estatica durante 5 segundos y volver al directo actual

## Comportamiento del procesado

El servicio desacopla tres tareas:

1. Captura RTSP
2. Procesado
3. Salida RTMP

La captura siempre conserva el frame mas reciente. El procesador no intenta ir frame a frame: cuando termina una ejecucion, toma el frame mas nuevo disponible en ese instante. Si el procesado tarda mas que el stream original, el overlay de la esquina inferior izquierda no cambia hasta que haya un nuevo resultado.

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
export SLATE_IMAGE_PATH="/ruta/a/imagen.png"
export YOUTUBE_SERVICE_PORT="8003"
export YOUTUBE_AUTO_START="1"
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
- `POST /interrupt`: muestra imagen estatica durante unos segundos

## Ejemplos

Arrancar con la configuracion por defecto:

```bash
curl -X POST http://localhost:8003/start
```

Mostrar la imagen estatica durante 5 segundos:

```bash
curl -X POST http://localhost:8003/interrupt \
  -H "Content-Type: application/json" \
  -d '{"seconds": 5}'
```

Mostrar una imagen concreta:

```bash
curl -X POST http://localhost:8003/interrupt \
  -H "Content-Type: application/json" \
  -d '{"seconds": 5, "image_path": "/ruta/a/cartela.png"}'
```

## Donde meter vuestro procesamiento real

Editad `processor.py` y sustituid la funcion `process_frame(...)` por vuestra logica. El microservicio ya garantiza:

- no procesar todos los frames
- saltar siempre al frame mas reciente cuando termina el procesamiento
- mantener el ultimo overlay valido mientras no exista uno nuevo
- no pausar el directo cuando se muestra la imagen estatica
