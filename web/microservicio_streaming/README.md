# MediaMTX

MediaMTX es el servidor de transporte del stack web. Su papel actual es:

- recibir la fuente RTSP local
- servir el preview principal de la web por WebRTC
- mantener la API y puertos del transporte en local

## Arranque

```bash
./mediamtx
```

Preview principal por WebRTC:

```text
http://localhost:8889/video/
```

## Prueba rápida con ffmpeg

```bash
ffmpeg -re -f lavfi -i testsrc=size=1280x720:rate=30 \
  -c:v libx264 -preset veryfast -tune zerolatency -pix_fmt yuv420p -g 30 \
  -f rtsp rtsp://localhost:8554/video
```

## Notas

- La web usa WebRTC como preview principal.
- El MJPEG del relay de YouTube queda solo como fallback de diagnóstico.
- `pystream.py` ya no forma parte de la ruta operativa del proyecto.

