## Estado

```bash
curl http://localhost:8003/status
```

## Arrancar el relay

```bash
curl -X POST http://localhost:8003/start
```

## Congelar un frame durante 5 segundos

```bash
curl -X POST http://localhost:8003/freeze-frame \
  -H "Content-Type: image/jpeg" \
  --data-binary "@/tmp/frame.jpg"
```
