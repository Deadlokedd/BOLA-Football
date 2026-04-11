## Estado

```bash
curl http://localhost:8003/status
```

## Arrancar el relay

```bash
curl -X POST http://localhost:8003/start
```

## Forzar una cartela de 5 segundos

```bash
curl -X POST http://localhost:8003/interrupt \
  -H "Content-Type: application/json" \
  -d '{"seconds": 5}'
```

## Forzar una cartela custom

```bash
curl -X POST http://localhost:8003/interrupt \
  -H "Content-Type: application/json" \
  -d '{"seconds": 5, "image_path": "/tmp/cartela.png"}'
```
