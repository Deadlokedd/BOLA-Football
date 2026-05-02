# MQTT

Broker MQTT local. Actúa como canal de coordinación entre el stack de servicios y la interfaz web durante la ejecución local (topic principal: `graph/data` con datos de fuera de juego en tiempo real).

## Comportamiento

- Escucha en `0.0.0.0:${MQTT_PORT:-1883}`
- Autenticación anónima
- Gestionado automáticamente por `run_all.sh` / `stop_all.sh`

## Arranque manual

```bash
source .venv/bin/activate
python -m mqtt.mqtt_broker
```

Si el puerto 1883 está ocupado por otro proceso, el launcher falla. Cámbialo con `MQTT_PORT`.
