# MQTT

Broker MQTT local del proyecto. Su funcion es ofrecer un canal ligero de coordinacion entre la interfaz y el resto del stack durante la ejecucion local.

## Archivo principal

- `mqtt_broker.py`: levanta un broker `amqtt` escuchando en TCP.

## Comportamiento actual

- escucha en `0.0.0.0:${MQTT_PORT:-1883}`
- usa autenticacion anonima
- publica logs mediante el logger estandar de Python

El puerto se controla con la variable `MQTT_PORT`. Cuando arrancas el sistema con `./run_all.sh`, ese script resuelve el puerto y gestiona el proceso por ti.

## Arranque manual

Desde la raiz del repositorio:

```bash
source .venv/bin/activate
python -m mqtt.mqtt_broker
```

## Arranque integrado

Con el stack completo:

```bash
./run_all.sh
```

## Notas operativas

- `stop_all.sh` detiene el broker si fue levantado por `run_all.sh`.
- El broker esta pensado para desarrollo local y no aplica endurecimiento de seguridad.
- Si el puerto `1883` esta ocupado por otro proceso ajeno al stack, el launcher falla y te pide liberar el puerto o cambiar `MQTT_PORT`.
