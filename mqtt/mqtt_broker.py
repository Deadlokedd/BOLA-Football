import asyncio
import logging
import os

from amqtt.broker import Broker

config = {
    "listeners": {
        "default": {
            "type": "tcp",
            "bind": f"0.0.0.0:{int(os.getenv('MQTT_PORT', '1883'))}",
        }
    },
    "sys_interval": 10,
    "auth": {
        "allow-anonymous": True,
    },
}


log = logging.getLogger(__name__)


async def start_broker():
    broker = Broker(config)
    try:
        await broker.start()
        log.info("Broker amqtt iniciado")
        while True:
            await asyncio.sleep(1)
    except Exception:
        log.exception("Error ejecutando el broker MQTT")


if __name__ == "__main__":
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        asyncio.run(start_broker())
    except KeyboardInterrupt:
        log.info("Broker detenido por el usuario.")
