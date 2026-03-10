import asyncio

from amqtt.broker import Broker

config = {
    "listeners": {
        "default": {
            "type": "tcp",
            "bind": "0.0.0.0:1883",
        }
    },
    "sys_interval": 10,
    "auth": {
        "allow-anonymous": True,
    },
}


async def start_broker():
    # amqtt usa la misma estructura que hbmqtt pero corregida
    broker = Broker(config)
    try:
        await broker.start()
        print("--- Broker amqtt iniciado (Compatible con Python 3.13) ---")
        while True:
            await asyncio.sleep(1)
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    try:
        asyncio.run(start_broker())
    except KeyboardInterrupt:
        print("Broker detenido por el usuario.")
