import json
import random
import time
from datetime import datetime

import paho.mqtt.client as mqtt

# Configuración
BROKER = "localhost"  # Cambia por la IP de la máquina si no es local
PORT = 1883
TOPIC = "raspi/datos_grafica"


def generar_datos_prueba():
    # Creamos un cliente MQTT
    client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)

    try:
        # Conexión al broker
        client.connect(BROKER, PORT, 60)
        print(f"Conectado al broker {BROKER}. Enviando datos a {TOPIC}...")
        print("Presiona Ctrl+C para detener.")

        while True:
            # 1. Generamos un valor aleatorio (ej. entre 0 y 100)
            valor_aleatorio = round(random.uniform(10.0, 90.0), 2)

            # 2. Obtenemos la hora actual para el eje X
            tiempo_actual = datetime.now().strftime("%H:%M:%S")

            # 3. Creamos el payload JSON exacto que espera tu GraficaState
            # El estado espera: {"tiempo": str, "valor": float}
            payload = {"tiempo": tiempo_actual, "valor": valor_aleatorio}

            # 4. Publicamos el mensaje
            mensaje_json = json.dumps(payload)
            client.publish(TOPIC, mensaje_json)

            print(f"Enviado: {mensaje_json}")

            # Esperamos 1 segundo antes de enviar el siguiente punto
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nSimulación detenida por el usuario.")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.disconnect()


if __name__ == "__main__":
    generar_datos_prueba()
