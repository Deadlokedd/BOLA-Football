import asyncio
import base64
import json
import os

import aiomqtt
import httpx
import paho.mqtt.publish as publish
import reflex as rx
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer


class VideoHandler(FileSystemEventHandler):
    def __init__(self, state_manager, loop):
        self.state_manager = state_manager
        self.loop = loop

    def on_any_event(self, event):
        if event.is_directory or event.src_path.endswith((".mp4", ".webm", ".mov")):
            self.loop.call_soon_threadsafe(
                lambda: asyncio.create_task(self.state_manager.actualizar_biblioteca())
            )


class VideoState(rx.State):
    biblioteca: dict[str, list[str]] = {}
    video_actual: str = ""
    frame_actual: str = ""
    frame_listo_para_enviar: bool = False

    # --- Variables del formulario de configuración ---
    color_equipo_a: str = ""
    color_equipo_b: str = ""
    color_portero_a: str = ""
    color_portero_b: str = ""
    color_arbitro: str = ""
    mostrar_formulario: bool = False

    # --- Eventos del formulario ---
    @rx.event
    def abrir_formulario(self):
        self.mostrar_formulario = True

    @rx.event
    def cerrar_formulario(self):
        self.mostrar_formulario = False

    @rx.event
    def set_color_equipo_a(self, val: str):
        self.color_equipo_a = val

    @rx.event
    def set_color_equipo_b(self, val: str):
        self.color_equipo_b = val

    @rx.event
    def set_color_portero_a(self, val: str):
        self.color_portero_a = val

    @rx.event
    def set_color_portero_b(self, val: str):
        self.color_portero_b = val

    @rx.event
    def set_color_arbitro(self, val: str):
        self.color_arbitro = val

    @rx.event
    def guardar_config(self):
        config = {
            "color_equipo_a": self.color_equipo_a,
            "color_equipo_b": self.color_equipo_b,
            "color_portero_a": self.color_portero_a,
            "color_portero_b": self.color_portero_b,
            "color_arbitro": self.color_arbitro,
        }
        os.makedirs("./assets/config", exist_ok=True)
        with open("./assets/config/config.json", "w") as f:
            json.dump(config, f, indent=4)

        self.cerrar_formulario()
        print("Configuración guardada en ./assets/config/config.json")

    @rx.event
    def reset_app(self):
        self.video_actual = ""
        self.frame_actual = ""
        self.frame_listo_para_enviar = False

    # --- Lógica de la biblioteca de vídeos ---
    async def actualizar_biblioteca(self):
        base_path = "assets/videos"
        nuevo_diccionario = {}

        if os.path.exists(base_path):
            for carpeta in sorted(os.listdir(base_path)):
                ruta_carpeta = os.path.join(base_path, carpeta)

                if os.path.isdir(ruta_carpeta):
                    videos = [
                        f"videos/{carpeta}/{f}"
                        for f in os.listdir(ruta_carpeta)
                        if f.endswith((".mp4", ".webm", ".mov"))
                    ]

                    if videos:
                        nuevo_diccionario[carpeta] = sorted(videos)

        async with self:
            self.biblioteca = nuevo_diccionario

    @rx.event(background=True)
    async def setup_watchdog(self):
        await self.actualizar_biblioteca()

        loop = asyncio.get_running_loop()
        handler = VideoHandler(self, loop)
        observer = Observer()

        if not os.path.exists("assets/videos"):
            os.makedirs("assets/videos", exist_ok=True)

        observer.schedule(handler, path="assets/videos", recursive=True)
        observer.start()

        try:
            while True:
                await asyncio.sleep(1)
        finally:
            observer.stop()
            observer.join()

    def seleccionar_video(self, ruta: str):
        self.video_actual = ruta
        self.frame_actual = ""
        self.frame_listo_para_enviar = False

    def _youtube_service_base_url(self) -> str:
        return os.getenv("YOUTUBE_SERVICE_URL", "http://localhost:8003").rstrip("/")

    async def capturar_frame(self, tiempo: float):
        print("\n----- EVENTO DESDE WEB -----")
        print("TIEMPO RECIBIDO DESDE VIDEO:", tiempo)
        print("VIDEO ACTUAL:", self.video_actual)

        if not self.video_actual:
            print("ERROR: no hay video seleccionado")
            return

        ruta_video = os.path.abspath(os.path.join("assets", self.video_actual))
        print("RUTA VIDEO ENVIADA A TIMECUTTER:", ruta_video)

        payload = {"video_path": ruta_video, "time_seconds": tiempo, "format": "jpeg"}

        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post("http://localhost:8001/extract-frame", json=payload)

            print("RESPUESTA TIMECUTTER:", r.status_code)

            if r.status_code == 200:
                imagen = base64.b64encode(r.content).decode()
                async with self:
                    self.frame_actual = f"data:image/jpeg;base64,{imagen}"
                    self.frame_listo_para_enviar = True

    @rx.event
    def iniciar_grabacion(self):
        try:
            publish.single(
                topic="raspi/grabacion",
                payload="grabar",
                hostname="localhost",
                port=1883,
            )
            print("Mensaje MQTT 'grabar' enviado a raspi/grabacion")
        except Exception as e:
            print(f"Error enviando mensaje MQTT: {e}")

    @rx.event
    async def iniciar_streaming_youtube(self):
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.post(
                    f"{self._youtube_service_base_url()}/start",
                )
                response.raise_for_status()
                print("Streaming a YouTube iniciado")
        except Exception as e:
            print(f"Error iniciando el streaming de YouTube: {e}")

    @rx.event
    async def enviar_frame_youtube(self):
        if not self.frame_actual:
            print("No hay frame capturado para enviar")
            return

        try:
            _, encoded = self.frame_actual.split(",", 1)
            image_bytes = base64.b64decode(encoded)

            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(
                    f"{self._youtube_service_base_url()}/freeze-frame",
                    content=image_bytes,
                    headers={"Content-Type": "image/jpeg"},
                )
                response.raise_for_status()
                print("Frame enviado a YouTube durante 5 segundos")
        except Exception as e:
            print(f"Error enviando el frame congelado a YouTube: {e}")


# --- NUEVO ESTADO PARA LA GRÁFICA EN TIEMPO REAL ---
class GraficaState(rx.State):
    datos: list[dict[str, float | int]] = []
    ultimo_valor: str = "--"

    @rx.event(background=True)
    async def escuchar_mqtt(self):
        """Se conecta a Mosquitto y mantiene el buffer circular de 60 elementos."""
        try:
            async with aiomqtt.Client("localhost") as client:
                await client.subscribe("graph/data")
                print("Conectado y escuchando datos de gráfica en graph/data")

                async for message in client.messages:
                    payload = message.payload.decode()
                    try:
                        nuevo_dato = json.loads(payload)
                        if not isinstance(nuevo_dato, dict):
                            print(f"Payload inválido recibido: {payload}")
                            continue

                        tiempo = nuevo_dato.get("time")
                        valor = nuevo_dato.get("value")

                        if tiempo is None or valor is None:
                            print(f"Faltan claves 'time' o 'value' en: {payload}")
                            continue

                        dato_normalizado = {
                            "time": tiempo,
                            "value": valor,
                        }

                        async with self:
                            self.datos.append(dato_normalizado)
                            self.ultimo_valor = str(valor)
                            # BUFFER CIRCULAR: Mantenemos solo los últimos 60 elementos
                            if len(self.datos) > 60:
                                self.datos = self.datos[-60:]

                    except json.JSONDecodeError:
                        print(f"JSON inválido recibido: {payload}")
        except Exception as e:
            print(f"Error de conexión MQTT para la gráfica: {e}")
