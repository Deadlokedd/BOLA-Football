import cv2
import collections
import datetime
import threading
import signal
import time
import logging
import paho.mqtt.client as mqtt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


MQTT_BROKER  = "localhost"
MQTT_PORT    = 1883
MQTT_TOPIC   = "raspi/grabacion"
MQTT_TRIGGER = "grabar"


def guardar_ultimo_minuto(snapshot_frames, fps, width, height):
    """Guarda el snapshot (copia del buffer) en un MP4."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"clip_emergencia_{timestamp}.mp4"
    fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
    # fourcc = cv2.VideoWriter_fourcc(*"avc1") #<-- Cambia esto por si es el codec o algo
    out       = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    for frame in snapshot_frames:
        out.write(frame)

    out.release()
    log.info(f"[✓] Clip guardado: {filename}  ({len(snapshot_frames)} frames)")


class RTSPCaptura:
    MAX_HILOS_GUARDADO  = 3
    INTENTOS_RECONEXION = 5
    ESPERA_RECONEXION_S = 3

    def __init__(self, rtsp_url):
        self.rtsp_url        = rtsp_url
        self.cap             = None
        self.buffer_circular = None
        self.fps             = 30.0
        self.width           = 0
        self.height          = 0

        self._corriendo     = False
        self._lock_hilos    = threading.Lock()
        self._hilos_activos: list[threading.Thread] = []


        signal.signal(signal.SIGINT,  self._senal_parada)
        signal.signal(signal.SIGTERM, self._senal_parada)

        self._mqtt = mqtt.Client()
        self._mqtt.on_connect = self._on_mqtt_connect
        self._mqtt.on_message = self._on_mqtt_message

    def _on_mqtt_connect(self, client, userdata, flags, rc):
        if rc == 0:
            client.subscribe(MQTT_TOPIC)
            log.info(f"[MQTT] Conectado al broker. Escuchando '{MQTT_TOPIC}'")
        else:
            log.error(f"[MQTT] Error de conexión, código: {rc}")

    def _on_mqtt_message(self, client, userdata, msg):
        payload = msg.payload.decode("utf-8").strip().lower()
        log.info(f"[MQTT] Mensaje recibido en '{msg.topic}': '{payload}'")
        if payload == MQTT_TRIGGER:
            log.info("[MQTT] Trigger reconocido → guardando último minuto...")
            self._disparar_guardado_clip()



    def _senal_parada(self, signum, frame):
        log.info(f"[!] Señal {signum} recibida → deteniendo...")
        self._corriendo = False

    def _conectar(self) -> bool:
        for intento in range(1, self.INTENTOS_RECONEXION + 1):
            log.info(f"Conectando al stream (intento {intento}/{self.INTENTOS_RECONEXION})...")
            cap = cv2.VideoCapture(self.rtsp_url)
            if cap.isOpened():
                self.cap = cap
                self._leer_propiedades()
                return True
            cap.release()
            log.warning(f"Fallo. Reintentando en {self.ESPERA_RECONEXION_S}s...")
            time.sleep(self.ESPERA_RECONEXION_S)

        log.error("No se pudo conectar al stream.")
        return False

    def _leer_propiedades(self):
        fps        = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps   = fps if fps and fps == fps and fps > 0 else 30.0
        self.width  = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log.info(f"Stream: {self.width}x{self.height} @ {self.fps:.1f} FPS")


    def _disparar_guardado_clip(self):
        with self._lock_hilos:
            self._hilos_activos = [h for h in self._hilos_activos if h.is_alive()]
            n_activos = len(self._hilos_activos)

        if n_activos >= self.MAX_HILOS_GUARDADO:
            log.warning(f"Ya hay {n_activos} guardados en curso, ignorando petición.")
            return

        if not self.buffer_circular:
            log.warning("Buffer aún vacío, no hay nada que guardar.")
            return

        # Copia segura en el hilo principal antes de lanzar el hilo secundario
        snapshot = list(self.buffer_circular)

        hilo = threading.Thread(
            target=guardar_ultimo_minuto,
            args=(snapshot, self.fps, self.width, self.height),
            daemon=True,
        )
        with self._lock_hilos:
            self._hilos_activos.append(hilo)
        hilo.start()


    def iniciar(self):
        if not self._conectar():
            return

        tamaño_buffer        = int(self.fps * 60)
        self.buffer_circular = collections.deque(maxlen=tamaño_buffer)
        log.info(f"Buffer circular listo: {tamaño_buffer} frames (~60 s)")

        # Arrancar MQTT en hilo de red (no bloqueante)
        self._mqtt.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        self._mqtt.loop_start()

        self._corriendo      = True
        frames_sin_datos     = 0
        MAX_FRAMES_SIN_DATOS = int(self.fps * 10)

        while self._corriendo:
            ret, frame = self.cap.read()

            if not ret:
                frames_sin_datos += 1
                log.warning(f"Frame no recibido ({frames_sin_datos}/{MAX_FRAMES_SIN_DATOS})")
                if frames_sin_datos >= MAX_FRAMES_SIN_DATOS:
                    log.warning("Stream caído. Intentando reconectar...")
                    self.cap.release()
                    if self._conectar():
                        frames_sin_datos = 0
                        log.info("Reconectado.")
                    else:
                        log.error("Sin reconexión posible. Terminando.")
                        break
                else:
                    time.sleep(0.1)
                continue

            frames_sin_datos = 0
            self.buffer_circular.append(frame)

            # Hacer algo parecido para lo del algoritmo de deteccion de fuera de jeugo y descartamos el frame y sacamos la imput de la gráfica

        self._finalizar()


    def _finalizar(self):
        log.info("Liberando recursos...")
        self._mqtt.loop_stop()
        self._mqtt.disconnect()

        with self._lock_hilos:
            hilos = list(self._hilos_activos)
        for h in hilos:
            h.join()
            log.info("Hilo de guardado finalizado.")

        if self.cap:
            self.cap.release()

        log.info("Captura detenida.")


# --- Ejecución ---
if __name__ == "__main__":
    url_camara = "rtsp://localhost:8554/raspi2"
    captura = RTSPCaptura(url_camara)
    captura.iniciar()