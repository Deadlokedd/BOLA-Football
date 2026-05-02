from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from web.vision_bridge import get_vision_bridge


log = logging.getLogger(__name__)

_LAST_VALID_BIRDS_EYE: np.ndarray | None = None
_LAST_VALID_PROCESSED_FRAME_ID: int | None = None

_MQTT_TOPIC = os.getenv("GRAPH_MQTT_TOPIC", "graph/data")
_MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
_MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
_MQTT_MIN_INTERVAL_SECONDS = max(
    0.0,
    float(os.getenv("GRAPH_MQTT_MIN_INTERVAL_SECONDS", "0.5")),
)

_MQTT_LOCK = threading.Lock()
_MQTT_CLIENT = None
_MQTT_CLIENT_STARTED = False
_MQTT_LAST_PUBLISHED_AT: float = 0.0
_MQTT_LAST_PUBLISHED_VALUE: int | None = None
_MQTT_WARNED_UNAVAILABLE = False


def _get_mqtt_client():
    """Return a lazily-created, background-connected paho client, or None if unavailable."""
    global _MQTT_CLIENT, _MQTT_CLIENT_STARTED, _MQTT_WARNED_UNAVAILABLE

    if _MQTT_CLIENT is not None:
        return _MQTT_CLIENT

    try:
        import paho.mqtt.client as mqtt  # noqa: WPS433
    except ImportError:
        if not _MQTT_WARNED_UNAVAILABLE:
            log.warning("paho-mqtt no disponible; gráfica en tiempo real deshabilitada.")
            _MQTT_WARNED_UNAVAILABLE = True
        return None

    try:
        client = mqtt.Client(client_id=f"vision-processor-{os.getpid()}")
    except TypeError:
        client = mqtt.Client()

    try:
        client.connect_async(_MQTT_HOST, _MQTT_PORT, keepalive=30)
        client.loop_start()
        _MQTT_CLIENT_STARTED = True
    except Exception as exc:  # noqa: BLE001
        log.warning("No se pudo iniciar cliente MQTT para la gráfica: %s", exc)
        return None

    _MQTT_CLIENT = client
    return _MQTT_CLIENT


def _publish_offside_count(count: int) -> None:
    """Publish the current offside-attacker count to the live graph topic."""
    global _MQTT_LAST_PUBLISHED_AT, _MQTT_LAST_PUBLISHED_VALUE

    with _MQTT_LOCK:
        now = time.monotonic()
        value_changed = _MQTT_LAST_PUBLISHED_VALUE != count
        interval_elapsed = (now - _MQTT_LAST_PUBLISHED_AT) >= _MQTT_MIN_INTERVAL_SECONDS
        if not value_changed and not interval_elapsed:
            return

        client = _get_mqtt_client()
        if client is None:
            return

        payload = json.dumps(
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "value": int(count),
            }
        )
        try:
            client.publish(_MQTT_TOPIC, payload, qos=0, retain=False)
        except Exception as exc:  # noqa: BLE001
            log.debug("No se pudo publicar punto de gráfica en MQTT: %s", exc)
            return

        _MQTT_LAST_PUBLISHED_AT = now
        _MQTT_LAST_PUBLISHED_VALUE = int(count)


def process_frame_payload(
    frame: np.ndarray,
    frame_id: int | None = None,
    captured_at: float | None = None,
    source_id: str | None = None,
) -> dict[str, object]:
    """Return the latest bird's-eye minimap plus metadata for the live relay."""
    global _LAST_VALID_BIRDS_EYE
    global _LAST_VALID_PROCESSED_FRAME_ID

    resolved_source_id = source_id or os.getenv(
        "VISION_SOURCE_ID",
        f"rtsp:{os.getenv('SOURCE_RTSP_URL', 'rtsp://localhost:8554/video')}",
    )
    bridge = get_vision_bridge()
    response = bridge.process_live_frame(
        frame,
        source_id=resolved_source_id,
        frame_id=frame_id,
        captured_at=captured_at,
        allow_gui_if_needed=False,
    )
    image = response.get("image")
    status = response.get("status")

    if status == "ok":
        offside_count_raw = response.get("offside_attackers_count")
        if offside_count_raw is not None:
            try:
                _publish_offside_count(int(offside_count_raw))
            except (TypeError, ValueError):
                pass

    if isinstance(image, np.ndarray):
        _LAST_VALID_BIRDS_EYE = image
        processed_frame_id = response.get("processed_frame_id", frame_id)
        _LAST_VALID_PROCESSED_FRAME_ID = (
            int(processed_frame_id)
            if processed_frame_id is not None
            else frame_id
        )
        return {
            "image": image,
            "status": status,
            "processed_frame_id": _LAST_VALID_PROCESSED_FRAME_ID,
        }

    if _LAST_VALID_BIRDS_EYE is not None:
        return {
            "image": _LAST_VALID_BIRDS_EYE.copy(),
            "status": status,
            "processed_frame_id": _LAST_VALID_PROCESSED_FRAME_ID,
        }

    return {
        "image": _build_placeholder(frame, status=status),
        "status": status,
        "processed_frame_id": None,
    }


def process_frame(
    frame: np.ndarray,
    frame_id: int | None = None,
    captured_at: float | None = None,
    source_id: str | None = None,
) -> np.ndarray:
    """Return the latest bird's-eye minimap produced by the vision worker."""
    payload = process_frame_payload(
        frame,
        frame_id=frame_id,
        captured_at=captured_at,
        source_id=source_id,
    )
    image = payload.get("image")
    if not isinstance(image, np.ndarray):
        raise RuntimeError("The live processor did not return a valid minimap image.")
    return image


def _build_placeholder(frame: np.ndarray, *, status: str | None) -> np.ndarray:
    height = 360
    width = 540
    canvas = np.full((height, width, 3), (29, 54, 29), dtype=np.uint8)
    cv2.rectangle(canvas, (28, 28), (width - 28, height - 28), (220, 235, 220), 2)
    cv2.line(canvas, (width // 2, 28), (width // 2, height - 28), (220, 235, 220), 2)
    cv2.circle(canvas, (width // 2, height // 2), 56, (220, 235, 220), 2)

    title = "Calibracion pendiente"
    subtitle = "Esperando bootstrap de vision"
    if status == "bootstrap_in_progress":
        subtitle = "Bootstrap en progreso"
    elif status == "error":
        subtitle = "Vision no disponible"

    cv2.putText(
        canvas,
        title,
        (46, height // 2 - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        subtitle,
        (46, height // 2 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (218, 232, 218),
        2,
        cv2.LINE_AA,
    )

    if frame.ndim == 3 and frame.shape[0] > 0 and frame.shape[1] > 0:
        max_width = max(180, width - 92)
        preview_height = max(80, int((max_width / frame.shape[1]) * frame.shape[0]))
        preview_height = min(preview_height, 120)
        preview_width = max(1, int((preview_height / frame.shape[0]) * frame.shape[1]))
        preview = cv2.resize(frame, (preview_width, preview_height))
        x0 = (width - preview_width) // 2
        y0 = height - preview_height - 36
        canvas[y0 : y0 + preview_height, x0 : x0 + preview_width] = preview
        cv2.rectangle(
            canvas,
            (x0, y0),
            (x0 + preview_width, y0 + preview_height),
            (255, 255, 255),
            1,
        )

    return canvas
