from __future__ import annotations

from web.contracts import CalibrationStatusResponse, RelayStatusResponse


def pretty_label(label: str) -> str:
    mapping = {
        "team_a": "Atacante",
        "team_b": "Defensor",
        "referee": "Árbitro",
        "other": "Otro",
        "": "--",
    }
    return mapping.get(label, label)


def pretty_decision(value: str) -> str:
    mapping = {
        "offside": "Fuera de juego",
        "onside": "Posición legal",
        "uncalibrated": "Sin calibrar",
        "unknown": "Indeterminado",
    }
    return mapping.get(value, value or "--")


def pretty_calibration_status(value: str) -> str:
    mapping = {
        "calibrated": "Calibrada",
        "calibrating": "Calibrando",
        "waiting_for_frames": "Esperando frames",
        "uncalibrated": "Sin calibrar",
        "error": "Error",
    }
    return mapping.get(value, value or "--")


def pretty_attack_direction(value: object) -> str:
    if value is None:
        return "--"
    return "Izquierda -> derecha" if int(value) >= 0 else "Derecha -> izquierda"


def format_float(value: object) -> str:
    if value is None:
        return "--"
    return f"{float(value):.2f}"


def format_pitch_point(value: object) -> str:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return "--"
    return f"({float(value[0]):.2f}, {float(value[1]):.2f})"


def format_bbox(value: object) -> str:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return "--"
    return (
        f"[{int(round(float(value[0])))}," 
        f" {int(round(float(value[1])))}," 
        f" {int(round(float(value[2])))}," 
        f" {int(round(float(value[3])))}]"
    )


def resolve_live_preview_urls(
    relay_status: RelayStatusResponse | None,
    *,
    default_webrtc_url: str,
    default_mjpeg_url: str,
) -> tuple[str, str]:
    if relay_status is None:
        return default_webrtc_url, default_mjpeg_url

    webrtc_url = relay_status.preview_webrtc_url or ""
    mjpeg_url = relay_status.preview_mjpeg_url or relay_status.preview_url or default_mjpeg_url
    return webrtc_url, mjpeg_url


def resolve_calibration_preview(
    relay_status: RelayStatusResponse | None,
    calibration_status: CalibrationStatusResponse,
    *,
    default_webrtc_url: str,
    default_mjpeg_url: str,
) -> tuple[str, str]:
    webrtc_url, mjpeg_url = resolve_live_preview_urls(
        relay_status,
        default_webrtc_url=default_webrtc_url,
        default_mjpeg_url=default_mjpeg_url,
    )
    if webrtc_url:
        return "webrtc", webrtc_url
    if mjpeg_url:
        return "mjpeg", mjpeg_url
    if calibration_status.frozen_preview_url:
        return "image", calibration_status.frozen_preview_url
    return "none", ""
