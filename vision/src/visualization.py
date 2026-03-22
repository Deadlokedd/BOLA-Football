"""Phase 6: Visualization — annotated original image and bird's-eye pitch view."""

import cv2
import numpy as np

from . import config

# ---------------------------------------------------------------------------
# Player colour palette (BGR) — vista de pájaro base (sin clasificación)
# ---------------------------------------------------------------------------
_PLAYER_COLORS = [
    (0,   0,   255),
    (255,  0,   0),
    (0,   200,  0),
    (0,   165, 255),
    (255,  0,  255),
    (0,   255, 255),
    (128,  0,  128),
    (0,   128, 255),
    (203, 192, 255),
    (0,   255, 128),
]

# ---------------------------------------------------------------------------
# Colores offside (BGR)
# ---------------------------------------------------------------------------
_COLOR_ATTACKER = (220, 180,   0)   # cian
_COLOR_DEFENDER = (180,   0, 180)   # magenta
_COLOR_KEY_DEF  = (0,   215, 255)   # dorado
_COLOR_OFFSIDE  = (0,     0, 220)   # rojo
_COLOR_ONSIDE   = (80,  230,   0)   # verde lima


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _pitch_to_px(pitch_xy, scale, margin, canvas_h):
    col = int(round(pitch_xy[0] * scale + margin))
    row = int(round(canvas_h - margin - pitch_xy[1] * scale))
    return col, row


def _pitch_to_img(H_inv: np.ndarray, pitch_xy) -> tuple[int, int] | None:
    p = np.array([pitch_xy[0], pitch_xy[1], 1.0], dtype=np.float64)
    px = H_inv @ p
    if abs(px[2]) < 1e-9:
        return None
    px /= px[2]
    return int(px[0]), int(px[1])


def _in_pitch(pitch_xy) -> bool:
    x, y = pitch_xy[0], pitch_xy[1]
    return (0 <= x <= config.FIELD_LENGTH) and (0 <= y <= config.FIELD_WIDTH)


def _in_img(px: tuple[int, int], shape: tuple) -> bool:
    h, w = shape[:2]
    return (0 <= px[0] < w) and (0 <= px[1] < h)


def _max_x_kpt_name(result: dict) -> str:
    return max(result['projected_kpts'],
               key=lambda k: result['projected_kpts'][k][0])


def _player_pitch_center(result: dict) -> tuple[float, float]:
    xs = [xy[0] for xy in result['projected_kpts'].values()]
    ys = [xy[1] for xy in result['projected_kpts'].values()]
    return float(np.mean(xs)), float(np.mean(ys))


def _player_pitch_radius(
    result: dict,
    center: tuple[float, float],
    margin_m: float = 0.4,
) -> float:
    cx, cy = center
    dists = [
        np.hypot(xy[0] - cx, xy[1] - cy)
        for xy in result['projected_kpts'].values()
    ]
    return max(dists) + margin_m if dists else 0.5 + margin_m


def _project_circle_on_frame(
    H_inv: np.ndarray,
    center_pitch: tuple[float, float],
    radius_m: float,
    n_pts: int = 36,
) -> np.ndarray | None:
    cx, cy = center_pitch
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    pts_img = []
    for a in angles:
        px = _pitch_to_img(H_inv, (cx + radius_m * np.cos(a),
                                    cy + radius_m * np.sin(a)))
        if px is not None:
            pts_img.append(px)
    if len(pts_img) < 3:
        return None
    return np.array(pts_img, dtype=np.int32).reshape(-1, 1, 2)


def _draw_pitch_lines(canvas, scale, margin, canvas_h):
    L    = config.FIELD_LENGTH
    W    = config.FIELD_WIDTH
    PA_L = config.PENALTY_AREA_LENGTH
    PA_W = config.PENALTY_AREA_WIDTH
    GA_L = config.GOAL_AREA_LENGTH
    GA_W = config.GOAL_AREA_WIDTH
    CR   = config.CENTER_CIRCLE_RADIUS
    PS   = config.PENALTY_SPOT_DIST
    black = (0, 0, 0)
    lw = 2

    def m(x, y):
        return _pitch_to_px(np.array([x, y]), scale, margin, canvas_h)

    cv2.rectangle(canvas, m(0, 0), m(L, W), black, lw)
    cv2.line(canvas, m(L / 2, 0), m(L / 2, W), black, lw)
    cx, cy = m(L / 2, W / 2)
    cv2.circle(canvas, (cx, cy), int(round(CR * scale)), black, lw)
    cv2.circle(canvas, (cx, cy), 4, black, -1)
    for x0, x1 in [(0, PA_L), (L - PA_L, L)]:
        pa_y0 = (W - PA_W) / 2
        cv2.rectangle(canvas, m(x0, pa_y0), m(x1, pa_y0 + PA_W), black, lw)
    for x0, x1 in [(0, GA_L), (L - GA_L, L)]:
        ga_y0 = (W - GA_W) / 2
        cv2.rectangle(canvas, m(x0, ga_y0), m(x1, ga_y0 + GA_W), black, lw)
    left_spot  = m(PS, W / 2)
    right_spot = m(L - PS, W / 2)
    r_px = int(round(CR * scale))
    cv2.circle(canvas, left_spot,  4, black, -1)
    cv2.circle(canvas, right_spot, 4, black, -1)
    cv2.ellipse(canvas, left_spot,  (r_px, r_px), 0, -53,  53,  black, lw)
    cv2.ellipse(canvas, right_spot, (r_px, r_px), 0, 127, 233, black, lw)


def _player_color(
    i: int,
    label: str | None,
    is_key_def: bool,
    labels_active: bool,
) -> tuple[int, int, int]:
    """Color del jugador según si hay clasificación activa o no."""
    if not labels_active:
        return _PLAYER_COLORS[i % len(_PLAYER_COLORS)]
    if is_key_def:
        return _COLOR_KEY_DEF
    if label == 'team_a':
        return _COLOR_ATTACKER
    return _COLOR_DEFENDER


# ---------------------------------------------------------------------------
# Public API — dos funciones
# ---------------------------------------------------------------------------

def draw_frame(
    img: np.ndarray,
    results: list[dict],
    H: np.ndarray,
    labels: list[str] | None = None,
    offside_data: dict | None = None,
) -> np.ndarray:
    """Imagen real anotada: aros proyectados, punto más adelantado, offside.

    Args:
        img:          BGR image del frame objetivo.
        results:      Lista de dicts de resultado por persona.
        H:            Homografía pitch → imagen.
        labels:       Lista de etiquetas por jugador, o None (pinta todos).
        offside_data: Dict de compute_offside_line(), o None.

    Returns:
        Imagen anotada.
    """
    H_inv = np.linalg.inv(H)
    canvas = img.copy()

    labels_active = labels is not None and offside_data is not None
    last_def  = offside_data['last_defender']   if offside_data else -1
    atk_state = offside_data['attackers_state'] if offside_data else {}
    offside_x = offside_data['offside_x']       if offside_data else None

    # --- Línea de offside ---
    if offside_x is not None:
        y_samples = np.linspace(0, config.FIELD_WIDTH, 40)
        img_pts = [
            _pitch_to_img(H_inv, (offside_x, y))
            for y in y_samples
        ]
        img_pts = [p for p in img_pts if p is not None and _in_img(p, img.shape)]
        if len(img_pts) >= 2:
            pts = np.array(img_pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], False, _COLOR_OFFSIDE, 2, cv2.LINE_AA)

    # --- Jugadores ---
    for i, result in enumerate(results):
        label = labels[i] if labels is not None and i < len(labels) else None

        # Con clasificación activa: saltar árbitro, otros y no clasificados
        if labels_active and label not in ('team_a', 'team_b'):
            continue

        is_key_def = (i == last_def) and labels_active
        color = _player_color(i, label, is_key_def, labels_active)

        # Centro en pitch
        center_pitch = _player_pitch_center(result)
        if not _in_pitch(center_pitch):
            continue
        center_img_pt = _pitch_to_img(H_inv, center_pitch)
        if center_img_pt is None or not _in_img(center_img_pt, img.shape):
            continue

        radius_m = _player_pitch_radius(result, center_pitch, margin_m=0.4)

        # Aro principal
        thickness = 4 if is_key_def else 2
        ring_pts = _project_circle_on_frame(H_inv, center_pitch, radius_m)
        if ring_pts is not None:
            cv2.polylines(canvas, [ring_pts], True, color, thickness, cv2.LINE_AA)

        # Penúltimo defensor: doble aro dorado
        if is_key_def:
            ring_pts = _project_circle_on_frame(H_inv, center_pitch, radius_m)
            if ring_pts is not None:
                cv2.polylines(canvas, [ring_pts], True, _COLOR_KEY_DEF, thickness, cv2.LINE_AA)

        # Punto más adelantado
        max_xy = result['projected_kpts'][_max_x_kpt_name(result)]
        if not _in_pitch(max_xy):
            continue
        max_px = _pitch_to_img(H_inv, max_xy)
        if max_px is None or not _in_img(max_px, img.shape):
            continue

        cv2.circle(canvas, max_px, 5, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, max_px, 5, (0, 0, 0), 1, cv2.LINE_AA)

        # Etiqueta ON/OFF para atacantes
        if labels_active and label == 'team_a' and i in atk_state:
            tag = "OFF" if atk_state[i]['in_offside'] else "ON"
            bg  = (30, 30, 200) if atk_state[i]['in_offside'] else (20, 150, 20)
            (tw, th), _ = cv2.getTextSize(
                tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2
            )
            tx, ty = max_px[0] + 7, max_px[1] - 5
            cv2.rectangle(canvas,
                          (tx - 2,      ty - th - 4),
                          (tx + tw + 2, ty + 4),
                          bg, -1)
            cv2.putText(canvas, tag, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (255, 255, 255), 2, cv2.LINE_AA)

    return canvas


def draw_birds_eye(
    results: list[dict],
    labels: list[str] | None = None,
    offside_data: dict | None = None,
    pitch_length: float = config.FIELD_LENGTH,
    pitch_width: float = config.FIELD_WIDTH,
    px_per_metre: float = 10.0,
    margin: int = 40,
) -> np.ndarray:
    """Vista de pájaro: solo punto más adelantado por jugador + offside opcional.

    Args:
        results:      Lista de dicts de resultado por persona.
        labels:       Lista de etiquetas por jugador, o None (pinta todos).
        offside_data: Dict de compute_offside_line(), o None.
        pitch_length: Longitud del campo en metros.
        pitch_width:  Anchura del campo en metros.
        px_per_metre: Escala píxeles/metro.
        margin:       Margen en píxeles alrededor del campo.

    Returns:
        Imagen BGR de la vista de pájaro.
    """
    canvas_w = int(round(pitch_length * px_per_metre)) + 2 * margin
    canvas_h = int(round(pitch_width  * px_per_metre)) + 2 * margin

    canvas = np.full((canvas_h, canvas_w, 3), (255, 255, 255), dtype=np.uint8)
    _draw_pitch_lines(canvas, px_per_metre, margin, canvas_h)

    labels_active = labels is not None and offside_data is not None
    last_def  = offside_data['last_defender']   if offside_data else -1
    atk_state = offside_data['attackers_state'] if offside_data else {}
    offside_x = offside_data['offside_x']       if offside_data else None

    # --- Línea de offside ---
    if offside_x is not None:
        col_line, _ = _pitch_to_px(
            np.array([offside_x, 0]), px_per_metre, margin, canvas_h
        )
        cv2.line(canvas,
                 (col_line, margin),
                 (col_line, canvas_h - margin),
                 _COLOR_OFFSIDE, 2, cv2.LINE_AA)
        cv2.putText(canvas, "OFFSIDE",
                    (col_line + 4, margin + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, _COLOR_OFFSIDE, 1, cv2.LINE_AA)

    # --- Jugadores ---
    for i, result in enumerate(results):
        label = labels[i] if labels is not None and i < len(labels) else None

        # Con clasificación activa: saltar árbitro, otros y no clasificados
        if labels_active and label not in ('team_a', 'team_b'):
            continue

        is_key_def = (i == last_def) and labels_active
        color = _player_color(i, label, is_key_def, labels_active)

        max_name = _max_x_kpt_name(result)
        xy = result['projected_kpts'][max_name]
        if not _in_pitch(xy):
            continue

        col, row = _pitch_to_px(np.array(xy), px_per_metre, margin, canvas_h)
        radius = 7 if is_key_def else 5

        cv2.circle(canvas, (col, row), radius, color, -1)
        cv2.circle(canvas, (col, row), radius, (0, 0, 0), 1)

        # Doble aro para defensor clave
        if is_key_def:
            cv2.circle(canvas, (col, row), radius + 4, _COLOR_KEY_DEF, 1)

        # Etiqueta ON/OFF para atacantes
        if labels_active and label == 'team_a' and i in atk_state:
            tag = "OFF" if atk_state[i]['in_offside'] else "ON"
            tag_color = _COLOR_OFFSIDE if atk_state[i]['in_offside'] else _COLOR_ONSIDE
            cv2.putText(canvas, tag,
                        (col + 9, row - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, tag_color, 1, cv2.LINE_AA)

    return canvas