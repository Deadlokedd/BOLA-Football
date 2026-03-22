# src/utils/team_classifier.py
"""GUI interactiva para clasificar jugadores por equipo clicando sobre ellos."""

import cv2
import numpy as np
from pathlib import Path


LABELS = ['team_a', 'team_b', 'referee', 'other']

LABEL_COLORS = {
    'team_a':   (0,   80,  220),   # azul
    'team_b':   (0,   200,  50),   # verde
    'referee':  (0,   200, 200),   # amarillo
    'other':    (160, 160, 160),   # gris
    None:       (255, 255, 255),   # sin clasificar — blanco
}

LABEL_KEYS = {
    ord('a'): 'team_a',
    ord('b'): 'team_b',
    ord('r'): 'referee',
    ord('o'): 'other',
}


def _bbox_center(bbox):
    """Devuelve (cx, cy) enteros del centro del bbox [x1,y1,x2,y2]."""
    return (
        int((bbox[0] + bbox[2]) / 2),
        int((bbox[1] + bbox[3]) / 2),
    )


def _draw_state(canvas, results, labels, selected_idx):
    """Dibuja círculos y etiquetas sobre el canvas."""
    for i, r in enumerate(results):
        cx, cy = _bbox_center(r['bbox'])
        label = labels[i]
        color = LABEL_COLORS[label]
        is_selected = (i == selected_idx)

        # Círculo exterior (seleccionado = más grueso)
        thickness = -1 if is_selected else 2
        radius = 18 if is_selected else 14
        cv2.circle(canvas, (cx, cy), radius, color, thickness)
        if is_selected:
            cv2.circle(canvas, (cx, cy), radius, (255, 255, 255), 2)

        # Número del jugador
        text = str(i)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        tw, th = cv2.getTextSize(text, font, scale, 2)[0]
        tx = cx - tw // 2
        ty = cy + th // 2
        cv2.putText(canvas, text, (tx, ty), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (tx, ty), font, scale, (255, 255, 255), 1, cv2.LINE_AA)

        # Etiqueta de equipo (si asignada)
        if label is not None:
            short = {'team_a': 'A', 'team_b': 'B', 'referee': 'REF', 'other': '?'}[label]
            cv2.putText(canvas, short, (cx + 16, cy - 10),
                        font, 0.45, color, 2, cv2.LINE_AA)

    return canvas


def _draw_legend(canvas):
    """Dibuja leyenda de teclas en la esquina superior izquierda."""
    lines = [
        "CLASIFICACION DE JUGADORES",
        "Clic → seleccionar jugador",
        "[A] = Team A  [B] = Team B",
        "[R] = Arbitro  [O] = Otro",
        "[Z] = deshacer  [ENTER] = confirmar",
    ]
    x, y0 = 10, 24
    cv2.rectangle(canvas, (5, 5), (350, 20 + len(lines) * 22), (0, 0, 0), -1)
    cv2.rectangle(canvas, (5, 5), (350, 20 + len(lines) * 22), (80, 80, 80), 1)
    for i, line in enumerate(lines):
        color = (200, 200, 200) if i > 0 else (255, 255, 100)
        cv2.putText(canvas, line, (x, y0 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def classify_players(frame: np.ndarray, results: list[dict]) -> list[str | None]:
    """Muestra GUI para clasificar jugadores por equipo.

    Controles:
        Clic izquierdo  → seleccionar jugador más cercano al clic
        A / B / R / O   → asignar etiqueta al jugador seleccionado
        Z               → deshacer última asignación
        Enter / Q       → confirmar y salir

    Args:
        frame:   Imagen BGR del frame objetivo.
        results: Lista de dicts con campo 'bbox' por persona.

    Returns:
        Lista de etiquetas (mismo orden que results).
        Valores posibles: 'team_a', 'team_b', 'referee', 'other', None.
    """
    n = len(results)
    labels = [None] * n
    selected_idx = 0
    history = []   # pila para deshacer: lista de (idx, label_anterior)

    win = "Clasificacion de jugadores"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(frame.shape[1], 1280), min(frame.shape[0], 720))

    # Estado del ratón
    mouse_pos = [0, 0]

    def on_mouse(event, x, y, flags, param):
        mouse_pos[0], mouse_pos[1] = x, y
        if event == cv2.EVENT_LBUTTONDOWN:
            # Seleccionar jugador más cercano al clic
            centers = [_bbox_center(r['bbox']) for r in results]
            dists = [np.hypot(x - cx, y - cy) for cx, cy in centers]
            param['selected'] = int(np.argmin(dists))

    state = {'selected': selected_idx}
    cv2.setMouseCallback(win, on_mouse, state)

    while True:
        canvas = frame.copy()
        selected_idx = state['selected']
        _draw_state(canvas, results, labels, selected_idx)
        _draw_legend(canvas)

        # Contador de progreso
        assigned = sum(1 for l in labels if l is not None)
        prog = f"Asignados: {assigned}/{n}"
        cv2.putText(canvas, prog, (frame.shape[1] - 200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key in LABEL_KEYS:
            # Asignar etiqueta al jugador seleccionado
            history.append((selected_idx, labels[selected_idx]))
            labels[selected_idx] = LABEL_KEYS[key]
            # Avanzar automáticamente al siguiente sin clasificar
            for j in range(1, n + 1):
                nxt = (selected_idx + j) % n
                if labels[nxt] is None:
                    state['selected'] = nxt
                    break

        elif key == ord('z') and history:
            # Deshacer
            idx, prev = history.pop()
            labels[idx] = prev
            state['selected'] = idx

        elif key in (13, ord('\r'), ord('q'), 27):  # Enter o Q o Esc
            break

    cv2.destroyWindow(win)
    return labels