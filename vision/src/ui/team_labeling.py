"""Temporary manual helper to label detected players by team."""

from __future__ import annotations

import logging
from typing import Sequence

import cv2
import numpy as np

from ..domain import settings
from ..domain.models import PlayerProjection
from .style import (
    draw_controls_bar,
    draw_status_box,
)

log = logging.getLogger(__name__)

LABEL_COLORS = {
    settings.ATTACKING_TEAM_LABEL: (0, 0, 255),
    settings.DEFENDING_TEAM_LABEL: (255, 0, 0),
    settings.REFEREE_LABEL: (0, 200, 200),
    settings.OTHER_LABEL: (160, 160, 160),
    None: (255, 255, 255),
}

LABEL_KEYS = {
    ord("a"): settings.ATTACKING_TEAM_LABEL,
    ord("d"): settings.DEFENDING_TEAM_LABEL,
    ord("r"): settings.REFEREE_LABEL,
    ord("o"): settings.OTHER_LABEL,
}


def classify_players(
    frame: np.ndarray,
    players: Sequence[PlayerProjection],
) -> list[str | None] | None:
    """Launch the temporary helper UI for team labelling."""
    n_players = len(players)
    if n_players == 0:
        log.warning("No players were detected in the target frame. Skipping team labelling.")
        return []

    labels: list[str | None] = [None] * n_players
    selected_index = 0
    history: list[tuple[int, str | None]] = []

    window_name = "Clasificacion de jugadores"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(frame.shape[1], 1280), min(frame.shape[0], 720))

    def on_mouse(event: int, x_value: int, y_value: int, _flags: int, state: dict) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        centers = [_bbox_center(player.bbox) for player in players]
        distances = [np.hypot(x_value - cx, y_value - cy) for cx, cy in centers]
        state["selected"] = int(np.argmin(distances))

    state = {"selected": selected_index}
    cv2.setMouseCallback(window_name, on_mouse, state)

    while True:
        canvas = frame.copy()
        selected_index = state["selected"]
        _draw_state(canvas, players, labels, selected_index)
        _draw_overlay(canvas, players, labels)

        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key in LABEL_KEYS:
            history.append((selected_index, labels[selected_index]))
            labels[selected_index] = LABEL_KEYS[key]
            for offset in range(1, n_players + 1):
                next_index = (selected_index + offset) % n_players
                if labels[next_index] is None:
                    state["selected"] = next_index
                    break
            continue

        if key == ord("z") and history:
            index, previous_label = history.pop()
            labels[index] = previous_label
            state["selected"] = index
            continue

        if key == 27:
            log.warning("Team labelling aborted by the user.")
            cv2.destroyWindow(window_name)
            return None

        if key in (13, ord("\r")):
            break

    cv2.destroyWindow(window_name)
    assigned = sum(1 for label in labels if label is not None)
    log.info("Team labelling finished with %d/%d assigned labels.", assigned, n_players)
    return labels


def _bbox_center(bbox: np.ndarray) -> tuple[int, int]:
    return (
        int((float(bbox[0]) + float(bbox[2])) / 2),
        int((float(bbox[1]) + float(bbox[3])) / 2),
    )


def _draw_state(
    canvas: np.ndarray,
    players: Sequence[PlayerProjection],
    labels: Sequence[str | None],
    selected_index: int,
) -> None:
    for player in players:
        label = labels[player.index]
        is_selected = player.index == selected_index
        x0, y0, x1, y1 = _bbox_to_ints(player.bbox)
        if label is not None:
            color = LABEL_COLORS[label]
            thickness = 3 if is_selected else 2
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
            continue

        if is_selected:
            cv2.rectangle(canvas, (x0, y0), (x1, y1), LABEL_COLORS[None], 1, cv2.LINE_AA)
        else:
            _draw_dashed_rectangle(
                canvas,
                (x0, y0),
                (x1, y1),
                LABEL_COLORS[None],
                thickness=1,
            )


def _draw_overlay(
    canvas: np.ndarray,
    players: Sequence[PlayerProjection],
    labels: Sequence[str | None],
) -> None:
    assigned = sum(1 for label in labels if label is not None)
    status = f"{assigned}/{len(players)} assigned"
    draw_status_box(canvas, status, origin=(16, 16))
    draw_controls_bar(
        canvas,
        [
            ("A/D/R/O", "label"),
            ("ENTER", "confirm"),
            ("Z", "undo"),
            ("ESC", "cancel"),
        ],
    )


def _bbox_to_ints(bbox: np.ndarray) -> tuple[int, int, int, int]:
    return (
        int(round(float(bbox[0]))),
        int(round(float(bbox[1]))),
        int(round(float(bbox[2]))),
        int(round(float(bbox[3]))),
    )


def _draw_dashed_rectangle(
    canvas: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_length: int = 9,
    gap_length: int = 6,
) -> None:
    x0, y0 = top_left
    x1, y1 = bottom_right
    _draw_dashed_line(canvas, (x0, y0), (x1, y0), color, thickness, dash_length, gap_length)
    _draw_dashed_line(canvas, (x1, y0), (x1, y1), color, thickness, dash_length, gap_length)
    _draw_dashed_line(canvas, (x1, y1), (x0, y1), color, thickness, dash_length, gap_length)
    _draw_dashed_line(canvas, (x0, y1), (x0, y0), color, thickness, dash_length, gap_length)


def _draw_dashed_line(
    canvas: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash_length: int,
    gap_length: int,
) -> None:
    start_xy = np.array(start, dtype=np.float32)
    end_xy = np.array(end, dtype=np.float32)
    distance = float(np.linalg.norm(end_xy - start_xy))
    if distance < 1e-6:
        return

    direction = (end_xy - start_xy) / distance
    travelled = 0.0
    while travelled < distance:
        segment_start = start_xy + direction * travelled
        segment_end = start_xy + direction * min(travelled + dash_length, distance)
        cv2.line(
            canvas,
            (int(round(segment_start[0])), int(round(segment_start[1]))),
            (int(round(segment_end[0])), int(round(segment_end[1]))),
            color,
            thickness,
            cv2.LINE_AA,
        )
        travelled += dash_length + gap_length
