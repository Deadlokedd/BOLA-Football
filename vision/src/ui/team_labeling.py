"""Guided automatic team labelling by uniform color."""

from __future__ import annotations

import logging
from typing import Sequence

import cv2
import numpy as np

from ..domain import settings
from ..domain.models import PlayerProjection
from ..services.team_color_classifier import (
    UniformClusterResult,
    build_labels_from_clusters,
    classify_uniform_clusters,
)
from .player_geometry import bbox_to_ints, find_player_at_point
from .style import (
    draw_controls_bar,
    draw_status_box,
)

log = logging.getLogger(__name__)

_ROLE_ORDER = ("goalkeeper", "referee")
_ROLE_LABELS = {
    "goalkeeper": "portero",
    "referee": "arbitro",
}
_ROLE_SHORT = {
    "goalkeeper": "P",
    "referee": "R",
}
_ATTACKING_TEAM_COLOR = (0, 0, 255)
_DEFENDING_TEAM_COLOR = (255, 0, 0)
_ROLE_COLORS = {
    "goalkeeper": (40, 210, 70),
    "referee": (0, 220, 255),
}
_OTHER_COLOR = (160, 160, 160)
_UNSELECTED_COLOR = (235, 235, 235)


def classify_players(
    frame: np.ndarray,
    players: Sequence[PlayerProjection],
) -> list[str | None] | None:
    """Label players with automatic color clustering and minimal UI input."""
    if not players:
        log.warning("No players were detected in the target frame. Skipping team labelling.")
        return []

    special_roles = _select_special_roles(frame, players)
    if special_roles is None:
        log.warning("Team labelling aborted by the user.")
        return None

    excluded = {
        player_index
        for player_index in special_roles.values()
        if player_index is not None
    }
    cluster_result = classify_uniform_clusters(
        frame,
        players,
        excluded_player_indices=excluded,
    )
    attacking_cluster_id = _select_attacking_cluster(frame, players, cluster_result, special_roles)
    if attacking_cluster_id is None:
        log.warning("Team labelling aborted by the user.")
        return None

    labels = build_labels_from_clusters(
        players,
        cluster_result.cluster_by_player,
        attacking_cluster_id,
        goalkeeper_index=special_roles["goalkeeper"],
        referee_index=special_roles["referee"],
        invalid_player_indices=cluster_result.invalid_player_indices,
    )
    assigned = sum(1 for label in labels if label is not None)
    log.info(
        "Automatic team labelling finished with %d/%d assigned labels.",
        assigned,
        len(players),
    )
    return labels


def _select_special_roles(
    frame: np.ndarray,
    players: Sequence[PlayerProjection],
) -> dict[str, int | None] | None:
    """Ask the user for optional goalkeeper and referee selections."""
    selections: dict[str, int | None] = {"goalkeeper": None, "referee": None}
    resolved: set[str] = set()
    current_role_index = {"value": 0}
    window_name = "Seleccion de roles especiales"

    def current_role() -> str:
        return _ROLE_ORDER[min(current_role_index["value"], len(_ROLE_ORDER) - 1)]

    def advance() -> None:
        for role_index, role in enumerate(_ROLE_ORDER):
            if role not in resolved:
                current_role_index["value"] = role_index
                return
        current_role_index["value"] = len(_ROLE_ORDER)

    def resolve_current(player_index: int | None) -> None:
        if len(resolved) >= len(_ROLE_ORDER):
            return
        role = current_role()
        if player_index is not None:
            for other_role, selected_index in selections.items():
                if other_role != role and selected_index == player_index:
                    return
        selections[role] = player_index
        resolved.add(role)
        advance()

    def undo_last() -> None:
        for role in reversed(_ROLE_ORDER):
            if role in resolved:
                resolved.remove(role)
                selections[role] = None
                current_role_index["value"] = _ROLE_ORDER.index(role)
                return

    def on_mouse(event: int, x_value: int, y_value: int, _flags: int, _state) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        player_index = find_player_at_point(players, x_value, y_value)
        if player_index is not None:
            resolve_current(player_index)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(frame.shape[1], 1280), min(frame.shape[0], 720))
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        active_role = current_role() if len(resolved) < len(_ROLE_ORDER) else None
        canvas = _render_role_selection(frame, players, selections, resolved, active_role)
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key == 255:
            continue
        if key in (ord("s"), ord("S")):
            resolve_current(None)
            continue
        if key in (8, 127, ord("z"), ord("Z")):
            undo_last()
            continue
        if key in (13, 10, 32):
            if len(resolved) == len(_ROLE_ORDER):
                break
            continue
        if key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(window_name)
            return None

    cv2.destroyWindow(window_name)
    return selections


def _select_attacking_cluster(
    frame: np.ndarray,
    players: Sequence[PlayerProjection],
    cluster_result: UniformClusterResult,
    special_roles: dict[str, int | None],
) -> int | None:
    """Ask which color cluster is the attacking team."""
    selected_cluster = {"value": 0}
    window_name = "Seleccion de equipo atacante"

    def on_mouse(event: int, x_value: int, y_value: int, _flags: int, _state) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        player_index = find_player_at_point(players, x_value, y_value)
        if player_index is None:
            return
        cluster_id = cluster_result.cluster_by_player.get(player_index)
        if cluster_id is not None:
            selected_cluster["value"] = cluster_id

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(frame.shape[1], 1280), min(frame.shape[0], 720))
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        canvas = _render_cluster_selection(
            frame,
            players,
            cluster_result,
            special_roles,
            selected_cluster["value"],
        )
        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key == 255:
            continue
        if key == ord("1"):
            selected_cluster["value"] = 0
            continue
        if key == ord("2"):
            selected_cluster["value"] = 1
            continue
        if key in (13, 10, 32):
            break
        if key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(window_name)
            return None

    cv2.destroyWindow(window_name)
    return int(selected_cluster["value"])


def _render_role_selection(
    frame: np.ndarray,
    players: Sequence[PlayerProjection],
    selections: dict[str, int | None],
    resolved: set[str],
    active_role: str | None,
) -> np.ndarray:
    canvas = frame.copy()
    selected_by_player = {
        player_index: role
        for role, player_index in selections.items()
        if player_index is not None
    }

    for player in players:
        role = selected_by_player.get(player.index)
        if role is None:
            _draw_player_box(canvas, player, _UNSELECTED_COLOR, f"J{player.index}", 1)
            continue
        _draw_player_box(
            canvas,
            player,
            _ROLE_COLORS[role],
            f"{_ROLE_SHORT[role]}{player.index}",
            3,
        )

    if active_role is None:
        status = "Roles listos"
    else:
        status = f"Selecciona {_ROLE_LABELS[active_role]} o pulsa S para omitir"
    draw_status_box(canvas, status, origin=(16, 16))
    _draw_role_chips(canvas, selections, resolved, active_role)
    draw_controls_bar(
        canvas,
        [
            ("Click", "seleccionar"),
            ("S", "omitir"),
            ("Z/Bksp", "atras"),
            ("ENTER", "confirmar"),
            ("ESC", "cancelar"),
        ],
    )
    return canvas


def _render_cluster_selection(
    frame: np.ndarray,
    players: Sequence[PlayerProjection],
    cluster_result: UniformClusterResult,
    special_roles: dict[str, int | None],
    attacking_cluster_id: int,
) -> np.ndarray:
    canvas = frame.copy()
    special_by_player = {
        player_index: role
        for role, player_index in special_roles.items()
        if player_index is not None
    }
    invalid_players = set(cluster_result.invalid_player_indices)

    for player in players:
        special_role = special_by_player.get(player.index)
        if special_role is not None:
            _draw_player_box(
                canvas,
                player,
                _ROLE_COLORS[special_role],
                _ROLE_SHORT[special_role],
                3,
            )
            continue

        cluster_id = cluster_result.cluster_by_player.get(player.index)
        if cluster_id is None or player.index in invalid_players:
            _draw_player_box(canvas, player, _OTHER_COLOR, f"J{player.index}", 1)
            continue

        color = _cluster_color(cluster_id, attacking_cluster_id)
        label = f"E{cluster_id + 1}"
        thickness = 4 if cluster_id == attacking_cluster_id else 2
        _draw_player_box(canvas, player, color, label, thickness, fill_alpha=0.20)
        if cluster_id == attacking_cluster_id:
            x0, y0, _x1, _y1 = bbox_to_ints(player.bbox)
            cv2.putText(
                canvas,
                "ATQ",
                (x0 + 5, y0 + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                _ATTACKING_TEAM_COLOR,
                2,
                cv2.LINE_AA,
            )

    draw_status_box(
        canvas,
        f"Equipo atacante: E{attacking_cluster_id + 1}",
        origin=(16, 16),
    )
    _draw_cluster_legend(canvas, cluster_result, attacking_cluster_id)
    draw_controls_bar(
        canvas,
        [
            ("1/2", "elegir atacante"),
            ("Click", "elegir cluster"),
            ("ENTER", "confirmar"),
            ("ESC", "cancelar"),
        ],
    )
    return canvas


def _draw_role_chips(
    canvas: np.ndarray,
    selections: dict[str, int | None],
    resolved: set[str],
    active_role: str | None,
) -> None:
    x0, y0 = 16, 58
    chip_w, chip_h, gap = 148, 34, 8
    for offset, role in enumerate(_ROLE_ORDER):
        left = x0 + offset * (chip_w + gap)
        is_active = role == active_role
        selected = selections[role] is not None
        skipped = role in resolved and selections[role] is None
        border = _ROLE_COLORS[role] if is_active or selected else (95, 100, 108)
        cv2.rectangle(canvas, (left, y0), (left + chip_w, y0 + chip_h), (20, 24, 30), -1)
        cv2.rectangle(canvas, (left, y0), (left + chip_w, y0 + chip_h), border, 2)
        status = (
            f"J{selections[role]}"
            if selected
            else "omitido"
            if skipped
            else "pendiente"
        )
        cv2.putText(
            canvas,
            f"{_ROLE_LABELS[role]}: {status}",
            (left + 9, y0 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )


def _draw_cluster_legend(
    canvas: np.ndarray,
    cluster_result: UniformClusterResult,
    attacking_cluster_id: int,
) -> None:
    counts = {
        0: sum(1 for cluster_id in cluster_result.cluster_by_player.values() if cluster_id == 0),
        1: sum(1 for cluster_id in cluster_result.cluster_by_player.values() if cluster_id == 1),
    }
    x0, y0 = 16, 58
    chip_w, chip_h, gap = 132, 34, 8
    for cluster_id in (0, 1):
        left = x0 + cluster_id * (chip_w + gap)
        color = _cluster_color(cluster_id, attacking_cluster_id)
        label = f"E{cluster_id + 1}"
        suffix = " ATQ" if cluster_id == attacking_cluster_id else ""
        cv2.rectangle(canvas, (left, y0), (left + chip_w, y0 + chip_h), (20, 24, 30), -1)
        cv2.rectangle(canvas, (left, y0), (left + chip_w, y0 + chip_h), color, 2)
        cv2.putText(
            canvas,
            f"{label}: {counts[cluster_id]}{suffix}",
            (left + 9, y0 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )


def _cluster_color(
    cluster_id: int,
    attacking_cluster_id: int,
) -> tuple[int, int, int]:
    """Return the final team color shown in teams_cluster.jpg."""
    if cluster_id == attacking_cluster_id:
        return _ATTACKING_TEAM_COLOR
    return _DEFENDING_TEAM_COLOR


def _draw_player_box(
    canvas: np.ndarray,
    player: PlayerProjection,
    color: tuple[int, int, int],
    text: str,
    thickness: int,
    *,
    fill_alpha: float = 0.0,
) -> None:
    x0, y0, x1, y1 = bbox_to_ints(player.bbox)
    if fill_alpha > 0.0:
        image_h, image_w = canvas.shape[:2]
        sx0 = max(0, min(x0, image_w - 1))
        sy0 = max(0, min(y0, image_h - 1))
        sx1 = max(sx0 + 1, min(x1, image_w))
        sy1 = max(sy0 + 1, min(y1, image_h))
        region = canvas[sy0:sy1, sx0:sx1]
        if region.size > 0:
            tint = np.full_like(region, color)
            canvas[sy0:sy1, sx0:sx1] = cv2.addWeighted(
                region,
                1.0 - fill_alpha,
                tint,
                fill_alpha,
                0.0,
            )

    cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness, cv2.LINE_AA)
    cv2.putText(
        canvas,
        text,
        (x0 + 4, max(18, y0 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        2,
        cv2.LINE_AA,
    )
