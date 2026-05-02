"""Standalone debug rendering for the uniform-colour clustering map."""

from __future__ import annotations

import cv2
import numpy as np

from ..domain import settings
from ..services.team_color_classifier import TeamClusterDebugPoint, TeamClusterDebugSnapshot
from ..ui.style import PALETTE, draw_panel, draw_raster_text, render_theme_for_canvas

_AXIS_MIN = 0.0
_AXIS_MAX = 255.0
_AXIS_TICKS = (0, 64, 128, 192, 255)
_PLOT_BG = PALETTE.white
_GRID_COLOR = PALETTE.surface_alt
_AXIS_COLOR = PALETTE.border
_TEXT_COLOR = PALETTE.text
_TEXT_MUTED = PALETTE.text_muted
_ATTACK_COLOR = PALETTE.accent_red
_DEFEND_COLOR = PALETTE.accent_blue
_OTHER_COLOR = PALETTE.accent_yellow
_CENTER_RING_COLOR = PALETTE.text
_POINT_RADIUS = 7


def draw_team_cluster_debug_map(snapshot: TeamClusterDebugSnapshot) -> np.ndarray:
    """Render the clustering state over the Lab a*b* plane."""
    canvas = np.full((900, 1160, 3), PALETTE.background, dtype=np.uint8)
    theme = render_theme_for_canvas(canvas)

    outer_margin = theme.px(28)
    top_margin = theme.px(34)
    gap = theme.px(22)
    plot_side = theme.px(720)
    legend_width = canvas.shape[1] - (outer_margin * 2 + plot_side + gap)

    title_bounds = draw_raster_text(
        canvas,
        "Mapa de clustering de equipos",
        (outer_margin, top_margin),
        font_px=theme.font_px(24),
        weight="bold",
        color=_TEXT_COLOR,
    )
    draw_raster_text(
        canvas,
        "Espacio Lab a*b* con centros, radios y asignación final por jugador.",
        (outer_margin, title_bounds[1] + title_bounds[3] + theme.px(8)),
        font_px=theme.font_px(14),
        color=_TEXT_MUTED,
    )

    panels_top = top_margin + theme.px(64)
    plot_top_left = (outer_margin, panels_top)
    legend_top_left = (outer_margin + plot_side + gap, panels_top)
    panel_size = (plot_side, plot_side)
    draw_panel(canvas, plot_top_left, panel_size, fill_color=_PLOT_BG, alpha=0.96)
    draw_panel(
        canvas,
        legend_top_left,
        (legend_width, plot_side),
        fill_color=PALETTE.surface,
        alpha=0.96,
    )

    plot_padding = theme.px(54)
    inner_left = plot_top_left[0] + plot_padding
    inner_top = plot_top_left[1] + plot_padding
    inner_right = plot_top_left[0] + plot_side - plot_padding
    inner_bottom = plot_top_left[1] + plot_side - plot_padding
    inner_size = inner_right - inner_left

    _draw_plot_grid(
        canvas,
        inner_left=inner_left,
        inner_top=inner_top,
        inner_right=inner_right,
        inner_bottom=inner_bottom,
        theme=theme,
    )
    _draw_profile_radius(
        canvas,
        center_ab=snapshot.team_a_center,
        radius=snapshot.team_a_radius,
        color=_ATTACK_COLOR,
        inner_left=inner_left,
        inner_bottom=inner_bottom,
        inner_size=inner_size,
        theme=theme,
    )
    _draw_profile_radius(
        canvas,
        center_ab=snapshot.team_b_center,
        radius=snapshot.team_b_radius,
        color=_DEFEND_COLOR,
        inner_left=inner_left,
        inner_bottom=inner_bottom,
        inner_size=inner_size,
        theme=theme,
    )

    for point in snapshot.points:
        _draw_debug_point(
            canvas,
            point,
            inner_left=inner_left,
            inner_bottom=inner_bottom,
            inner_size=inner_size,
            theme=theme,
        )

    _draw_center_marker(
        canvas,
        center_ab=snapshot.team_a_center,
        label="Team A",
        color=_ATTACK_COLOR,
        inner_left=inner_left,
        inner_bottom=inner_bottom,
        inner_size=inner_size,
        theme=theme,
    )
    _draw_center_marker(
        canvas,
        center_ab=snapshot.team_b_center,
        label="Team B",
        color=_DEFEND_COLOR,
        inner_left=inner_left,
        inner_bottom=inner_bottom,
        inner_size=inner_size,
        theme=theme,
    )
    _draw_legend(
        canvas,
        snapshot,
        top_left=legend_top_left,
        size=(legend_width, plot_side),
        theme=theme,
    )

    return canvas


def _draw_plot_grid(
    canvas: np.ndarray,
    *,
    inner_left: int,
    inner_top: int,
    inner_right: int,
    inner_bottom: int,
    theme,
) -> None:
    inner_size = inner_right - inner_left
    neutral_px = _ab_to_canvas(
        np.array([128.0, 128.0], dtype=np.float32),
        inner_left=inner_left,
        inner_bottom=inner_bottom,
        inner_size=inner_size,
    )
    for tick in _AXIS_TICKS:
        x_tick, y_tick = _ab_to_canvas(
            np.array([float(tick), float(tick)], dtype=np.float32),
            inner_left=inner_left,
            inner_bottom=inner_bottom,
            inner_size=inner_size,
        )
        cv2.line(
            canvas,
            (x_tick, inner_top),
            (x_tick, inner_bottom),
            _GRID_COLOR,
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (inner_left, y_tick),
            (inner_right, y_tick),
            _GRID_COLOR,
            1,
            cv2.LINE_AA,
        )
        draw_raster_text(
            canvas,
            str(tick),
            (x_tick - theme.px(10), inner_bottom + theme.px(12)),
            font_px=theme.font_px(11),
            color=_TEXT_MUTED,
        )
        draw_raster_text(
            canvas,
            str(tick),
            (inner_left - theme.px(36), y_tick - theme.px(8)),
            font_px=theme.font_px(11),
            color=_TEXT_MUTED,
        )

    cv2.rectangle(
        canvas,
        (inner_left, inner_top),
        (inner_right, inner_bottom),
        _AXIS_COLOR,
        2,
        cv2.LINE_AA,
    )
    cv2.line(
        canvas,
        (neutral_px[0], inner_top),
        (neutral_px[0], inner_bottom),
        PALETTE.shadow,
        1,
        cv2.LINE_AA,
    )
    cv2.line(
        canvas,
        (inner_left, neutral_px[1]),
        (inner_right, neutral_px[1]),
        PALETTE.shadow,
        1,
        cv2.LINE_AA,
    )
    draw_raster_text(
        canvas,
        "a*",
        (inner_right + theme.px(12), inner_bottom - theme.px(16)),
        font_px=theme.font_px(14),
        weight="bold",
        color=_TEXT_COLOR,
    )
    draw_raster_text(
        canvas,
        "b*",
        (inner_left - theme.px(22), inner_top - theme.px(28)),
        font_px=theme.font_px(14),
        weight="bold",
        color=_TEXT_COLOR,
    )


def _draw_profile_radius(
    canvas: np.ndarray,
    *,
    center_ab: np.ndarray | None,
    radius: float | None,
    color: tuple[int, int, int],
    inner_left: int,
    inner_bottom: int,
    inner_size: int,
    theme,
) -> None:
    if center_ab is None or radius is None or radius <= 0:
        return
    center_px = _ab_to_canvas(
        center_ab,
        inner_left=inner_left,
        inner_bottom=inner_bottom,
        inner_size=inner_size,
    )
    radius_px = max(1, int(round((float(radius) / (_AXIS_MAX - _AXIS_MIN)) * inner_size)))
    overlay = canvas.copy()
    cv2.circle(overlay, center_px, radius_px, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.08, canvas, 0.92, 0.0, dst=canvas)
    cv2.circle(canvas, center_px, radius_px, color, 2, cv2.LINE_AA)
    draw_raster_text(
        canvas,
        f"r={float(radius):.1f}",
        (center_px[0] + theme.px(10), center_px[1] - radius_px - theme.px(20)),
        font_px=theme.font_px(12),
        color=color,
        weight="bold",
    )


def _draw_center_marker(
    canvas: np.ndarray,
    *,
    center_ab: np.ndarray | None,
    label: str,
    color: tuple[int, int, int],
    inner_left: int,
    inner_bottom: int,
    inner_size: int,
    theme,
) -> None:
    if center_ab is None:
        return
    center_px = _ab_to_canvas(
        center_ab,
        inner_left=inner_left,
        inner_bottom=inner_bottom,
        inner_size=inner_size,
    )
    cv2.circle(canvas, center_px, theme.px(11), _CENTER_RING_COLOR, -1, cv2.LINE_AA)
    cv2.circle(canvas, center_px, theme.px(8), color, -1, cv2.LINE_AA)
    cv2.line(
        canvas,
        (center_px[0] - theme.px(16), center_px[1]),
        (center_px[0] + theme.px(16), center_px[1]),
        _CENTER_RING_COLOR,
        2,
        cv2.LINE_AA,
    )
    cv2.line(
        canvas,
        (center_px[0], center_px[1] - theme.px(16)),
        (center_px[0], center_px[1] + theme.px(16)),
        _CENTER_RING_COLOR,
        2,
        cv2.LINE_AA,
    )
    draw_raster_text(
        canvas,
        f"{label} ({center_ab[0]:.1f}, {center_ab[1]:.1f})",
        (center_px[0] + theme.px(18), center_px[1] + theme.px(10)),
        font_px=theme.font_px(12),
        weight="bold",
        color=color,
    )


def _draw_debug_point(
    canvas: np.ndarray,
    point: TeamClusterDebugPoint,
    *,
    inner_left: int,
    inner_bottom: int,
    inner_size: int,
    theme,
) -> None:
    point_px = _ab_to_canvas(
        point.color_ab,
        inner_left=inner_left,
        inner_bottom=inner_bottom,
        inner_size=inner_size,
    )
    color = _point_color(point)
    cv2.circle(canvas, point_px, theme.px(_POINT_RADIUS), PALETTE.white, -1, cv2.LINE_AA)
    cv2.circle(canvas, point_px, theme.px(_POINT_RADIUS - 1), color, -1, cv2.LINE_AA)
    cv2.circle(canvas, point_px, theme.px(_POINT_RADIUS), _CENTER_RING_COLOR, 1, cv2.LINE_AA)
    draw_raster_text(
        canvas,
        f"J{point.player_index}",
        (point_px[0] + theme.px(9), point_px[1] - theme.px(16)),
        font_px=theme.font_px(12),
        weight="bold",
        color=_TEXT_COLOR,
    )


def _draw_legend(
    canvas: np.ndarray,
    snapshot: TeamClusterDebugSnapshot,
    *,
    top_left: tuple[int, int],
    size: tuple[int, int],
    theme,
) -> None:
    x0, y0 = top_left
    width, _height = size
    left = x0 + theme.px(22)
    top = y0 + theme.px(22)

    draw_raster_text(
        canvas,
        "Resumen",
        (left, top),
        font_px=theme.font_px(18),
        weight="bold",
        color=_TEXT_COLOR,
    )
    valid_count = len(snapshot.points)
    invalid_count = len(snapshot.invalid_player_indices)
    excluded_count = len(snapshot.excluded_player_indices)
    team_a_count = sum(
        point.label == settings.ATTACKING_TEAM_LABEL
        for point in snapshot.points
    )
    team_b_count = sum(
        point.label == settings.DEFENDING_TEAM_LABEL
        for point in snapshot.points
    )

    line_y = top + theme.px(42)
    for line in (
        f"Muestras válidas: {valid_count}",
        f"Inválidas: {invalid_count}",
        f"Excluidas: {excluded_count}",
        f"Team A: {team_a_count}",
        f"Team B: {team_b_count}",
    ):
        draw_raster_text(
            canvas,
            line,
            (left, line_y),
            font_px=theme.font_px(13),
            color=_TEXT_COLOR,
        )
        line_y += theme.px(24)

    line_y += theme.px(10)
    for label, color in (
        ("Team A / ataque", _ATTACK_COLOR),
        ("Team B / defensa", _DEFEND_COLOR),
        ("Otro / especial", _OTHER_COLOR),
    ):
        cv2.circle(canvas, (left + theme.px(8), line_y + theme.px(8)), theme.px(7), color, -1)
        draw_raster_text(
            canvas,
            label,
            (left + theme.px(22), line_y - theme.px(3)),
            font_px=theme.font_px(13),
            color=_TEXT_COLOR,
        )
        line_y += theme.px(26)

    line_y += theme.px(10)
    if snapshot.invalid_player_indices:
        draw_raster_text(
            canvas,
            "Jugadores inválidos:",
            (left, line_y),
            font_px=theme.font_px(13),
            weight="bold",
            color=_TEXT_COLOR,
        )
        line_y += theme.px(22)
        draw_raster_text(
            canvas,
            _join_player_ids(snapshot.invalid_player_indices, width=width - theme.px(48)),
            (left, line_y),
            font_px=theme.font_px(12),
            color=_TEXT_MUTED,
        )
        line_y += theme.px(34)

    if snapshot.excluded_player_indices:
        draw_raster_text(
            canvas,
            "Jugadores excluidos:",
            (left, line_y),
            font_px=theme.font_px(13),
            weight="bold",
            color=_TEXT_COLOR,
        )
        line_y += theme.px(22)
        draw_raster_text(
            canvas,
            _join_player_ids(snapshot.excluded_player_indices, width=width - theme.px(48)),
            (left, line_y),
            font_px=theme.font_px(12),
            color=_TEXT_MUTED,
        )


def _join_player_ids(player_indices: list[int], *, width: int) -> str:
    del width
    return ", ".join(f"J{int(index)}" for index in player_indices)


def _point_color(point: TeamClusterDebugPoint) -> tuple[int, int, int]:
    if point.label == settings.ATTACKING_TEAM_LABEL:
        return _ATTACK_COLOR
    if point.label == settings.DEFENDING_TEAM_LABEL:
        return _DEFEND_COLOR
    return _OTHER_COLOR


def _ab_to_canvas(
    color_ab: np.ndarray,
    *,
    inner_left: int,
    inner_bottom: int,
    inner_size: int,
) -> tuple[int, int]:
    a_value = float(np.clip(color_ab[0], _AXIS_MIN, _AXIS_MAX))
    b_value = float(np.clip(color_ab[1], _AXIS_MIN, _AXIS_MAX))
    x = inner_left + int(round(((a_value - _AXIS_MIN) / (_AXIS_MAX - _AXIS_MIN)) * inner_size))
    y = inner_bottom - int(round(((b_value - _AXIS_MIN) / (_AXIS_MAX - _AXIS_MIN)) * inner_size))
    return x, y
