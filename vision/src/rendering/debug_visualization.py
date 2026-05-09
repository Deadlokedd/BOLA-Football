"""Debug rendering helpers for inspecting pose and ground projection quality."""

from __future__ import annotations

from math import ceil
from typing import Sequence

import cv2
import numpy as np

from ..domain import settings
from ..domain.models import (
    OffsideDecision,
    PitchPair,
    PlayerProjection,
)
from ..ui.style import (
    PALETTE,
    draw_panel,
    draw_raster_text,
    render_theme_for_canvas,
)
from .visualization import (
    _apply_line_overlay,
    _build_player_occlusion_mask,
    _draw_pitch_lines,
    _in_pitch,
    _label_for_player,
    _pitch_to_canvas,
    _pitch_to_image,
)

_COCO_BODY17_EDGES = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (0, 5),
    (0, 6),
)
_COLOR_SKIPPED = (140, 140, 140)
_COLOR_ESTIMATED = (0, 128, 255)
_COLOR_PROJECTED = (255, 255, 0)
_COLOR_FOCUS = (0, 235, 255)
_COLOR_DASH = (165, 165, 165)
_COLOR_SKELETON = (224, 170, 255)
_COLOR_ANCHOR = (255, 255, 255)
_COLOR_HOMOGRAPHY_FIELD = (0, 255, 255)
_COLOR_HOMOGRAPHY_ERROR = (150, 150, 150)
_COLOR_OK_TEXT = (100, 100, 100)
_COLOR_SKIP_TEXT = (0, 0, 200)
_COLOR_TEXT = (18, 18, 18)
_COLOR_ATTACKER_DEBUG = (0, 0, 255)
_COLOR_DEFENDER_DEBUG = (255, 0, 0)
_COLOR_REFEREE_DEBUG = (255, 255, 255)
_COLOR_OTHER_DEBUG = (0, 255, 255)
_COLOR_BADGE_BG = PALETTE.surface
_COLOR_BADGE_ICON = PALETTE.text
_ROLE_BADGE_SIZE = 18
_ROLE_BADGE_GAP = 4
_CARD_SIZE = (420, 1100)
_CROP_PANEL_WIDTH = 520
_CORNER_ARC_RADIUS_M = 1.0


def render_projection_debug_artifacts(
    image: np.ndarray,
    players: Sequence[PlayerProjection],
    homography: np.ndarray,
    labels: Sequence[str | None] | None = None,
    offside_decision: OffsideDecision | None = None,
    attack_direction: int = 1,
    pitch_pairs: Sequence[PitchPair] | None = None,
) -> dict[str, np.ndarray]:
    """Render a full set of debug images for pose and projection inspection."""
    effective_attack_direction = (
        offside_decision.attack_direction if offside_decision is not None else attack_direction
    )
    ordered_players = _sort_players_for_debug(players, labels)
    homography_plane = draw_homography_plane_debug(
        image,
        homography,
        players=players,
        pitch_pairs=pitch_pairs,
    )
    artifacts: dict[str, np.ndarray] = {
        "teams_cluster.png": draw_projection_debug_frame(
            image,
            ordered_players,
            labels=labels,
        ),
        "homography_plane.png": homography_plane,
        "projection_pitch.png": draw_projection_debug_pitch(
            ordered_players,
            labels=labels,
        ),
    }

    cards: list[np.ndarray] = []
    for player in ordered_players:
        label = _label_for_player(labels, player.index)
        card = draw_player_projection_debug_card(
            image,
            player,
            homography,
            label=label,
            attack_direction=effective_attack_direction,
        )
        cards.append(card)
        artifacts[f"players/player_{player.index:02d}_projection.png"] = card

    if cards:
        artifacts["projection_players.png"] = _make_card_sheet(
            cards,
            columns=min(len(cards), 4),
        )

    return artifacts


def draw_projection_debug_frame(
    image: np.ndarray,
    players: Sequence[PlayerProjection],
    labels: Sequence[str | None] | None = None,
) -> np.ndarray:
    """Draw detector bboxes and role badges on top of the raw frame."""
    canvas = image.copy()

    for player in players:
        label = _label_for_player(labels, player.index)
        color = _debug_player_color(player.index, label)
        _draw_player_bbox(
            canvas,
            player,
            color,
            label,
        )

    return canvas


def draw_projection_debug_pitch(
    players: Sequence[PlayerProjection],
    labels: Sequence[str | None] | None = None,
    pitch_length: float = settings.FIELD_LENGTH,
    pitch_width: float = settings.FIELD_WIDTH,
    pixels_per_metre: float = 10.0,
    margin: int = 40,
) -> np.ndarray:
    """Draw debug information directly on the pitch plane."""
    canvas_width = int(round(pitch_length * pixels_per_metre)) + 2 * margin
    canvas_height = int(round(pitch_width * pixels_per_metre)) + 2 * margin
    canvas = np.full((canvas_height, canvas_width, 3), 255, dtype=np.uint8)
    _draw_pitch_lines(canvas, pixels_per_metre, margin, canvas_height)

    camera_center_drawn = False
    for player in players:
        if player.projection_debug is None:
            continue

        label = _label_for_player(labels, player.index)
        color = _debug_player_color(player.index, label)

        if not camera_center_drawn and _in_pitch(player.projection_debug.camera_center):
            _draw_camera_center(
                canvas,
                player.projection_debug.camera_center,
                scale=pixels_per_metre,
                margin=margin,
                canvas_height=canvas_height,
            )
            camera_center_drawn = True

        anchor = player.projection_debug.anchor_pitch_xy
        if _in_pitch(anchor):
            anchor_col, anchor_row = _pitch_to_canvas(
                anchor,
                pixels_per_metre,
                margin,
                canvas_height,
            )
            cv2.circle(canvas, (anchor_col, anchor_row), 5, color, 2, cv2.LINE_AA)
            cv2.circle(canvas, (anchor_col, anchor_row), 2, _COLOR_ANCHOR, -1, cv2.LINE_AA)

        for keypoint in player.projection_debug.keypoints.values():
            if _in_pitch(keypoint.apparent_pitch_xy):
                apparent_col, apparent_row = _pitch_to_canvas(
                    keypoint.apparent_pitch_xy,
                    pixels_per_metre,
                    margin,
                    canvas_height,
                )
                cv2.circle(
                    canvas,
                    (apparent_col, apparent_row),
                    2,
                    _COLOR_ESTIMATED,
                    -1,
                    cv2.LINE_AA,
                )

            if not keypoint.used or keypoint.projected_pitch_xy is None:
                continue
            if not _in_pitch(keypoint.projected_pitch_xy):
                continue

            projected_col, projected_row = _pitch_to_canvas(
                keypoint.projected_pitch_xy,
                pixels_per_metre,
                margin,
                canvas_height,
            )
            if _in_pitch(keypoint.apparent_pitch_xy):
                _draw_dashed_line(
                    canvas,
                    (apparent_col, apparent_row),
                    (projected_col, projected_row),
                    _COLOR_DASH,
                    thickness=1,
                )
            if _in_pitch(anchor):
                cv2.line(
                    canvas,
                    (anchor_col, anchor_row),
                    (projected_col, projected_row),
                    color,
                    1,
                    cv2.LINE_AA,
                )
            cv2.circle(
                canvas,
                (projected_col, projected_row),
                2,
                _COLOR_PROJECTED,
                -1,
                cv2.LINE_AA,
            )

    return canvas


def draw_homography_plane_debug(
    image: np.ndarray,
    homography: np.ndarray,
    players: Sequence[PlayerProjection] | None = None,
    pitch_pairs: Sequence[PitchPair] | None = None,
) -> np.ndarray:
    """Visualize official pitch markings plus reprojection guidance."""
    inverse_homography = np.linalg.inv(homography)
    canvas = image.copy()
    field_overlay = np.zeros_like(canvas)
    pair_overlay = np.zeros_like(canvas)
    occlusion_mask = _build_player_occlusion_mask(
        image.shape[:2],
        players or (),
    )

    _draw_official_pitch_lines_on_image(field_overlay, inverse_homography)
    reprojection_errors = _draw_pitch_pair_reprojections(
        pair_overlay,
        inverse_homography,
        pitch_pairs,
    )
    _apply_line_overlay(canvas, field_overlay, occlusion_mask=occlusion_mask)
    _apply_line_overlay(canvas, pair_overlay)
    return canvas


def draw_player_projection_debug_card(
    image: np.ndarray,
    player: PlayerProjection,
    homography: np.ndarray,
    label: str | None = None,
    attack_direction: int = 1,
) -> np.ndarray:
    """Render a per-player debug card with crop, pose, projection and metrics."""
    inverse_homography = np.linalg.inv(homography)
    color = _debug_player_color(player.index, label)
    crop, crop_origin = _extract_debug_crop(
        image,
        player,
        inverse_homography,
        attack_direction=attack_direction,
    )
    crop_canvas, (scale_x, scale_y), crop_canvas_origin = _fit_crop_to_canvas(
        crop,
        target_width=_CROP_PANEL_WIDTH,
        target_height=_CARD_SIZE[0],
    )

    _draw_bbox_on_crop(crop_canvas, player, crop_origin, scale_x, scale_y, crop_canvas_origin)

    _draw_pose_skeleton_on_crop(
        crop_canvas,
        player.keypoints_body17,
        player.keypoint_scores_body17,
        crop_origin,
        scale_x,
        scale_y,
        crop_canvas_origin,
    )
    _draw_projection_traces_on_crop(
        crop_canvas,
        player,
        inverse_homography,
        crop_origin,
        scale_x,
        scale_y,
        crop_canvas_origin,
        color,
        attack_direction,
    )
    _draw_crop_header(crop_canvas, player)

    side_panel = _draw_player_metrics_panel(
        player,
        color,
        attack_direction=attack_direction,
    )

    return np.hstack([crop_canvas, side_panel])


def _draw_player_bbox(
    canvas: np.ndarray,
    player: PlayerProjection,
    color: tuple[int, int, int],
    label: str | None,
) -> None:
    x0, y0, x1, y1 = _bbox_to_ints(player.bbox)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    _draw_role_badge(
        canvas,
        (x0, y0, x1, y1),
        _role_icon_for_label(label),
        color,
    )


def _role_icon_for_label(label: str | None) -> str | None:
    if label == settings.ATTACKING_TEAM_LABEL:
        return "attacker"
    if label == settings.DEFENDING_TEAM_LABEL:
        return "defender"
    return None


def _draw_role_badge(
    canvas: np.ndarray,
    box: tuple[int, int, int, int],
    role: str | None,
    accent_color: tuple[int, int, int],
) -> None:
    if role is None:
        return

    x0, y0, x1, y1 = box
    image_h, image_w = canvas.shape[:2]
    badge_size = _ROLE_BADGE_SIZE
    candidates = (
        (x1 - badge_size, y1 + _ROLE_BADGE_GAP),
        (x0, y1 + _ROLE_BADGE_GAP),
    )
    left = x1 - badge_size
    top = min(y1 + _ROLE_BADGE_GAP, max(0, image_h - badge_size - 1))
    for candidate_left, candidate_top in candidates:
        if (
            0 <= candidate_left
            and candidate_left + badge_size <= image_w
            and 0 <= candidate_top
            and candidate_top + badge_size <= image_h
        ):
            left, top = candidate_left, candidate_top
            break
    cv2.rectangle(
        canvas,
        (left, top),
        (left + badge_size, top + badge_size),
        _COLOR_BADGE_BG,
        -1,
    )
    cv2.rectangle(
        canvas,
        (left, top),
        (left + badge_size, top + badge_size),
        accent_color,
        1,
    )
    _draw_role_icon(
        canvas,
        role,
        (left + badge_size // 2, top + badge_size // 2),
        size=10,
        color=_COLOR_BADGE_ICON,
        outline=accent_color,
    )


def _draw_role_icon(
    canvas: np.ndarray,
    role: str,
    center: tuple[int, int],
    *,
    size: int,
    color: tuple[int, int, int],
    outline: tuple[int, int, int],
) -> None:
    if role == "attacker":
        _draw_sword_icon(canvas, center, size=size, color=color, outline=outline)
        return
    if role == "defender":
        _draw_shield_icon(canvas, center, size=size, color=color, outline=outline)


def _draw_sword_icon(
    canvas: np.ndarray,
    center: tuple[int, int],
    *,
    size: int,
    color: tuple[int, int, int],
    outline: tuple[int, int, int],
) -> None:
    cx, cy = center
    half = max(3, size // 2)
    tip = (cx, cy - half)
    blade_bottom = (cx, cy + max(1, half // 3))
    guard_y = cy + max(0, half // 8)
    handle_bottom = (cx, cy + half)

    for stroke_color, thickness in ((outline, 3), (color, 1)):
        cv2.line(canvas, blade_bottom, tip, stroke_color, thickness, cv2.LINE_AA)
        cv2.line(
            canvas,
            (cx - max(2, half // 2), guard_y),
            (cx + max(2, half // 2), guard_y),
            stroke_color,
            thickness,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (cx, guard_y),
            handle_bottom,
            stroke_color,
            thickness,
            cv2.LINE_AA,
        )
        cv2.circle(canvas, handle_bottom, 1, stroke_color, -1, cv2.LINE_AA)


def _draw_shield_icon(
    canvas: np.ndarray,
    center: tuple[int, int],
    *,
    size: int,
    color: tuple[int, int, int],
    outline: tuple[int, int, int],
) -> None:
    cx, cy = center
    half = max(3, size // 2)
    points = np.array(
        [
            (cx, cy - half),
            (cx + half, cy - max(1, half // 2)),
            (cx + max(2, half // 2), cy + max(1, half // 3)),
            (cx, cy + half),
            (cx - max(2, half // 2), cy + max(1, half // 3)),
            (cx - half, cy - max(1, half // 2)),
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(canvas, points, color, cv2.LINE_AA)
    cv2.polylines(canvas, [points], True, outline, 1, cv2.LINE_AA)
    cv2.line(
        canvas,
        (cx, cy - max(1, half // 2)),
        (cx, cy + max(1, half // 2)),
        outline,
        1,
        cv2.LINE_AA,
    )
    cv2.line(
        canvas,
        (cx - max(1, half // 3), cy),
        (cx + max(1, half // 3), cy),
        outline,
        1,
        cv2.LINE_AA,
    )


def _draw_pose_skeleton_on_crop(
    canvas: np.ndarray,
    keypoints_body17: np.ndarray,
    scores_body17: np.ndarray | None,
    crop_origin: tuple[int, int],
    scale_x: float,
    scale_y: float,
    crop_canvas_origin: tuple[int, int],
) -> None:
    ox, oy = crop_origin
    cx, cy = crop_canvas_origin
    for start_idx, end_idx in _COCO_BODY17_EDGES:
        if not _body17_edge_is_visible(scores_body17, start_idx, end_idx):
            continue
        start = _crop_point(keypoints_body17[start_idx], ox, oy, scale_x, scale_y, cx, cy)
        end = _crop_point(keypoints_body17[end_idx], ox, oy, scale_x, scale_y, cx, cy)
        cv2.line(canvas, start, end, _COLOR_SKELETON, 2, cv2.LINE_AA)

    for index, point in enumerate(keypoints_body17):
        if scores_body17 is not None and float(scores_body17[index]) < settings.KEYPOINT_SCORE_THRESHOLD:
            continue
        center = _crop_point(point, ox, oy, scale_x, scale_y, cx, cy)
        cv2.circle(canvas, center, 4, _COLOR_SKELETON, -1, cv2.LINE_AA)


def _draw_projection_traces_on_crop(
    canvas: np.ndarray,
    player: PlayerProjection,
    inverse_homography: np.ndarray,
    crop_origin: tuple[int, int],
    scale_x: float,
    scale_y: float,
    crop_canvas_origin: tuple[int, int],
    color: tuple[int, int, int],
    attack_direction: int,
) -> None:
    projection_debug = player.projection_debug
    if projection_debug is None:
        return

    ox, oy = crop_origin
    cx, cy = crop_canvas_origin
    furthest_name = player.leading_projected_keypoint_name(attack_direction)
    furthest_pitch_xy = player.projected_keypoints[furthest_name]

    for keypoint in projection_debug.keypoints.values():
        start = _crop_point(keypoint.image_point_xy, ox, oy, scale_x, scale_y, cx, cy)
        point_color = _COLOR_ESTIMATED if keypoint.used else _COLOR_SKIPPED
        cv2.circle(canvas, start, 4, point_color, -1, cv2.LINE_AA)
        if not keypoint.used or keypoint.projected_pitch_xy is None:
            continue

        end_abs = _pitch_to_image(inverse_homography, keypoint.projected_pitch_xy)
        if end_abs is None:
            continue
        end = _crop_point(
            np.array(end_abs, dtype=np.float32),
            ox,
            oy,
            scale_x,
            scale_y,
            cx,
            cy,
        )
        if not _point_inside_canvas(end, canvas):
            continue

        _draw_dashed_line(canvas, start, end, _COLOR_DASH, thickness=1)
        cv2.circle(canvas, end, 5, _COLOR_PROJECTED, -1, cv2.LINE_AA)

    anchor = _crop_point(projection_debug.anchor_pixel_xy, ox, oy, scale_x, scale_y, cx, cy)
    cv2.circle(canvas, anchor, 8, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(canvas, anchor, 7, _COLOR_ANCHOR, -1, cv2.LINE_AA)
    cv2.circle(canvas, anchor, 7, color, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "A",
        (anchor[0] + 8, anchor[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
        cv2.LINE_AA,
    )

    furthest_abs = _pitch_to_image(inverse_homography, furthest_pitch_xy)
    if furthest_abs is not None:
        furthest = _crop_point(
            np.array(furthest_abs, dtype=np.float32),
            ox,
            oy,
            scale_x,
            scale_y,
            cx,
            cy,
        )
        if _point_inside_canvas(furthest, canvas):
            cv2.circle(canvas, furthest, 8, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, furthest, 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, furthest, 7, _COLOR_FOCUS, 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                "F",
                (furthest[0] + 8, furthest[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                _COLOR_FOCUS,
                2,
                cv2.LINE_AA,
            )


def _draw_crop_header(
    crop_canvas: np.ndarray,
    player: PlayerProjection,
) -> None:
    draw_panel(
        crop_canvas,
        (0, 0),
        (crop_canvas.shape[1], 48),
        fill_color=PALETTE.surface,
        alpha=0.96,
        border_color=PALETTE.border,
    )
    title = f"P{player.index:02d} | bbox {player.bbox_score:.2f}"
    draw_raster_text(
        crop_canvas,
        title,
        (16, 12),
        font_px=render_theme_for_canvas(crop_canvas).font_px(18),
        color=PALETTE.text,
        weight="bold",
    )


def _draw_player_metrics_panel(
    player: PlayerProjection,
    color: tuple[int, int, int],
    attack_direction: int,
) -> np.ndarray:
    panel = np.full((_CARD_SIZE[0], _CARD_SIZE[1] - _CROP_PANEL_WIDTH, 3), 255, dtype=np.uint8)
    projection_debug = player.projection_debug

    cv2.putText(
        panel,
        f"Projection debug | P{player.index:02d}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        _COLOR_TEXT,
        2,
        cv2.LINE_AA,
    )

    pitch_panel = panel[50:238, 20:-20]
    _draw_player_pitch_panel(
        pitch_panel,
        player,
        color,
        attack_direction=attack_direction,
    )

    if projection_debug is None:
        cv2.putText(
            panel,
            "No projection debug data available",
            (20, 286),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            _COLOR_TEXT,
            1,
            cv2.LINE_AA,
        )
        return panel

    best_keypoint = player.leading_projected_keypoint_name(attack_direction)
    cv2.putText(
        panel,
        f"A: {projection_debug.anchor_name} | s: {projection_debug.anchor_score:.2f}",
        (20, 252),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        _COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"F: {best_keypoint} | x={player.leading_projected_x(attack_direction):.2f} m",
        (20, 274),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        _COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )

    rows = []
    for keypoint_name, keypoint_debug in player.projection_debug.keypoints.items():
        rows.append(
            (
                (
                    f"{_short_keypoint_name(keypoint_name):<4}"
                    f" s={keypoint_debug.score_2d:.2f}"
                    f" d={keypoint_debug.planar_distance_m:4.2f}m"
                ),
                keypoint_debug.used,
            )
        )

    rows_per_column = 6
    column_width = 182
    table_y0 = 302
    for index, (text, used) in enumerate(rows):
        column = index // rows_per_column
        row = index % rows_per_column
        base_x = 20 + column * column_width
        y = table_y0 + row * 18
        tokens = text.split()
        name = tokens[0] if len(tokens) > 0 else ""
        score = tokens[1] if len(tokens) > 1 else ""
        dist = tokens[2] if len(tokens) > 2 else ""
        row_color = _COLOR_OK_TEXT if used else _COLOR_SKIP_TEXT
        cv2.putText(
            panel,
            name,
            (base_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            row_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            score,
            (base_x + 48, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            row_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            dist,
            (base_x + 102, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            row_color,
            1,
            cv2.LINE_AA,
        )

    return panel


def _draw_player_pitch_panel(
    canvas: np.ndarray,
    player: PlayerProjection,
    color: tuple[int, int, int],
    attack_direction: int,
) -> None:
    canvas[:] = 255
    projection_debug = player.projection_debug
    if projection_debug is None:
        return

    points = [projection_debug.anchor_pitch_xy]
    points.extend(
        keypoint.projected_pitch_xy
        for keypoint in projection_debug.keypoints.values()
        if keypoint.projected_pitch_xy is not None
    )
    points_array = np.array(points, dtype=np.float32)
    min_x = float(np.min(points_array[:, 0]))
    max_x = float(np.max(points_array[:, 0]))
    min_y = float(np.min(points_array[:, 1]))
    max_y = float(np.max(points_array[:, 1]))

    span_x = max(max_x - min_x, 1.8)
    span_y = max(max_y - min_y, 1.8)
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    margin_x = max(0.35, span_x * 0.12)
    margin_y = max(0.35, span_y * 0.12)
    view_x0 = center_x - span_x / 2.0 - margin_x
    view_x1 = center_x + span_x / 2.0 + margin_x
    view_y0 = center_y - span_y / 2.0 - margin_y
    view_y1 = center_y + span_y / 2.0 + margin_y

    plot_x0, plot_y0 = 16, 18
    plot_w = canvas.shape[1] - 32
    plot_h = canvas.shape[0] - 42
    cv2.rectangle(
        canvas,
        (plot_x0, plot_y0),
        (plot_x0 + plot_w, plot_y0 + plot_h),
        (0, 0, 0),
        1,
    )
    _draw_local_grid(canvas, plot_x0, plot_y0, plot_w, plot_h, view_x0, view_x1, view_y0, view_y1)

    def to_canvas(point_xy: np.ndarray) -> tuple[int, int]:
        x_norm = (float(point_xy[0]) - view_x0) / max(view_x1 - view_x0, 1e-6)
        y_norm = (float(point_xy[1]) - view_y0) / max(view_y1 - view_y0, 1e-6)
        col = int(round(plot_x0 + x_norm * plot_w))
        row = int(round(plot_y0 + plot_h - y_norm * plot_h))
        return col, row

    anchor_col, anchor_row = to_canvas(projection_debug.anchor_pitch_xy)
    cv2.circle(canvas, (anchor_col, anchor_row), 5, color, 2, cv2.LINE_AA)
    cv2.circle(canvas, (anchor_col, anchor_row), 2, _COLOR_ANCHOR, -1, cv2.LINE_AA)

    if _local_point_visible(projection_debug.camera_center, view_x0, view_x1, view_y0, view_y1):
        camera_col, camera_row = to_canvas(projection_debug.camera_center)
        cv2.line(
            canvas,
            (camera_col - 5, camera_row - 5),
            (camera_col + 5, camera_row + 5),
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.line(
            canvas,
            (camera_col - 5, camera_row + 5),
            (camera_col + 5, camera_row - 5),
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    for keypoint in projection_debug.keypoints.values():
        if not keypoint.used or keypoint.projected_pitch_xy is None:
            continue

        projected_col, projected_row = to_canvas(keypoint.projected_pitch_xy)
        cv2.line(
            canvas,
            (anchor_col, anchor_row),
            (projected_col, projected_row),
            _COLOR_DASH,
            1,
            cv2.LINE_AA,
        )
        cv2.circle(canvas, (projected_col, projected_row), 4, _COLOR_PROJECTED, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            _short_keypoint_name(keypoint.name),
            (projected_col + 4, projected_row - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            _COLOR_PROJECTED,
            1,
            cv2.LINE_AA,
        )

    best_name = player.leading_projected_keypoint_name(attack_direction)
    best_col, best_row = to_canvas(player.projected_keypoints[best_name])
    cv2.circle(canvas, (best_col, best_row), 7, _COLOR_FOCUS, -1, cv2.LINE_AA)
    cv2.circle(canvas, (best_col, best_row), 9, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_camera_center(
    canvas: np.ndarray,
    camera_center: np.ndarray,
    scale: float,
    margin: int,
    canvas_height: int,
) -> None:
    col, row = _pitch_to_canvas(camera_center, scale, margin, canvas_height)
    cv2.line(canvas, (col - 5, row - 5), (col + 5, row + 5), (0, 0, 0), 2, cv2.LINE_AA)
    cv2.line(canvas, (col - 5, row + 5), (col + 5, row - 5), (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "cam",
        (col + 8, row - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def _draw_official_pitch_lines_on_image(
    canvas: np.ndarray,
    inverse_homography: np.ndarray,
) -> None:
    for start, end in _official_pitch_line_segments():
        _draw_projected_pitch_polyline(
            canvas,
            inverse_homography,
            _sample_pitch_segment(start, end),
            _COLOR_HOMOGRAPHY_FIELD,
            thickness=2,
        )

    center = (settings.field_center_x(), settings.field_center_y())
    _draw_projected_pitch_polyline(
        canvas,
        inverse_homography,
        _sample_pitch_arc(center, settings.CENTER_CIRCLE_RADIUS, 0.0, 2.0 * np.pi),
        _COLOR_HOMOGRAPHY_FIELD,
        thickness=2,
    )

    center_y = settings.field_center_y()
    arc_angle = np.deg2rad(settings.penalty_arc_half_angle_deg())
    for spot, start_angle, end_angle in (
        (
            (settings.PENALTY_SPOT_DISTANCE, center_y),
            -arc_angle,
            arc_angle,
        ),
        (
            (settings.FIELD_LENGTH - settings.PENALTY_SPOT_DISTANCE, center_y),
            np.pi - arc_angle,
            np.pi + arc_angle,
        ),
    ):
        _draw_projected_pitch_polyline(
            canvas,
            inverse_homography,
            _sample_pitch_arc(
                spot,
                settings.CENTER_CIRCLE_RADIUS,
                start_angle,
                end_angle,
                samples=48,
            ),
            _COLOR_HOMOGRAPHY_FIELD,
            thickness=2,
        )
        _draw_projected_pitch_marker(canvas, inverse_homography, spot)

    _draw_projected_pitch_marker(canvas, inverse_homography, center)

    for center, start_angle, end_angle in _corner_arc_specs():
        _draw_projected_pitch_polyline(
            canvas,
            inverse_homography,
            _sample_pitch_arc(
                center,
                _CORNER_ARC_RADIUS_M,
                start_angle,
                end_angle,
                samples=16,
            ),
            _COLOR_HOMOGRAPHY_FIELD,
            thickness=1,
        )


def _official_pitch_line_segments(
) -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
    penalty_y = settings.penalty_area_y0()
    goal_y = settings.goal_area_y0()
    center_x = settings.field_center_x()
    length = settings.FIELD_LENGTH
    width = settings.FIELD_WIDTH

    left_penalty_x = settings.PENALTY_AREA_LENGTH
    right_penalty_x = length - settings.PENALTY_AREA_LENGTH
    left_goal_x = settings.GOAL_AREA_LENGTH
    right_goal_x = length - settings.GOAL_AREA_LENGTH

    return (
        ((0.0, 0.0), (length, 0.0)),
        ((length, 0.0), (length, width)),
        ((length, width), (0.0, width)),
        ((0.0, width), (0.0, 0.0)),
        ((center_x, 0.0), (center_x, width)),
        ((0.0, penalty_y), (left_penalty_x, penalty_y)),
        (
            (left_penalty_x, penalty_y),
            (left_penalty_x, penalty_y + settings.PENALTY_AREA_WIDTH),
        ),
        (
            (left_penalty_x, penalty_y + settings.PENALTY_AREA_WIDTH),
            (0.0, penalty_y + settings.PENALTY_AREA_WIDTH),
        ),
        ((0.0, goal_y), (left_goal_x, goal_y)),
        (
            (left_goal_x, goal_y),
            (left_goal_x, goal_y + settings.GOAL_AREA_WIDTH),
        ),
        (
            (left_goal_x, goal_y + settings.GOAL_AREA_WIDTH),
            (0.0, goal_y + settings.GOAL_AREA_WIDTH),
        ),
        ((length, penalty_y), (right_penalty_x, penalty_y)),
        (
            (right_penalty_x, penalty_y),
            (right_penalty_x, penalty_y + settings.PENALTY_AREA_WIDTH),
        ),
        (
            (right_penalty_x, penalty_y + settings.PENALTY_AREA_WIDTH),
            (length, penalty_y + settings.PENALTY_AREA_WIDTH),
        ),
        ((length, goal_y), (right_goal_x, goal_y)),
        (
            (right_goal_x, goal_y),
            (right_goal_x, goal_y + settings.GOAL_AREA_WIDTH),
        ),
        (
            (right_goal_x, goal_y + settings.GOAL_AREA_WIDTH),
            (length, goal_y + settings.GOAL_AREA_WIDTH),
        ),
    )


def _corner_arc_specs() -> tuple[tuple[tuple[float, float], float, float], ...]:
    return (
        ((0.0, 0.0), 0.0, np.pi / 2.0),
        ((0.0, settings.FIELD_WIDTH), -np.pi / 2.0, 0.0),
        ((settings.FIELD_LENGTH, 0.0), np.pi / 2.0, np.pi),
        ((settings.FIELD_LENGTH, settings.FIELD_WIDTH), np.pi, 3.0 * np.pi / 2.0),
    )


def _sample_pitch_segment(
    start: tuple[float, float],
    end: tuple[float, float],
    samples: int = 80,
) -> list[tuple[float, float]]:
    xs = np.linspace(start[0], end[0], samples)
    ys = np.linspace(start[1], end[1], samples)
    return [(float(x), float(y)) for x, y in zip(xs, ys, strict=False)]


def _sample_pitch_arc(
    center: tuple[float, float],
    radius: float,
    start_angle: float,
    end_angle: float,
    samples: int = 96,
) -> list[tuple[float, float]]:
    angles = np.linspace(start_angle, end_angle, samples)
    center_x, center_y = center
    return [
        (
            float(center_x + radius * np.cos(angle)),
            float(center_y + radius * np.sin(angle)),
        )
        for angle in angles
    ]


def _draw_projected_pitch_polyline(
    canvas: np.ndarray,
    inverse_homography: np.ndarray,
    pitch_points: Sequence[tuple[float, float]],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    run: list[tuple[int, int]] = []
    previous_projected: np.ndarray | None = None
    previous_depth: float | None = None
    for pitch_point in pitch_points:
        projected, depth = _project_pitch_point_to_image_with_depth(
            inverse_homography,
            pitch_point,
        )
        if projected is None or depth is None:
            _draw_projected_point_run(canvas, run, color, thickness)
            run = []
            previous_projected = None
            previous_depth = None
            continue

        current_projected = np.array(projected, dtype=np.float64)
        if (
            previous_projected is not None
            and previous_depth is not None
            and not _projected_points_are_continuous(
                previous_projected,
                previous_depth,
                current_projected,
                depth,
                canvas.shape[:2],
            )
        ):
            _draw_projected_point_run(canvas, run, color, thickness)
            run = []

        run.append(
            (
                int(round(projected[0])),
                int(round(projected[1])),
            )
        )
        previous_projected = current_projected
        previous_depth = float(depth)
    _draw_projected_point_run(canvas, run, color, thickness)


def _draw_projected_point_run(
    canvas: np.ndarray,
    points: Sequence[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    if len(points) < 2:
        return
    for clipped_run in _clip_projected_run_to_viewport(points, canvas.shape[:2]):
        polyline = np.array(clipped_run, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [polyline], False, color, thickness, cv2.LINE_8)


def _draw_projected_pitch_marker(
    canvas: np.ndarray,
    inverse_homography: np.ndarray,
    pitch_point: tuple[float, float],
) -> None:
    projected = _project_pitch_point_to_image(inverse_homography, pitch_point)
    if projected is None:
        return
    image_h, image_w = canvas.shape[:2]
    center = (int(round(projected[0])), int(round(projected[1])))
    if not (0 <= center[0] < image_w and 0 <= center[1] < image_h):
        return
    cv2.circle(canvas, center, 3, _COLOR_HOMOGRAPHY_FIELD, -1, cv2.LINE_AA)


def _project_pitch_point_to_image(
    inverse_homography: np.ndarray,
    pitch_point: tuple[float, float],
) -> tuple[float, float] | None:
    projected, _depth = _project_pitch_point_to_image_with_depth(
        inverse_homography,
        pitch_point,
    )
    return projected


def _project_pitch_point_to_image_with_depth(
    inverse_homography: np.ndarray,
    pitch_point: tuple[float, float],
) -> tuple[tuple[float, float] | None, float | None]:
    point = np.array([pitch_point[0], pitch_point[1], 1.0], dtype=np.float64)
    pixel = inverse_homography @ point
    depth = float(pixel[2])
    if abs(depth) < 1e-9:
        return None, None

    pixel = pixel[:2] / pixel[2]
    if not np.all(np.isfinite(pixel)):
        return None, None
    if float(np.max(np.abs(pixel))) > 1_000_000.0:
        return None, None
    return (float(pixel[0]), float(pixel[1])), depth


def _projected_points_are_continuous(
    previous_projected: np.ndarray,
    previous_depth: float,
    current_projected: np.ndarray,
    current_depth: float,
    image_shape: tuple[int, int],
) -> bool:
    del previous_projected, current_projected, image_shape
    if abs(float(previous_depth)) < 1e-9 or abs(float(current_depth)) < 1e-9:
        return False
    if float(previous_depth) * float(current_depth) < 0.0:
        return False
    return True


def _clip_projected_run_to_viewport(
    points: Sequence[tuple[int, int]],
    image_shape: tuple[int, int],
) -> list[list[tuple[int, int]]]:
    image_h, image_w = image_shape
    clip_rect = (0, 0, image_w, image_h)
    clipped_runs: list[list[tuple[int, int]]] = []
    current_run: list[tuple[int, int]] = []

    for start, end in zip(points, points[1:], strict=False):
        visible, clipped_start, clipped_end = cv2.clipLine(clip_rect, start, end)
        if not visible:
            if len(current_run) >= 2:
                clipped_runs.append(current_run)
            current_run = []
            continue

        if not current_run:
            current_run = [clipped_start, clipped_end]
            continue

        if _projected_run_points_touch(current_run[-1], clipped_start):
            current_run.append(clipped_end)
            continue

        if len(current_run) >= 2:
            clipped_runs.append(current_run)
        current_run = [clipped_start, clipped_end]

    if len(current_run) >= 2:
        clipped_runs.append(current_run)
    return clipped_runs


def _projected_run_points_touch(
    first: tuple[int, int],
    second: tuple[int, int],
    tolerance_px: float = 1.5,
) -> bool:
    return float(np.hypot(first[0] - second[0], first[1] - second[1])) <= tolerance_px


def _draw_pitch_pair_reprojections(
    canvas: np.ndarray,
    inverse_homography: np.ndarray,
    pitch_pairs: Sequence[PitchPair] | None,
) -> list[float]:
    errors: list[float] = []
    for pair in pitch_pairs or ():
        clicked = (
            int(round(float(pair.image_point[0]))),
            int(round(float(pair.image_point[1]))),
        )
        reprojected = _pitch_to_image(
            inverse_homography,
            np.array(pair.pitch_point, dtype=np.float32),
        )
        if reprojected is None:
            continue

        error_px = float(np.hypot(reprojected[0] - clicked[0], reprojected[1] - clicked[1]))
        errors.append(error_px)
        cv2.line(canvas, clicked, reprojected, _COLOR_HOMOGRAPHY_ERROR, 1, cv2.LINE_AA)
    return errors


def _draw_bbox_on_crop(
    canvas: np.ndarray,
    player: PlayerProjection,
    crop_origin: tuple[int, int],
    scale_x: float,
    scale_y: float,
    crop_canvas_origin: tuple[int, int],
) -> None:
    ox, oy = crop_origin
    cx, cy = crop_canvas_origin
    x0, y0, x1, y1 = _bbox_to_ints(player.bbox)
    pt1 = _crop_point(np.array([x0, y0]), ox, oy, scale_x, scale_y, cx, cy)
    pt2 = _crop_point(np.array([x1, y1]), ox, oy, scale_x, scale_y, cx, cy)
    cv2.rectangle(canvas, pt1, pt2, (255, 255, 255), 1, cv2.LINE_AA)


def _extract_debug_crop(
    image: np.ndarray,
    player: PlayerProjection,
    inverse_homography: np.ndarray,
    attack_direction: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    image_h, image_w = image.shape[:2]
    x0, y0, x1, y1 = _bbox_to_ints(player.bbox)
    xs = [x0, x1]
    ys = [y0, y1]

    projection_debug = player.projection_debug
    if projection_debug is not None:
        xs.append(int(round(float(projection_debug.anchor_pixel_xy[0]))))
        ys.append(int(round(float(projection_debug.anchor_pixel_xy[1]))))
        for keypoint in projection_debug.keypoints.values():
            if keypoint.projected_pitch_xy is None:
                continue
            projected_pixel = _pitch_to_image(inverse_homography, keypoint.projected_pitch_xy)
            if projected_pixel is None:
                continue
            xs.append(projected_pixel[0])
            ys.append(projected_pixel[1])

        furthest_name = player.leading_projected_keypoint_name(attack_direction)
        furthest_pitch_xy = player.projected_keypoints.get(furthest_name)
        if furthest_pitch_xy is not None:
            furthest_pixel = _pitch_to_image(inverse_homography, furthest_pitch_xy)
            if furthest_pixel is not None:
                xs.append(furthest_pixel[0])
                ys.append(furthest_pixel[1])

    content_x0 = min(xs)
    content_x1 = max(xs)
    content_y0 = min(ys)
    content_y1 = max(ys)
    content_width = max(1, content_x1 - content_x0)
    content_height = max(1, content_y1 - content_y0)

    pad_x = int(round(content_width * 0.14)) + 40
    pad_top = int(round(content_height * 0.16)) + 40
    pad_bottom = int(round(content_height * 0.16)) + 40

    crop_x0 = max(0, content_x0 - pad_x)
    crop_y0 = max(0, content_y0 - pad_top)
    crop_x1 = min(image_w, content_x1 + pad_x)
    crop_y1 = min(image_h, content_y1 + pad_bottom)

    crop_x0, crop_y0, crop_x1, crop_y1 = _expand_crop_to_aspect(
        crop_x0,
        crop_y0,
        crop_x1,
        crop_y1,
        image_w=image_w,
        image_h=image_h,
        target_aspect=_CROP_PANEL_WIDTH / _CARD_SIZE[0],
    )

    return image[crop_y0:crop_y1, crop_x0:crop_x1].copy(), (crop_x0, crop_y0)


def _fit_crop_to_canvas(
    crop: np.ndarray,
    target_width: int,
    target_height: int,
) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
    crop_h, crop_w = crop.shape[:2]
    if crop_h <= 0 or crop_w <= 0:
        canvas = np.full((target_height, target_width, 3), 255, dtype=np.uint8)
        return canvas, (1.0, 1.0), (0, 0)

    scale = min(target_width / crop_w, target_height / crop_h)
    resized_w = max(1, int(round(crop_w * scale)))
    resized_h = max(1, int(round(crop_h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (resized_w, resized_h), interpolation=interpolation)

    canvas = np.full((target_height, target_width, 3), 255, dtype=np.uint8)
    offset_x = max(0, (target_width - resized_w) // 2)
    offset_y = max(0, (target_height - resized_h) // 2)
    canvas[offset_y : offset_y + resized_h, offset_x : offset_x + resized_w] = resized
    scale_x = resized_w / max(crop_w, 1)
    scale_y = resized_h / max(crop_h, 1)
    return canvas, (scale_x, scale_y), (offset_x, offset_y)


def _expand_crop_to_aspect(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    image_w: int,
    image_h: int,
    target_aspect: float,
) -> tuple[int, int, int, int]:
    width = max(1, x1 - x0)
    height = max(1, y1 - y0)
    current_aspect = width / max(height, 1)

    if current_aspect < target_aspect:
        target_width = int(round(height * target_aspect))
        x0, x1 = _expand_interval_to_length(x0, x1, target_width, image_w)
    elif current_aspect > target_aspect:
        target_height = int(round(width / target_aspect))
        y0, y1 = _expand_interval_to_length(y0, y1, target_height, image_h)

    return x0, y0, x1, y1


def _expand_interval_to_length(
    start: int,
    end: int,
    target_length: int,
    max_length: int,
) -> tuple[int, int]:
    current_length = max(1, end - start)
    if target_length <= current_length:
        return max(0, start), min(max_length, end)
    if target_length >= max_length:
        return 0, max_length

    center = (start + end) / 2.0
    new_start = int(round(center - target_length / 2.0))
    new_end = new_start + target_length

    if new_start < 0:
        new_end -= new_start
        new_start = 0
    if new_end > max_length:
        new_start -= new_end - max_length
        new_end = max_length

    new_start = max(0, new_start)
    new_end = min(max_length, new_end)
    return new_start, new_end


def _bbox_to_ints(bbox: np.ndarray) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = np.asarray(bbox, dtype=np.float32).tolist()
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


def _crop_point(
    point_xy: np.ndarray,
    offset_x: int,
    offset_y: int,
    scale_x: float,
    scale_y: float,
    canvas_offset_x: int = 0,
    canvas_offset_y: int = 0,
) -> tuple[int, int]:
    return (
        canvas_offset_x + int(round((float(point_xy[0]) - offset_x) * scale_x)),
        canvas_offset_y + int(round((float(point_xy[1]) - offset_y) * scale_y)),
    )


def _make_card_sheet(cards: Sequence[np.ndarray], columns: int = 2) -> np.ndarray:
    rows = ceil(len(cards) / columns)
    card_h, card_w = cards[0].shape[:2]
    gutter = 18
    sheet = np.full(
        (
            rows * card_h + (rows + 1) * gutter,
            columns * card_w + (columns + 1) * gutter,
            3,
        ),
        245,
        dtype=np.uint8,
    )

    for index, card in enumerate(cards):
        row = index // columns
        column = index % columns
        y0 = gutter + row * (card_h + gutter)
        x0 = gutter + column * (card_w + gutter)
        sheet[y0 : y0 + card_h, x0 : x0 + card_w] = card

    return sheet


def _draw_dashed_line(
    canvas: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_length: int = 7,
    gap_length: int = 5,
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


def _draw_local_grid(
    canvas: np.ndarray,
    plot_x0: int,
    plot_y0: int,
    plot_w: int,
    plot_h: int,
    view_x0: float,
    view_x1: float,
    view_y0: float,
    view_y1: float,
) -> None:
    def to_canvas(x_value: float, y_value: float) -> tuple[int, int]:
        x_norm = (x_value - view_x0) / max(view_x1 - view_x0, 1e-6)
        y_norm = (y_value - view_y0) / max(view_y1 - view_y0, 1e-6)
        col = int(round(plot_x0 + x_norm * plot_w))
        row = int(round(plot_y0 + plot_h - y_norm * plot_h))
        return col, row

    step = 1.0 if max(view_x1 - view_x0, view_y1 - view_y0) <= 10.0 else 2.0

    first_x = int(np.floor(view_x0 / step))
    last_x = int(np.ceil(view_x1 / step))
    for tick in range(first_x, last_x + 1):
        x_value = tick * step
        col, _ = to_canvas(x_value, view_y0)
        cv2.line(
            canvas,
            (col, plot_y0),
            (col, plot_y0 + plot_h),
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )

    first_y = int(np.floor(view_y0 / step))
    last_y = int(np.ceil(view_y1 / step))
    for tick in range(first_y, last_y + 1):
        y_value = tick * step
        _, row = to_canvas(view_x0, y_value)
        cv2.line(
            canvas,
            (plot_x0, row),
            (plot_x0 + plot_w, row),
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )


def _local_point_visible(
    point_xy: np.ndarray,
    view_x0: float,
    view_x1: float,
    view_y0: float,
    view_y1: float,
) -> bool:
    return (
        view_x0 <= float(point_xy[0]) <= view_x1
        and view_y0 <= float(point_xy[1]) <= view_y1
    )


def _body17_edge_is_visible(
    scores_body17: np.ndarray | None,
    start_idx: int,
    end_idx: int,
) -> bool:
    if scores_body17 is None:
        return True
    return (
        float(scores_body17[start_idx]) >= settings.KEYPOINT_SCORE_THRESHOLD
        and float(scores_body17[end_idx]) >= settings.KEYPOINT_SCORE_THRESHOLD
    )


def _debug_player_color(player_index: int, label: str | None) -> tuple[int, int, int]:
    if label == settings.ATTACKING_TEAM_LABEL:
        return _COLOR_ATTACKER_DEBUG
    if label == settings.DEFENDING_TEAM_LABEL:
        return _COLOR_DEFENDER_DEBUG
    if label == settings.REFEREE_LABEL:
        return _COLOR_REFEREE_DEBUG
    if label == settings.OTHER_LABEL:
        return _COLOR_OTHER_DEBUG
    palette = (
        _COLOR_ATTACKER_DEBUG,
        _COLOR_DEFENDER_DEBUG,
        _COLOR_REFEREE_DEBUG,
        _COLOR_OTHER_DEBUG,
    )
    return palette[player_index % len(palette)]


def _sort_players_for_debug(
    players: Sequence[PlayerProjection],
    labels: Sequence[str | None] | None,
) -> list[PlayerProjection]:
    label_order = {
        settings.ATTACKING_TEAM_LABEL: 0,
        settings.DEFENDING_TEAM_LABEL: 1,
        settings.REFEREE_LABEL: 2,
        settings.OTHER_LABEL: 3,
        None: 4,
    }
    return sorted(
        players,
        key=lambda player: (
            label_order.get(_label_for_player(labels, player.index), 4),
            player.index,
        ),
    )


def _short_keypoint_name(name: str) -> str:
    aliases = {
        "head": "head",
        "left_ear": "l_ear",
        "right_ear": "r_ear",
        "left_heel": "l_hel",
        "right_heel": "r_hel",
        "left_big_toe": "l_big",
        "right_big_toe": "r_big",
        "left_small_toe": "l_sml",
        "right_small_toe": "r_sml",
        "left_ankle": "l_ank",
        "right_ankle": "r_ank",
        "left_shoulder": "l_sh",
        "right_shoulder": "r_sh",
        "left_hip": "l_hp",
        "right_hip": "r_hp",
        "left_knee": "l_kn",
        "right_knee": "r_kn",
    }
    return aliases.get(name, name[:4])
def _point_inside_canvas(point_xy: tuple[int, int], canvas: np.ndarray) -> bool:
    return 0 <= point_xy[0] < canvas.shape[1] and 0 <= point_xy[1] < canvas.shape[0]
