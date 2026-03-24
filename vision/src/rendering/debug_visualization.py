"""Debug rendering helpers for inspecting pose and ground projection quality."""

from __future__ import annotations

from math import ceil
from typing import Sequence

import cv2
import numpy as np

from ..domain import settings
from ..domain.models import OffsideDecision, PlayerProjection
from .visualization import (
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
_COLOR_ESTIMATED = (0, 165, 255)
_COLOR_PROJECTED = (255, 255, 0)
_COLOR_FOCUS = (0, 235, 255)
_COLOR_DASH = (165, 165, 165)
_COLOR_SKELETON = (163, 73, 164)
_COLOR_ANCHOR = (255, 255, 255)
_COLOR_OK_TEXT = (100, 100, 100)
_COLOR_SKIP_TEXT = (0, 0, 200)
_COLOR_TEXT = (18, 18, 18)
_CARD_SIZE = (420, 1100)


def render_projection_debug_artifacts(
    image: np.ndarray,
    players: Sequence[PlayerProjection],
    homography: np.ndarray,
    labels: Sequence[str | None] | None = None,
    offside_decision: OffsideDecision | None = None,
    attack_direction: int = 1,
) -> dict[str, np.ndarray]:
    """Render a full set of debug images for pose and projection inspection."""
    effective_attack_direction = (
        offside_decision.attack_direction if offside_decision is not None else attack_direction
    )
    ordered_players = _sort_players_for_debug(players, labels)
    artifacts: dict[str, np.ndarray] = {
        "projection_debug_frame.jpg": draw_projection_debug_frame(
            image,
            ordered_players,
            homography,
            labels=labels,
        ),
        "projection_debug_pitch.jpg": draw_projection_debug_pitch(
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
        artifacts[f"players/player_{player.index:02d}_projection_debug.jpg"] = card

    if cards:
        artifacts["projection_debug_players.jpg"] = _make_card_sheet(
            cards,
            columns=min(len(cards), 4),
        )

    return artifacts


def draw_projection_debug_frame(
    image: np.ndarray,
    players: Sequence[PlayerProjection],
    homography: np.ndarray,
    labels: Sequence[str | None] | None = None,
) -> np.ndarray:
    """Draw only player boxes and compact metadata on the frame."""
    canvas = image.copy()

    _draw_banner(
        canvas,
        (18, 18),
        (
            f"projection debug | players: {len(players)}",
            f"threshold: {settings.KEYPOINT_SCORE_THRESHOLD:.2f}",
        ),
    )

    for player in players:
        label = _label_for_player(labels, player.index)
        color = _debug_player_color(player.index, label)
        _draw_player_bbox(canvas, player, color, label)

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

    _draw_banner(
        canvas,
        (18, 18),
        (
            "pitch debug",
            "naranja: estimado | cian: proyectado",
        ),
    )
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
    crop, crop_origin = _extract_debug_crop(image, player.bbox)
    crop_h, crop_w = crop.shape[:2]

    crop_canvas = cv2.resize(crop, (520, _CARD_SIZE[0]), interpolation=cv2.INTER_LINEAR)
    scale_x = crop_canvas.shape[1] / max(crop_w, 1)
    scale_y = crop_canvas.shape[0] / max(crop_h, 1)

    _draw_pose_skeleton_on_crop(
        crop_canvas,
        player.keypoints_body17,
        player.keypoint_scores_body17,
        crop_origin,
        scale_x,
        scale_y,
        color,
    )
    _draw_projection_traces_on_crop(
        crop_canvas,
        player,
        inverse_homography,
        crop_origin,
        scale_x,
        scale_y,
        color,
        attack_direction,
    )
    _draw_crop_header(crop_canvas, player, label)

    side_panel = _draw_player_metrics_panel(
        player,
        label,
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
    text = f"P{player.index:02d} {player.bbox_score:.2f}"
    cv2.putText(
        canvas,
        text,
        (x0 + 4, max(18, y0 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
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
    color: tuple[int, int, int],
) -> None:
    ox, oy = crop_origin
    for start_idx, end_idx in _COCO_BODY17_EDGES:
        if not _body17_edge_is_visible(scores_body17, start_idx, end_idx):
            continue
        start = _crop_point(keypoints_body17[start_idx], ox, oy, scale_x, scale_y)
        end = _crop_point(keypoints_body17[end_idx], ox, oy, scale_x, scale_y)
        cv2.line(canvas, start, end, _COLOR_SKELETON, 2, cv2.LINE_AA)

    for index, point in enumerate(keypoints_body17):
        if scores_body17 is not None and float(scores_body17[index]) < settings.KEYPOINT_SCORE_THRESHOLD:
            continue
        center = _crop_point(point, ox, oy, scale_x, scale_y)
        cv2.circle(canvas, center, 4, _COLOR_SKELETON, -1, cv2.LINE_AA)


def _draw_projection_traces_on_crop(
    canvas: np.ndarray,
    player: PlayerProjection,
    inverse_homography: np.ndarray,
    crop_origin: tuple[int, int],
    scale_x: float,
    scale_y: float,
    color: tuple[int, int, int],
    attack_direction: int,
) -> None:
    projection_debug = player.projection_debug
    if projection_debug is None:
        return

    ox, oy = crop_origin
    furthest_name = player.leading_projected_keypoint_name(attack_direction)
    furthest_pitch_xy = player.projected_keypoints[furthest_name]

    for keypoint in projection_debug.keypoints.values():
        start = _crop_point(keypoint.image_point_xy, ox, oy, scale_x, scale_y)
        point_color = _COLOR_ESTIMATED if keypoint.used else _COLOR_SKIPPED
        cv2.circle(canvas, start, 4, point_color, -1, cv2.LINE_AA)
        if not keypoint.used or keypoint.projected_pitch_xy is None:
            continue

        end_abs = _pitch_to_image(inverse_homography, keypoint.projected_pitch_xy)
        if end_abs is None:
            continue
        end = _crop_point(np.array(end_abs, dtype=np.float32), ox, oy, scale_x, scale_y)
        if not _point_inside_canvas(end, canvas):
            continue

        _draw_dashed_line(canvas, start, end, _COLOR_DASH, thickness=1)
        cv2.circle(canvas, end, 5, _COLOR_PROJECTED, -1, cv2.LINE_AA)

    anchor = _crop_point(projection_debug.anchor_pixel_xy, ox, oy, scale_x, scale_y)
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
        furthest = _crop_point(np.array(furthest_abs, dtype=np.float32), ox, oy, scale_x, scale_y)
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
    label: str | None,
) -> None:
    cv2.rectangle(crop_canvas, (0, 0), (crop_canvas.shape[1], 42), (0, 0, 0), -1)
    title = f"P{player.index:02d} | bbox {player.bbox_score:.2f}"
    cv2.putText(
        crop_canvas,
        title,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def _draw_player_metrics_panel(
    player: PlayerProjection,
    label: str | None,
    color: tuple[int, int, int],
    attack_direction: int,
) -> np.ndarray:
    panel = np.full((_CARD_SIZE[0], _CARD_SIZE[1] - 520, 3), 255, dtype=np.uint8)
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


def _extract_debug_crop(
    image: np.ndarray,
    bbox: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int]]:
    x0, y0, x1, y1 = _bbox_to_ints(bbox)
    width = max(1, x1 - x0)
    height = max(1, y1 - y0)

    pad_x = int(round(width * 0.12)) + 10
    pad_top = int(round(height * 0.08)) + 6
    pad_bottom = int(round(height * 0.35)) + 22

    crop_x0 = max(0, x0 - pad_x)
    crop_y0 = max(0, y0 - pad_top)
    crop_x1 = min(image.shape[1], x1 + pad_x)
    crop_y1 = min(image.shape[0], y1 + pad_bottom)
    return image[crop_y0:crop_y1, crop_x0:crop_x1].copy(), (crop_x0, crop_y0)


def _bbox_to_ints(bbox: np.ndarray) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = np.asarray(bbox, dtype=np.float32).tolist()
    return int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))


def _crop_point(
    point_xy: np.ndarray,
    offset_x: int,
    offset_y: int,
    scale_x: float,
    scale_y: float,
) -> tuple[int, int]:
    return (
        int(round((float(point_xy[0]) - offset_x) * scale_x)),
        int(round((float(point_xy[1]) - offset_y) * scale_y)),
    )


def _draw_banner(
    canvas: np.ndarray,
    origin: tuple[int, int],
    lines: Sequence[str],
) -> None:
    x0, y0 = origin
    width = max(
        cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for line in lines
    ) + 18
    height = 12 + len(lines) * 22
    cv2.rectangle(canvas, (x0, y0), (x0 + width, y0 + height), (0, 0, 0), -1)
    for index, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (x0 + 8, y0 + 20 + index * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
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
        return (0, 0, 255)
    if label == settings.DEFENDING_TEAM_LABEL:
        return (255, 0, 0)
    if label == settings.REFEREE_LABEL:
        return (255, 255, 255)
    if label == settings.OTHER_LABEL:
        return (0, 255, 255)
    palette = (
        (0, 0, 255),
        (255, 0, 0),
        (255, 255, 255),
        (0, 255, 255),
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
