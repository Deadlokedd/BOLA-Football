"""Rendering functions for the annotated frame and bird's-eye pitch view."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from ..domain import settings
from ..domain.models import OffsideDecision, PlayerProjection
from ..ui.player_geometry import bbox_to_ints
from ..ui.style import (
    COLOR_BLUE,
    COLOR_RED,
    PALETTE,
    draw_panel,
    draw_raster_text,
    measure_raster_text,
    render_theme_for_canvas,
)

_PLAYER_COLORS = [
    (0, 0, 255),
    (255, 0, 0),
    (0, 200, 0),
    (0, 165, 255),
    (255, 0, 255),
    (0, 255, 255),
    (128, 0, 128),
    (0, 128, 255),
    (203, 192, 255),
    (0, 255, 128),
]

_COLOR_ATTACKER = COLOR_RED
_COLOR_DEFENDER = COLOR_BLUE
_COLOR_KEY_DEFENDER = PALETTE.accent_yellow
_COLOR_OFFSIDE = COLOR_RED
_COLOR_OFFSIDE_FRAME = (0, 0, 255)  # pure vivid red (BGR)
_COLOR_ONSIDE = PALETTE.accent_green
_BIRDS_EYE_OFFSIDE_LINE_THICKNESS = 5
_BIRDS_EYE_PLAYER_RADIUS = 21
_BIRDS_EYE_KEY_DEFENDER_RADIUS = 21
_BIRDS_EYE_KEY_RING_GAP = 6


def _any_offside(offside_decision: OffsideDecision | None) -> bool:
    if offside_decision is None:
        return False
    return any(s.is_offside for s in offside_decision.attackers.values())


def draw_frame(
    image: np.ndarray,
    players: Sequence[PlayerProjection],
    homography: np.ndarray,
    labels: Sequence[str | None] | None = None,
    offside_decision: OffsideDecision | None = None,
    attack_direction: int = 1,
    show_attacker_tags: bool = True,
) -> np.ndarray:
    """Render the annotated camera frame."""
    inverse_homography = np.linalg.inv(homography)
    canvas = image.copy()
    offside_overlay = np.zeros_like(canvas)
    ring_overlay = np.zeros_like(canvas)
    occlusion_mask = _build_player_occlusion_mask(image.shape[:2], players)

    labels_active = labels is not None and offside_decision is not None
    has_offside = _any_offside(offside_decision)
    key_defender_index = (
        offside_decision.last_defender_index if offside_decision is not None else -1
    )
    attackers = offside_decision.attackers if offside_decision is not None else {}
    offside_x = offside_decision.offside_x if offside_decision is not None else None
    effective_attack_direction = (
        offside_decision.attack_direction if offside_decision is not None else attack_direction
    )

    if offside_x is not None:
        y_samples = np.linspace(0, settings.FIELD_WIDTH, 40)
        image_points = [
            _pitch_to_image(inverse_homography, (offside_x, y_value))
            for y_value in y_samples
        ]
        image_points = [
            point for point in image_points if point is not None and _in_image(point, image)
        ]
        if len(image_points) >= 2:
            points = np.array(image_points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(offside_overlay, [points], False, _COLOR_OFFSIDE_FRAME, 6, cv2.LINE_8)

    for player in players:
        label = _label_for_player(labels, player.index)
        if labels_active and label not in (
            settings.ATTACKING_TEAM_LABEL,
            settings.DEFENDING_TEAM_LABEL,
        ):
            continue

        attacker_state = attackers.get(player.index)
        is_offside_attacker = (
            labels_active
            and label == settings.ATTACKING_TEAM_LABEL
            and attacker_state is not None
            and attacker_state.is_offside
        )
        color = _player_color(player.index, label, is_offside_attacker, labels_active)

        ring = _player_ground_ring_on_frame(
            homography,
            inverse_homography,
            player,
            image,
            margin_m=0.35,
        )
        if ring is not None:
            thickness = 6 if is_offside_attacker else 3
            cv2.polylines(ring_overlay, [ring], True, color, thickness, cv2.LINE_8)
            if is_offside_attacker:
                key_ring = _player_ground_ring_on_frame(
                    homography,
                    inverse_homography,
                    player,
                    image,
                    margin_m=0.65,
                )
                if key_ring is not None:
                    cv2.polylines(
                        ring_overlay,
                        [key_ring],
                        True,
                        _COLOR_KEY_DEFENDER,
                        thickness,
                        cv2.LINE_8,
                    )

    _apply_line_overlay(canvas, offside_overlay, occlusion_mask=occlusion_mask)
    _apply_line_overlay(canvas, ring_overlay)

    for player in players:
        label = _label_for_player(labels, player.index)
        if labels_active and label not in (
            settings.ATTACKING_TEAM_LABEL,
            settings.DEFENDING_TEAM_LABEL,
        ):
            continue

        attackers = offside_decision.attackers if offside_decision is not None else {}
        max_pitch_xy = player.projected_keypoints[
            player.leading_projected_keypoint_name(effective_attack_direction)
        ]
        if not _in_pitch(max_pitch_xy):
            continue

        max_px = _pitch_to_image(inverse_homography, max_pitch_xy)
        if max_px is None or not _in_image(max_px, image):
            continue

        point_color = _point_color(player.index, label, labels_active)
        cv2.circle(canvas, max_px, 5, point_color, -1, cv2.LINE_AA)
        cv2.circle(canvas, max_px, 5, PALETTE.white, 1, cv2.LINE_8)

        if show_attacker_tags and labels_active and label == settings.ATTACKING_TEAM_LABEL:
            attacker_state = attackers.get(player.index)
            if attacker_state is not None:
                x0_b, _y0_b, x1_b, y1_b = bbox_to_ints(player.bbox)
                cx = (x0_b + x1_b) // 2
                _draw_state_tag(
                    canvas,
                    (cx, y1_b + 6),
                    attacker_state.is_offside,
                    onside_color=(20, 150, 20),
                    emphasis="frame_label",
                )

    return canvas


def draw_birds_eye(
    players: Sequence[PlayerProjection],
    labels: Sequence[str | None] | None = None,
    offside_decision: OffsideDecision | None = None,
    attack_direction: int = 1,
    pitch_length: float = settings.FIELD_LENGTH,
    pitch_width: float = settings.FIELD_WIDTH,
    pixels_per_metre: float = 10.0,
    margin: int = 40,
    show_offside_line: bool = True,
    show_attacker_tags: bool = True,
    player_radius_scale: float = 1.0,
) -> np.ndarray:
    """Render the bird's-eye pitch view."""
    canvas_width = int(round(pitch_length * pixels_per_metre)) + 2 * margin
    canvas_height = int(round(pitch_width * pixels_per_metre)) + 2 * margin
    canvas = np.full((canvas_height, canvas_width, 3), 255, dtype=np.uint8)

    _draw_pitch_lines(canvas, pixels_per_metre, margin, canvas_height)

    labels_active = labels is not None and offside_decision is not None
    has_offside = _any_offside(offside_decision)
    key_defender_index = (
        offside_decision.last_defender_index if offside_decision is not None else -1
    )
    attackers = offside_decision.attackers if offside_decision is not None else {}
    offside_x = offside_decision.offside_x if offside_decision is not None else None
    effective_attack_direction = (
        offside_decision.attack_direction if offside_decision is not None else attack_direction
    )

    if show_offside_line and offside_x is not None:
        col_line, _ = _pitch_to_canvas(
            np.array([offside_x, 0.0], dtype=np.float32),
            pixels_per_metre,
            margin,
            canvas_height,
        )
        cv2.line(
            canvas,
            (col_line, margin),
            (col_line, canvas_height - margin),
            _COLOR_OFFSIDE,
            _BIRDS_EYE_OFFSIDE_LINE_THICKNESS,
            cv2.LINE_AA,
        )
        if show_attacker_tags:
            _draw_state_tag(
                canvas,
                (col_line + 8, margin + 22),
                True,
                onside_color=_COLOR_ONSIDE,
                emphasis="large",
            )

    for player in players:
        label = _label_for_player(labels, player.index)
        if labels_active and label not in (
            settings.ATTACKING_TEAM_LABEL,
            settings.DEFENDING_TEAM_LABEL,
        ):
            continue

        attacker_state = attackers.get(player.index)
        is_offside_attacker = (
            labels_active
            and label == settings.ATTACKING_TEAM_LABEL
            and attacker_state is not None
            and attacker_state.is_offside
        )
        color = _player_color(player.index, label, is_offside_attacker, labels_active)

        point_name = player.leading_projected_keypoint_name(effective_attack_direction)
        pitch_xy = player.projected_keypoints[point_name]
        if not _in_pitch(pitch_xy):
            continue

        col, row = _pitch_to_canvas(
            np.array(pitch_xy, dtype=np.float32),
            pixels_per_metre,
            margin,
            canvas_height,
        )
        base_radius = (
            _BIRDS_EYE_KEY_DEFENDER_RADIUS
            if is_offside_attacker
            else _BIRDS_EYE_PLAYER_RADIUS
        )
        radius = max(2, int(round(base_radius * max(player_radius_scale, 0.1))))
        cv2.circle(canvas, (col, row), radius, color, -1)
        cv2.circle(canvas, (col, row), radius, (0, 0, 0), 2, cv2.LINE_AA)
        if is_offside_attacker:
            cv2.circle(
                canvas,
                (col, row),
                radius
                + int(round(_BIRDS_EYE_KEY_RING_GAP * max(player_radius_scale, 0.1))),
                _COLOR_KEY_DEFENDER,
                2,
                cv2.LINE_AA,
            )

        if (
            show_attacker_tags
            and labels_active
            and label == settings.ATTACKING_TEAM_LABEL
        ):
            attacker_state = attackers.get(player.index)
            if attacker_state is not None:
                _draw_state_tag(
                    canvas,
                    (col + radius + 6, row - radius - 2),
                    attacker_state.is_offside,
                    onside_color=_COLOR_ONSIDE,
                    emphasis="large",
                )

    return canvas


def _pitch_to_canvas(
    pitch_xy: np.ndarray,
    scale: float,
    margin: int,
    canvas_height: int,
) -> tuple[int, int]:
    col = int(round(float(pitch_xy[0]) * scale + margin))
    row = int(round(canvas_height - margin - float(pitch_xy[1]) * scale))
    return col, row


def _pitch_to_image(
    inverse_homography: np.ndarray,
    pitch_xy: tuple[float, float] | np.ndarray,
) -> tuple[int, int] | None:
    point = np.array([pitch_xy[0], pitch_xy[1], 1.0], dtype=np.float64)
    pixel = inverse_homography @ point
    if abs(pixel[2]) < 1e-9:
        return None
    pixel /= pixel[2]
    return int(pixel[0]), int(pixel[1])


def _in_pitch(pitch_xy: tuple[float, float] | np.ndarray) -> bool:
    x_value, y_value = float(pitch_xy[0]), float(pitch_xy[1])
    return 0 <= x_value <= settings.FIELD_LENGTH and 0 <= y_value <= settings.FIELD_WIDTH


def _in_image(point: tuple[int, int], image: np.ndarray) -> bool:
    height, width = image.shape[:2]
    return 0 <= point[0] < width and 0 <= point[1] < height


def _player_ground_ring_on_frame(
    homography: np.ndarray,
    inverse_homography: np.ndarray,
    player: PlayerProjection,
    image: np.ndarray,
    margin_m: float = 0.35,
    n_points: int = 40,
) -> np.ndarray | None:
    center = _ground_ring_center_on_image(player)
    if center is None:
        return None
    if not _in_image(center, image):
        return None

    x0, _y0, x1, _y1 = bbox_to_ints(player.bbox)
    bbox_width = max(1.0, float(x1 - x0))
    center_pitch = _image_to_pitch(homography, center)
    if center_pitch is None:
        return None

    half_width_px = bbox_width / 2.0
    left_pitch = _image_to_pitch(homography, (center[0] - half_width_px, center[1]))
    right_pitch = _image_to_pitch(homography, (center[0] + half_width_px, center[1]))
    if left_pitch is None or right_pitch is None:
        return None

    radius_m = (
        float(np.linalg.norm(left_pitch - center_pitch))
        + float(np.linalg.norm(right_pitch - center_pitch))
    ) / 2.0
    if radius_m <= 1e-6:
        return None

    scale = 1.0
    if margin_m > 0.35:
        scale += ((margin_m - 0.35) / 0.30) * 0.25
    radius_m *= scale

    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    projected_ring: list[tuple[int, int]] = []
    visible_points = 0
    for angle in angles:
        pitch_point = (
            float(center_pitch[0] + radius_m * np.cos(angle)),
            float(center_pitch[1] + radius_m * np.sin(angle)),
        )
        point = _pitch_to_image(inverse_homography, pitch_point)
        if point is None:
            continue
        projected_ring.append(point)
        if _in_image(point, image):
            visible_points += 1

    if len(projected_ring) < 6 or visible_points == 0:
        return None

    return np.array(projected_ring, dtype=np.int32).reshape(-1, 1, 2)


def _image_to_pitch(
    homography: np.ndarray,
    image_xy: tuple[float, float] | np.ndarray,
) -> np.ndarray | None:
    point = np.array([[[float(image_xy[0]), float(image_xy[1])]]], dtype=np.float32)
    try:
        pitch_xy = cv2.perspectiveTransform(point, homography)[0, 0]
    except cv2.error:
        return None
    if not np.all(np.isfinite(pitch_xy)):
        return None
    return pitch_xy.astype(np.float32)


def _ground_ring_center_on_image(player: PlayerProjection) -> tuple[int, int] | None:
    ankle_midpoint = _ankle_midpoint_on_image(player)
    if ankle_midpoint is not None:
        return ankle_midpoint
    x0, _y0, x1, y1 = bbox_to_ints(player.bbox)
    return int(round((x0 + x1) / 2.0)), int(round(y1))


def _ankle_midpoint_on_image(player: PlayerProjection) -> tuple[int, int] | None:
    if player.keypoints_body17.shape[0] <= settings.ANKLE_RIGHT_INDEX:
        return None

    x0, y0, x1, y1 = bbox_to_ints(player.bbox)
    width = max(1.0, float(x1 - x0))
    height = max(1.0, float(y1 - y0))
    valid_points: list[np.ndarray] = []
    for ankle_index in (settings.ANKLE_LEFT_INDEX, settings.ANKLE_RIGHT_INDEX):
        point = np.asarray(player.keypoints_body17[ankle_index], dtype=np.float32)
        if not np.all(np.isfinite(point)):
            return None
        if player.keypoint_scores_body17 is not None:
            score = float(player.keypoint_scores_body17[ankle_index])
            if score < settings.KEYPOINT_SCORE_THRESHOLD:
                return None
        if not (
            x0 - width * 0.25 <= float(point[0]) <= x1 + width * 0.25
            and y0 - height * 0.25 <= float(point[1]) <= y1 + height * 0.50
        ):
            return None
        valid_points.append(point)

    midpoint = np.mean(np.array(valid_points, dtype=np.float32), axis=0)
    return int(round(float(midpoint[0]))), int(round(float(midpoint[1])))


def _build_player_occlusion_mask(
    image_shape: tuple[int, int],
    players: Sequence[PlayerProjection],
    *,
    padding: int = 1,
) -> np.ndarray:
    """Build a filled bbox mask used to hide line overlays behind players."""
    image_height, image_width = image_shape
    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    for player in players:
        x0, y0, x1, y1 = bbox_to_ints(player.bbox)
        left = max(0, min(x0 - padding, image_width - 1))
        top = max(0, min(y0 - padding, image_height - 1))
        right = max(0, min(x1 + padding, image_width - 1))
        bottom = max(0, min(y1 + padding, image_height - 1))
        if left >= right or top >= bottom:
            continue
        cv2.rectangle(mask, (left, top), (right, bottom), 255, -1)
    return mask


def _apply_line_overlay(
    canvas: np.ndarray,
    line_overlay: np.ndarray,
    *,
    occlusion_mask: np.ndarray | None = None,
) -> None:
    """Composite only line pixels, optionally hiding them behind player masks."""
    line_mask = np.any(line_overlay != 0, axis=2)
    if occlusion_mask is not None:
        line_mask &= occlusion_mask == 0
    canvas[line_mask] = line_overlay[line_mask]


def _draw_pitch_lines(
    canvas: np.ndarray,
    scale: float,
    margin: int,
    canvas_height: int,
) -> None:
    black = (0, 0, 0)
    line_width = 2

    def to_canvas(x_value: float, y_value: float) -> tuple[int, int]:
        return _pitch_to_canvas(
            np.array([x_value, y_value], dtype=np.float32),
            scale,
            margin,
            canvas_height,
        )

    cv2.rectangle(
        canvas,
        to_canvas(0, 0),
        to_canvas(settings.FIELD_LENGTH, settings.FIELD_WIDTH),
        black,
        line_width,
    )
    cv2.line(
        canvas,
        to_canvas(settings.FIELD_LENGTH / 2, 0),
        to_canvas(settings.FIELD_LENGTH / 2, settings.FIELD_WIDTH),
        black,
        line_width,
    )
    center_x, center_y = to_canvas(settings.FIELD_LENGTH / 2, settings.FIELD_WIDTH / 2)
    cv2.circle(
        canvas,
        (center_x, center_y),
        int(round(settings.CENTER_CIRCLE_RADIUS * scale)),
        black,
        line_width,
    )
    cv2.circle(canvas, (center_x, center_y), 4, black, -1)

    for x0, x1 in (
        (0, settings.PENALTY_AREA_LENGTH),
        (settings.FIELD_LENGTH - settings.PENALTY_AREA_LENGTH, settings.FIELD_LENGTH),
    ):
        penalty_y0 = (settings.FIELD_WIDTH - settings.PENALTY_AREA_WIDTH) / 2
        cv2.rectangle(
            canvas,
            to_canvas(x0, penalty_y0),
            to_canvas(x1, penalty_y0 + settings.PENALTY_AREA_WIDTH),
            black,
            line_width,
        )

    for x0, x1 in (
        (0, settings.GOAL_AREA_LENGTH),
        (settings.FIELD_LENGTH - settings.GOAL_AREA_LENGTH, settings.FIELD_LENGTH),
    ):
        goal_y0 = (settings.FIELD_WIDTH - settings.GOAL_AREA_WIDTH) / 2
        cv2.rectangle(
            canvas,
            to_canvas(x0, goal_y0),
            to_canvas(x1, goal_y0 + settings.GOAL_AREA_WIDTH),
            black,
            line_width,
        )

    left_spot = to_canvas(settings.PENALTY_SPOT_DISTANCE, settings.FIELD_WIDTH / 2)
    right_spot = to_canvas(
        settings.FIELD_LENGTH - settings.PENALTY_SPOT_DISTANCE,
        settings.FIELD_WIDTH / 2,
    )
    radius_px = int(round(settings.CENTER_CIRCLE_RADIUS * scale))
    penalty_arc_angle = settings.penalty_arc_half_angle_deg()
    cv2.circle(canvas, left_spot, 4, black, -1)
    cv2.circle(canvas, right_spot, 4, black, -1)
    cv2.ellipse(
        canvas,
        left_spot,
        (radius_px, radius_px),
        0,
        -penalty_arc_angle,
        penalty_arc_angle,
        black,
        line_width,
    )
    cv2.ellipse(
        canvas,
        right_spot,
        (radius_px, radius_px),
        0,
        180 - penalty_arc_angle,
        180 + penalty_arc_angle,
        black,
        line_width,
    )


def _player_color(
    player_index: int,
    label: str | None,
    is_offside_attacker: bool,
    labels_active: bool,
) -> tuple[int, int, int]:
    if not labels_active:
        return _PLAYER_COLORS[player_index % len(_PLAYER_COLORS)]
    if is_offside_attacker:
        return _COLOR_KEY_DEFENDER
    if label == settings.ATTACKING_TEAM_LABEL:
        return _COLOR_ATTACKER
    return _COLOR_DEFENDER


def _point_color(
    player_index: int,
    label: str | None,
    labels_active: bool,
) -> tuple[int, int, int]:
    if not labels_active:
        return _PLAYER_COLORS[player_index % len(_PLAYER_COLORS)]
    if label == settings.ATTACKING_TEAM_LABEL:
        return _COLOR_ATTACKER
    return _COLOR_DEFENDER


def _draw_state_tag(
    canvas: np.ndarray,
    anchor: tuple[int, int],
    is_offside: bool,
    onside_color: tuple[int, int, int],
    *,
    emphasis: str = "default",
) -> None:
    tag = "OFF" if is_offside else "ON"
    background = _COLOR_OFFSIDE if is_offside else onside_color
    theme = render_theme_for_canvas(canvas)
    if emphasis == "frame_label":
        font_px = theme.font_px(28 if is_offside else 20)
        pad_x = theme.px(14 if is_offside else 9)
        pad_y = theme.px(9 if is_offside else 6)
        place_below = True
    elif emphasis == "large":
        font_px = theme.font_px(18 if is_offside else 16)
        pad_x = theme.px(10 if is_offside else 8)
        pad_y = theme.px(6 if is_offside else 5)
        place_below = False
    else:
        font_px = theme.font_px(15 if is_offside else 13)
        pad_x = theme.px(8 if is_offside else 6)
        pad_y = theme.px(5 if is_offside else 4)
        place_below = False
    text_width, text_height = measure_raster_text(tag, font_px=font_px, weight="bold")
    box_w = text_width + pad_x * 2
    box_h = text_height + pad_y * 2
    if place_below:
        x0 = anchor[0] - box_w // 2
        y0 = anchor[1]
    else:
        x0 = anchor[0]
        y0 = max(theme.px(8), anchor[1] - box_h)
    draw_panel(
        canvas,
        (x0, y0),
        (box_w, box_h),
        fill_color=background,
        alpha=0.98,
        border_color=None,
    )
    draw_raster_text(
        canvas,
        tag,
        (x0 + pad_x, y0 + pad_y - 1),
        font_px=font_px,
        color=PALETTE.white,
        weight="bold",
    )


def _label_for_player(
    labels: Sequence[str | None] | None,
    player_index: int,
) -> str | None:
    if labels is None or player_index >= len(labels):
        return None
    return labels[player_index]
