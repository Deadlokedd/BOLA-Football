"""Rendering functions for the annotated frame and bird's-eye pitch view."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from ..domain import settings
from ..domain.models import OffsideDecision, PlayerProjection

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

_COLOR_ATTACKER = (220, 180, 0)
_COLOR_DEFENDER = (180, 0, 180)
_COLOR_KEY_DEFENDER = (0, 215, 255)
_COLOR_OFFSIDE = (0, 0, 220)
_COLOR_ONSIDE = (80, 230, 0)


def draw_frame(
    image: np.ndarray,
    players: Sequence[PlayerProjection],
    homography: np.ndarray,
    labels: Sequence[str | None] | None = None,
    offside_decision: OffsideDecision | None = None,
    attack_direction: int = 1,
) -> np.ndarray:
    """Render the annotated camera frame."""
    inverse_homography = np.linalg.inv(homography)
    canvas = image.copy()

    labels_active = labels is not None and offside_decision is not None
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
            cv2.polylines(canvas, [points], False, _COLOR_OFFSIDE, 2, cv2.LINE_AA)

    for player in players:
        label = _label_for_player(labels, player.index)
        if labels_active and label not in (
            settings.ATTACKING_TEAM_LABEL,
            settings.DEFENDING_TEAM_LABEL,
        ):
            continue

        is_key_defender = labels_active and player.index == key_defender_index
        color = _player_color(player.index, label, is_key_defender, labels_active)

        center_pitch = _player_pitch_center(player)
        if not _in_pitch(center_pitch):
            continue

        center_img = _pitch_to_image(inverse_homography, center_pitch)
        if center_img is None or not _in_image(center_img, image):
            continue

        radius_m = _player_pitch_radius(player, center_pitch, margin_m=0.4)
        ring_points = _project_circle_on_frame(inverse_homography, center_pitch, radius_m)
        if ring_points is not None:
            thickness = 4 if is_key_defender else 2
            cv2.polylines(canvas, [ring_points], True, color, thickness, cv2.LINE_AA)
            if is_key_defender:
                cv2.polylines(
                    canvas,
                    [ring_points],
                    True,
                    _COLOR_KEY_DEFENDER,
                    thickness,
                    cv2.LINE_AA,
                )

        max_pitch_xy = player.projected_keypoints[
            player.leading_projected_keypoint_name(effective_attack_direction)
        ]
        if not _in_pitch(max_pitch_xy):
            continue

        max_px = _pitch_to_image(inverse_homography, max_pitch_xy)
        if max_px is None or not _in_image(max_px, image):
            continue

        cv2.circle(canvas, max_px, 5, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, max_px, 5, (0, 0, 0), 1, cv2.LINE_AA)

        if labels_active and label == settings.ATTACKING_TEAM_LABEL:
            attacker_state = attackers.get(player.index)
            if attacker_state is not None:
                _draw_state_tag(
                    canvas,
                    max_px,
                    attacker_state.is_offside,
                    onside_color=(20, 150, 20),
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
) -> np.ndarray:
    """Render the bird's-eye pitch view."""
    canvas_width = int(round(pitch_length * pixels_per_metre)) + 2 * margin
    canvas_height = int(round(pitch_width * pixels_per_metre)) + 2 * margin
    canvas = np.full((canvas_height, canvas_width, 3), 255, dtype=np.uint8)

    _draw_pitch_lines(canvas, pixels_per_metre, margin, canvas_height)

    labels_active = labels is not None and offside_decision is not None
    key_defender_index = (
        offside_decision.last_defender_index if offside_decision is not None else -1
    )
    attackers = offside_decision.attackers if offside_decision is not None else {}
    offside_x = offside_decision.offside_x if offside_decision is not None else None
    effective_attack_direction = (
        offside_decision.attack_direction if offside_decision is not None else attack_direction
    )

    if offside_x is not None:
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
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "OFFSIDE",
            (col_line + 4, margin + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            _COLOR_OFFSIDE,
            1,
            cv2.LINE_AA,
        )

    for player in players:
        label = _label_for_player(labels, player.index)
        if labels_active and label not in (
            settings.ATTACKING_TEAM_LABEL,
            settings.DEFENDING_TEAM_LABEL,
        ):
            continue

        is_key_defender = labels_active and player.index == key_defender_index
        color = _player_color(player.index, label, is_key_defender, labels_active)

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
        radius = 7 if is_key_defender else 5
        cv2.circle(canvas, (col, row), radius, color, -1)
        cv2.circle(canvas, (col, row), radius, (0, 0, 0), 1)
        if is_key_defender:
            cv2.circle(canvas, (col, row), radius + 4, _COLOR_KEY_DEFENDER, 1)

        if labels_active and label == settings.ATTACKING_TEAM_LABEL:
            attacker_state = attackers.get(player.index)
            if attacker_state is not None:
                tag = "OFF" if attacker_state.is_offside else "ON"
                tag_color = _COLOR_OFFSIDE if attacker_state.is_offside else _COLOR_ONSIDE
                cv2.putText(
                    canvas,
                    tag,
                    (col + 9, row - 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.36,
                    tag_color,
                    1,
                    cv2.LINE_AA,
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


def _player_pitch_center(player: PlayerProjection) -> tuple[float, float]:
    xs = [float(point[0]) for point in player.projected_keypoints.values()]
    ys = [float(point[1]) for point in player.projected_keypoints.values()]
    return float(np.mean(xs)), float(np.mean(ys))


def _player_pitch_radius(
    player: PlayerProjection,
    center: tuple[float, float],
    margin_m: float,
) -> float:
    center_x, center_y = center
    distances = [
        np.hypot(float(point[0]) - center_x, float(point[1]) - center_y)
        for point in player.projected_keypoints.values()
    ]
    return max(distances) + margin_m if distances else 0.5 + margin_m


def _project_circle_on_frame(
    inverse_homography: np.ndarray,
    center_pitch: tuple[float, float],
    radius_m: float,
    n_points: int = 36,
) -> np.ndarray | None:
    center_x, center_y = center_pitch
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    image_points = []
    for angle in angles:
        point = _pitch_to_image(
            inverse_homography,
            (
                center_x + radius_m * np.cos(angle),
                center_y + radius_m * np.sin(angle),
            ),
        )
        if point is not None:
            image_points.append(point)

    if len(image_points) < 3:
        return None

    return np.array(image_points, dtype=np.int32).reshape(-1, 1, 2)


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
    cv2.circle(canvas, left_spot, 4, black, -1)
    cv2.circle(canvas, right_spot, 4, black, -1)
    cv2.ellipse(canvas, left_spot, (radius_px, radius_px), 0, -53, 53, black, line_width)
    cv2.ellipse(canvas, right_spot, (radius_px, radius_px), 0, 127, 233, black, line_width)


def _player_color(
    player_index: int,
    label: str | None,
    is_key_defender: bool,
    labels_active: bool,
) -> tuple[int, int, int]:
    if not labels_active:
        return _PLAYER_COLORS[player_index % len(_PLAYER_COLORS)]
    if is_key_defender:
        return _COLOR_KEY_DEFENDER
    if label == settings.ATTACKING_TEAM_LABEL:
        return _COLOR_ATTACKER
    return _COLOR_DEFENDER


def _draw_state_tag(
    canvas: np.ndarray,
    anchor: tuple[int, int],
    is_offside: bool,
    onside_color: tuple[int, int, int],
) -> None:
    tag = "OFF" if is_offside else "ON"
    background = (30, 30, 200) if is_offside else onside_color
    (text_width, text_height), _ = cv2.getTextSize(
        tag,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        2,
    )
    text_x, text_y = anchor[0] + 7, anchor[1] - 5
    cv2.rectangle(
        canvas,
        (text_x - 2, text_y - text_height - 4),
        (text_x + text_width + 2, text_y + 4),
        background,
        -1,
    )
    cv2.putText(
        canvas,
        tag,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _label_for_player(
    labels: Sequence[str | None] | None,
    player_index: int,
) -> str | None:
    if labels is None or player_index >= len(labels):
        return None
    return labels[player_index]
