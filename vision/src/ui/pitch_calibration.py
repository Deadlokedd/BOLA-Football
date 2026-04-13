"""Manual pitch calibration helper UI."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from ..domain import settings
from ..domain.calibration import (
    calculate_homography,
    compute_reprojection_errors,
    reproject_pitch_points,
)
from ..domain.models import PitchPair, pitch_pairs_to_arrays
from .style import (
    COLOR_BG,
    COLOR_RED,
    COLOR_WHITE,
    draw_controls_bar,
    draw_panel,
    draw_status_box,
)

log = logging.getLogger(__name__)

_PITCH_PAD = 30
_PITCH_REFERENCE_SCALE = 8
_MIN_CALIBRATION_POINTS = 4
_CONFIRMED_POINT_COLOR = (0, 255, 0)
_PENDING_POINT_COLOR = (0, 140, 255)
_SELECTED_POINT_COLOR = COLOR_RED
_REPROJECTED_POINT_COLOR = (0, 0, 255)
_ERROR_LINE_COLOR = (160, 160, 160)
_WARNING_PANEL_COLOR = (0, 255, 255)
_WARNING_MEAN_REPROJECTION_ERROR_PX = 5.0


@dataclass(slots=True)
class _CalibrationReview:
    """Evaluation bundle shown after the manual calibration stage."""

    reprojected_points: dict[int, np.ndarray]
    mean_error_px: float
    max_error_px: float


def _selection_color(
    point_id: int,
    confirmed_ids: set[int],
    current_click_id: int | None,
    selected_point_id: int | None,
) -> tuple[int, int, int]:
    if point_id == selected_point_id:
        return _SELECTED_POINT_COLOR
    if point_id in confirmed_ids:
        return _CONFIRMED_POINT_COLOR
    if point_id == current_click_id:
        return _PENDING_POINT_COLOR
    return (180, 195, 205)


def pitch_reference_canvas_shape(
    *,
    scale: int = _PITCH_REFERENCE_SCALE,
    pad: int = _PITCH_PAD,
) -> tuple[int, int]:
    """Return the (height, width) of the rendered 2D pitch reference."""
    canvas_width = int(settings.FIELD_LENGTH * scale) + 2 * pad
    canvas_height = int(settings.FIELD_WIDTH * scale) + 2 * pad
    return canvas_height, canvas_width


def pitch_reference_positions(
    *,
    scale: int = _PITCH_REFERENCE_SCALE,
    pad: int = _PITCH_PAD,
) -> dict[int, tuple[int, int]]:
    """Return pixel positions for each canonical pitch reference point."""
    canvas_height, _canvas_width = pitch_reference_canvas_shape(scale=scale, pad=pad)
    return {
        point_id: (
            int(x_value * scale) + pad,
            canvas_height - pad - int(y_value * scale),
        )
        for point_id, (x_value, y_value) in settings.PITCH_REFERENCE_POINTS.items()
    }


def nearest_pitch_reference_point(
    x_value: float,
    y_value: float,
    *,
    max_distance: float = 18.0,
    scale: int = _PITCH_REFERENCE_SCALE,
    pad: int = _PITCH_PAD,
) -> int | None:
    """Return the nearest pitch point inside the given pixel threshold."""
    best_id = None
    best_dist = max_distance
    for point_id, point_xy in pitch_reference_positions(scale=scale, pad=pad).items():
        distance = float(np.hypot(point_xy[0] - x_value, point_xy[1] - y_value))
        if distance < best_dist:
            best_dist = distance
            best_id = point_id
    return best_id


def draw_reference_pitch(
    selections: Sequence[PitchPair] | None = None,
    current_click_id: int | None = None,
    selected_point_id: int | None = None,
    hovered_point_id: int | None = None,
) -> np.ndarray:
    """Draw the reference pitch with calibration point identifiers."""
    scale = _PITCH_REFERENCE_SCALE
    canvas_height, canvas_width = pitch_reference_canvas_shape(scale=scale, pad=_PITCH_PAD)
    image = np.full((canvas_height, canvas_width, 3), 244, dtype=np.uint8)
    line_color = (0, 0, 0)

    def to_canvas(x_value: float, y_value: float) -> tuple[int, int]:
        return (
            int(x_value * scale) + _PITCH_PAD,
            canvas_height - _PITCH_PAD - int(y_value * scale),
        )

    cv2.rectangle(
        image,
        to_canvas(0, settings.FIELD_WIDTH),
        to_canvas(settings.FIELD_LENGTH, 0),
        line_color,
        2,
    )
    cv2.line(
        image,
        to_canvas(settings.FIELD_LENGTH / 2, settings.FIELD_WIDTH),
        to_canvas(settings.FIELD_LENGTH / 2, 0),
        line_color,
        2,
    )
    cv2.circle(
        image,
        to_canvas(settings.FIELD_LENGTH / 2, settings.FIELD_WIDTH / 2),
        int(settings.CENTER_CIRCLE_RADIUS * scale),
        line_color,
        2,
    )
    penalty_y0 = settings.penalty_area_y0()
    goal_y0 = settings.goal_area_y0()
    center_y = settings.field_center_y()
    penalty_arc_angle = settings.penalty_arc_half_angle_deg()

    cv2.rectangle(
        image,
        to_canvas(0, penalty_y0 + settings.PENALTY_AREA_WIDTH),
        to_canvas(settings.PENALTY_AREA_LENGTH, penalty_y0),
        line_color,
        2,
    )
    cv2.rectangle(
        image,
        to_canvas(0, goal_y0 + settings.GOAL_AREA_WIDTH),
        to_canvas(settings.GOAL_AREA_LENGTH, goal_y0),
        line_color,
        2,
    )
    cv2.ellipse(
        image,
        to_canvas(settings.PENALTY_SPOT_DISTANCE, center_y),
        (
            int(settings.CENTER_CIRCLE_RADIUS * scale),
            int(settings.CENTER_CIRCLE_RADIUS * scale),
        ),
        0,
        -penalty_arc_angle,
        penalty_arc_angle,
        line_color,
        2,
    )
    cv2.rectangle(
        image,
        to_canvas(settings.FIELD_LENGTH, penalty_y0 + settings.PENALTY_AREA_WIDTH),
        to_canvas(settings.FIELD_LENGTH - settings.PENALTY_AREA_LENGTH, penalty_y0),
        line_color,
        2,
    )
    cv2.rectangle(
        image,
        to_canvas(settings.FIELD_LENGTH, goal_y0 + settings.GOAL_AREA_WIDTH),
        to_canvas(settings.FIELD_LENGTH - settings.GOAL_AREA_LENGTH, goal_y0),
        line_color,
        2,
    )
    cv2.ellipse(
        image,
        to_canvas(settings.FIELD_LENGTH - settings.PENALTY_SPOT_DISTANCE, center_y),
        (
            int(settings.CENTER_CIRCLE_RADIUS * scale),
            int(settings.CENTER_CIRCLE_RADIUS * scale),
        ),
        0,
        180 - penalty_arc_angle,
        180 + penalty_arc_angle,
        line_color,
        2,
    )

    confirmed_ids = {selection.point_id for selection in selections or []}
    reference_positions = pitch_reference_positions(scale=scale, pad=_PITCH_PAD)
    font = cv2.FONT_HERSHEY_SIMPLEX
    base_font_scale = 0.62
    base_font_thickness = 2

    for point_id, point in reference_positions.items():
        dot_color = _selection_color(
            point_id,
            confirmed_ids,
            current_click_id,
            selected_point_id,
        )

        if hovered_point_id == point_id:
            outer_radius = 12
            inner_radius = 6
            font_scale = 0.67
            font_thickness = 2
        elif selected_point_id == point_id:
            outer_radius = 11
            inner_radius = 5
            font_scale = 0.78
            font_thickness = 3
        else:
            outer_radius = 7
            inner_radius = 3
            font_scale = base_font_scale
            font_thickness = base_font_thickness
        cv2.circle(image, point, outer_radius, COLOR_BG, -1, cv2.LINE_AA)
        cv2.circle(image, point, outer_radius, dot_color, 2 if selected_point_id == point_id else 1, cv2.LINE_AA)
        cv2.circle(image, point, inner_radius, dot_color, -1, cv2.LINE_AA)

        label = str(point_id)
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            font_thickness,
        )
        gap = 10
        if point[0] < canvas_width / 2:
            text_x = point[0] - gap - text_width
        else:
            text_x = point[0] + gap

        if point[1] < canvas_height / 2:
            text_y = point[1] - gap
        else:
            text_y = point[1] + text_height + gap

        text_x = max(_PITCH_PAD // 2, min(text_x, canvas_width - text_width - _PITCH_PAD // 2))
        text_y = max(
            text_height + _PITCH_PAD // 2,
            min(text_y, canvas_height - baseline - _PITCH_PAD // 2),
        )

        cv2.putText(
            image,
            label,
            (text_x, text_y),
            font,
            font_scale,
            dot_color,
            font_thickness,
            cv2.LINE_AA,
        )

    return image


def run_pitch_calibration(image: np.ndarray) -> list[PitchPair] | None:
    """Launch the temporary helper UI to collect and review pitch calibration pairs."""
    window_name = "Pitch Calibration"
    image_height, image_width = image.shape[:2]

    selections: list[PitchPair] = []
    current_click: tuple[int, int] | None = None
    typed_id = ""
    stage = "editing"
    review: _CalibrationReview | None = None

    def build_reference() -> np.ndarray:
        pending = int(typed_id) if typed_id.isdigit() and typed_id else None
        reference = draw_reference_pitch(
            selections=selections,
            current_click_id=pending,
        )
        ref_height, ref_width = reference.shape[:2]
        resized_ref_width = int((image_height / ref_height) * ref_width)
        return cv2.resize(reference, (resized_ref_width, image_height))

    def on_mouse(event: int, x_value: int, y_value: int, _flags: int, _param) -> None:
        nonlocal current_click, typed_id
        if stage != "editing" or x_value >= image_width:
            return

        if event == cv2.EVENT_LBUTTONDOWN and current_click is None:
            current_click = (x_value, y_value)
            typed_id = ""

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(image_width + 900, 1800), min(image_height, 960))
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        if stage == "editing":
            reference = build_reference()
            combined_display = np.hstack(
                (
                    _draw_edit_image(image, selections, current_click),
                    reference,
                )
            )
            _draw_edit_overlay(
                combined_display,
                selections=selections,
                current_click=current_click,
                typed_id=typed_id,
                image_panel_width=image_width,
            )
            draw_controls_bar(
                combined_display,
                [
                    ("ENTER", "evaluate"),
                    ("Z", "undo"),
                    ("ESC", "cancel"),
                ],
            )
            cv2.imshow(window_name, combined_display)
            key = cv2.waitKey(33) & 0xFF

            if key == 27:
                log.warning("Pitch calibration aborted by the user.")
                cv2.destroyWindow(window_name)
                return None

            if key in (ord("z"), ord("u")):
                if current_click is not None:
                    current_click = None
                    typed_id = ""
                elif selections:
                    selections.pop()
                continue

            if key < 128 and chr(key).isdigit() and current_click is not None:
                typed_id += chr(key)
                continue

            if key in (8, 127) and current_click is not None:
                typed_id = typed_id[:-1]
                continue

            if key in (13, 10) and current_click is None:
                if len(selections) < _MIN_CALIBRATION_POINTS:
                    log.warning(
                        "Missing points for calibration: selected %d, minimum required is %d.",
                        len(selections),
                        _MIN_CALIBRATION_POINTS,
                    )
                    continue
                try:
                    review = _build_calibration_review(selections)
                except RuntimeError as exc:
                    log.warning("%s", exc)
                    continue
                if review.mean_error_px <= _WARNING_MEAN_REPROJECTION_ERROR_PX:
                    log.info(
                        "Calibration accepted (mean %.1fpx, max %.1fpx).",
                        review.mean_error_px,
                        review.max_error_px,
                    )
                    cv2.destroyWindow(window_name)
                    return list(selections)
                stage = "review"
                continue

            if key in (13, 10) and typed_id.isdigit():
                point_id = int(typed_id)
                if point_id not in settings.PITCH_REFERENCE_POINTS:
                    log.warning("Pitch point ID %d does not exist in the reference map.", point_id)
                    typed_id = ""
                    continue
                if any(selection.point_id == point_id for selection in selections):
                    log.warning("Pitch point ID %d has already been selected.", point_id)
                    typed_id = ""
                    continue

                selections.append(
                    PitchPair(
                        point_id=point_id,
                        image_point=(float(current_click[0]), float(current_click[1])),
                        pitch_point=settings.PITCH_REFERENCE_POINTS[point_id],
                    )
                )
                current_click = None
                typed_id = ""
                continue

            continue

        assert review is not None
        reference = build_reference()
        combined_display = np.hstack(
            (
                _draw_review_image(image, selections, review),
                reference,
            )
        )
        _draw_review_overlay(
            combined_display,
            review=review,
            image_panel_width=image_width,
        )
        draw_controls_bar(
            combined_display,
            [
                ("Y", "continue"),
                ("N", "redo all"),
                ("ESC", "cancel"),
            ],
        )
        cv2.imshow(window_name, combined_display)
        key = cv2.waitKey(33) & 0xFF

        if key == 27:
            log.warning("Pitch calibration aborted by the user.")
            cv2.destroyWindow(window_name)
            return None

        if key in (ord("y"), ord("Y")):
            cv2.destroyWindow(window_name)
            return list(selections)

        if key in (ord("n"), ord("N")):
            log.info(
                "Reprojection mean %.1fpx exceeded the warning threshold; restarting calibration.",
                review.mean_error_px,
            )
            selections.clear()
            current_click = None
            typed_id = ""
            review = None
            stage = "editing"


def _draw_edit_image(
    image: np.ndarray,
    selections: Sequence[PitchPair],
    current_click: tuple[int, int] | None,
) -> np.ndarray:
    canvas = image.copy()
    for selection in selections:
        image_point = (int(selection.image_point[0]), int(selection.image_point[1]))
        cv2.circle(canvas, image_point, 2, _CONFIRMED_POINT_COLOR, -1, cv2.LINE_AA)
        cv2.circle(canvas, image_point, 3, COLOR_WHITE, 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(selection.point_id),
            (image_point[0] + 8, image_point[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            _CONFIRMED_POINT_COLOR,
            1,
            cv2.LINE_AA,
        )

    if current_click is not None:
        cv2.circle(canvas, current_click, 2, _PENDING_POINT_COLOR, -1, cv2.LINE_AA)
        cv2.circle(canvas, current_click, 3, COLOR_WHITE, 1, cv2.LINE_AA)
    return canvas


def _draw_review_image(
    image: np.ndarray,
    selections: Sequence[PitchPair],
    review: _CalibrationReview,
) -> np.ndarray:
    canvas = image.copy()

    for selection in selections:
        point_id = selection.point_id
        clicked = (
            int(round(selection.image_point[0])),
            int(round(selection.image_point[1])),
        )
        reprojected = review.reprojected_points[point_id]
        reprojected_xy = (
            int(round(float(reprojected[0]))),
            int(round(float(reprojected[1]))),
        )
        cv2.line(canvas, clicked, reprojected_xy, _ERROR_LINE_COLOR, 1, cv2.LINE_AA)
        cv2.circle(canvas, clicked, 2, _CONFIRMED_POINT_COLOR, -1, cv2.LINE_AA)
        cv2.circle(canvas, clicked, 3, COLOR_WHITE, 1, cv2.LINE_AA)
        _draw_cross(canvas, reprojected_xy, _REPROJECTED_POINT_COLOR, size=5)
        cv2.putText(
            canvas,
            str(point_id),
            (clicked[0] + 8, clicked[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            _CONFIRMED_POINT_COLOR,
            1,
            cv2.LINE_AA,
        )

    return canvas


def _build_calibration_review(
    selections: Sequence[PitchPair],
) -> _CalibrationReview:
    image_points, pitch_points = pitch_pairs_to_arrays(selections)
    homography = calculate_homography(image_points, pitch_points)
    errors = compute_reprojection_errors(homography, image_points, pitch_points)
    reprojected = reproject_pitch_points(homography, pitch_points)

    reprojected_points = {
        selection.point_id: point.astype(np.float32)
        for selection, point in zip(selections, reprojected, strict=False)
    }
    return _CalibrationReview(
        reprojected_points=reprojected_points,
        mean_error_px=float(np.mean(errors)) if len(errors) else 0.0,
        max_error_px=float(np.max(errors)) if len(errors) else 0.0,
    )


def _draw_edit_overlay(
    canvas: np.ndarray,
    selections: Sequence[PitchPair],
    current_click: tuple[int, int] | None,
    typed_id: str,
    image_panel_width: int,
) -> None:
    status = f"{len(selections)}/{_MIN_CALIBRATION_POINTS} points"
    draw_status_box(canvas, status, origin=(16, 16))
    if current_click is not None:
        _draw_pending_id_badge(
            canvas,
            current_click,
            typed_id or "_",
            image_panel_width=image_panel_width,
        )


def _draw_review_overlay(
    canvas: np.ndarray,
    review: _CalibrationReview,
    image_panel_width: int,
) -> None:
    status = (
        f"mean {review.mean_error_px:.1f}px | "
        f"max {review.max_error_px:.1f}px | "
        f"pairs {len(review.reprojected_points)}"
    )
    draw_status_box(canvas, status, origin=(16, 16))

    lines = [
        "Potential calibration issue",
        f"Mean error exceeds {_WARNING_MEAN_REPROJECTION_ERROR_PX:.0f}px.",
        "Press Y to continue or N to restart.",
    ]

    panel_width = 360
    panel_height = 18 + 24 * len(lines)
    panel_x = max(16, (image_panel_width - panel_width) // 2)
    panel_y = max(24, (canvas.shape[0] - panel_height) // 2)
    draw_panel(
        canvas,
        (panel_x, panel_y),
        (panel_width, panel_height),
        fill_color=(0, 0, 0),
        alpha=0.6,
        border_color=_WARNING_PANEL_COLOR,
    )
    for index, line in enumerate(lines):
        color = _WARNING_PANEL_COLOR if index < 2 else COLOR_WHITE
        cv2.putText(
            canvas,
            line,
            (panel_x + 10, panel_y + 22 + index * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def _draw_pending_id_badge(
    canvas: np.ndarray,
    anchor: tuple[int, int],
    text: str,
    image_panel_width: int,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.54
    thickness = 1
    text_size, baseline = cv2.getTextSize(text, font, font_scale, thickness)
    width = text_size[0] + 16
    height = text_size[1] + baseline + 12

    prefer_right = anchor[0] < image_panel_width / 2
    right_x0 = anchor[0] + 14
    left_x0 = anchor[0] - width - 14
    if prefer_right and right_x0 + width <= image_panel_width - 8:
        x0 = right_x0
    elif left_x0 >= 8:
        x0 = left_x0
    else:
        x0 = max(8, min(right_x0, image_panel_width - width - 8))

    y0 = anchor[1] - height // 2
    y0 = max(8, min(y0, canvas.shape[0] - height - 8))

    draw_panel(
        canvas,
        (x0, y0),
        (width, height),
        fill_color=(0, 0, 0),
        alpha=0.55,
        border_color=None,
    )
    cv2.putText(
        canvas,
        text,
        (x0 + 8, y0 + height - 8 - baseline),
        font,
        font_scale,
        _PENDING_POINT_COLOR,
        thickness,
        cv2.LINE_AA,
    )


def _draw_cross(
    canvas: np.ndarray,
    center: tuple[int, int],
    color: tuple[int, int, int],
    size: int,
) -> None:
    cv2.line(
        canvas,
        (center[0] - size, center[1] - size),
        (center[0] + size, center[1] + size),
        color,
        1,
        cv2.LINE_AA,
    )
    cv2.line(
        canvas,
        (center[0] - size, center[1] + size),
        (center[0] + size, center[1] - size),
        color,
        1,
        cv2.LINE_AA,
    )
