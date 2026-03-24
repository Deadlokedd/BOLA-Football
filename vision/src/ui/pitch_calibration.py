"""Manual pitch calibration helper UI."""

from __future__ import annotations

import logging
from typing import Sequence

import cv2
import numpy as np

from ..domain import settings
from ..domain.models import PitchPair
from .style import (
    COLOR_BG,
    COLOR_WHITE,
    draw_panel,
    draw_controls_bar,
    draw_status_box,
)

log = logging.getLogger(__name__)

_PITCH_PAD = 30
_MIN_CALIBRATION_POINTS = 4
_CONFIRMED_POINT_COLOR = (0, 255, 0)
_PENDING_POINT_COLOR = (0, 0, 255)


def _selection_color(
    point_id: int,
    confirmed_ids: set[int],
    current_click_id: int | None,
) -> tuple[int, int, int]:
    if point_id in confirmed_ids:
        return _CONFIRMED_POINT_COLOR
    if point_id == current_click_id:
        return _PENDING_POINT_COLOR
    return (180, 195, 205)


def draw_reference_pitch(
    selections: Sequence[PitchPair] | None = None,
    current_click_id: int | None = None,
) -> np.ndarray:
    """Draw the reference pitch with calibration point identifiers."""
    scale = 8
    canvas_width = int(settings.FIELD_LENGTH * scale) + 2 * _PITCH_PAD
    canvas_height = int(settings.FIELD_WIDTH * scale) + 2 * _PITCH_PAD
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
    cv2.rectangle(image, to_canvas(0, 54.16), to_canvas(16.5, 13.84), line_color, 2)
    cv2.rectangle(image, to_canvas(0, 43.16), to_canvas(5.5, 24.84), line_color, 2)
    cv2.ellipse(
        image,
        to_canvas(11, 34),
        (int(9.15 * scale), int(9.15 * scale)),
        0,
        -53,
        53,
        line_color,
        2,
    )
    cv2.rectangle(image, to_canvas(105, 54.16), to_canvas(88.5, 13.84), line_color, 2)
    cv2.rectangle(image, to_canvas(105, 43.16), to_canvas(99.5, 24.84), line_color, 2)
    cv2.ellipse(
        image,
        to_canvas(94, 34),
        (int(9.15 * scale), int(9.15 * scale)),
        0,
        127,
        233,
        line_color,
        2,
    )

    confirmed_ids = {selection.point_id for selection in selections or []}
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    font_thickness = 2

    for point_id, (x_value, y_value) in settings.PITCH_REFERENCE_POINTS.items():
        point = to_canvas(x_value, y_value)
        dot_color = _selection_color(point_id, confirmed_ids, current_click_id)

        cv2.circle(image, point, 6, COLOR_BG, -1, cv2.LINE_AA)
        cv2.circle(image, point, 6, dot_color, 1, cv2.LINE_AA)
        cv2.circle(image, point, 2, dot_color, -1, cv2.LINE_AA)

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

        pad = 3
        cv2.rectangle(
            image,
            (text_x - pad, text_y - text_height - pad),
            (text_x + text_width + pad, text_y + baseline + pad),
            (244, 244, 244),
            -1,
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
    """Launch the temporary helper UI to collect pitch calibration pairs."""
    window_name = "Pitch Calibration"
    image_height, image_width = image.shape[:2]

    reference = draw_reference_pitch()
    ref_height, ref_width = reference.shape[:2]
    resized_ref_width = int((image_height / ref_height) * ref_width)
    resized_reference = cv2.resize(reference, (resized_ref_width, image_height))

    selections: list[PitchPair] = []
    current_click: tuple[int, int] | None = None
    typed_id = ""

    def rebuild_reference() -> None:
        nonlocal resized_reference
        pending = int(typed_id) if typed_id.isdigit() and typed_id else None
        reference_image = draw_reference_pitch(selections=selections, current_click_id=pending)
        resized_reference = cv2.resize(reference_image, (resized_ref_width, image_height))

    def on_mouse(event: int, x_value: int, y_value: int, _flags: int, _param) -> None:
        nonlocal current_click, typed_id
        if x_value >= image_width:
            return

        if event == cv2.EVENT_LBUTTONDOWN and current_click is None:
            current_click = (x_value, y_value)
            typed_id = ""
            rebuild_reference()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        display = image.copy()

        for selection in selections:
            image_point = (int(selection.image_point[0]), int(selection.image_point[1]))
            cv2.circle(display, image_point, 3, _CONFIRMED_POINT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(display, image_point, 5, COLOR_WHITE, 1, cv2.LINE_AA)

        if current_click is not None:
            cv2.circle(display, current_click, 3, _PENDING_POINT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(display, current_click, 6, COLOR_WHITE, 1, cv2.LINE_AA)

        combined_display = np.hstack((display, resized_reference))
        _draw_calibration_overlay(
            combined_display,
            selections=selections,
            current_click=current_click,
            typed_id=typed_id,
            image_panel_width=image_width,
        )
        draw_controls_bar(
            combined_display,
            [
                ("ENTER", "confirm"),
                ("Z", "undo"),
                ("ESC", "cancel"),
            ],
        )
        cv2.imshow(window_name, combined_display)
        key = cv2.waitKey(33) & 0xFF

        if key == 27:
            log.warning("Pitch calibration aborted by the user.")
            cv2.destroyAllWindows()
            return None

        if key in (ord("z"), ord("u")):
            if current_click is not None:
                current_click = None
                typed_id = ""
            elif selections:
                selections.pop()
            rebuild_reference()
            continue

        if key < 128 and chr(key).isdigit() and current_click is not None:
            typed_id += chr(key)
            rebuild_reference()
            continue

        if key in (8, 127) and current_click is not None:
            typed_id = typed_id[:-1]
            rebuild_reference()
            continue

        if key in (13, 10) and current_click is None:
            if len(selections) >= _MIN_CALIBRATION_POINTS:
                break
            log.warning(
                "Missing points for calibration: selected %d, minimum required is %d.",
                len(selections),
                _MIN_CALIBRATION_POINTS,
            )
            continue

        if key in (13, 10) and typed_id.isdigit():
            point_id = int(typed_id)
            if point_id not in settings.PITCH_REFERENCE_POINTS:
                log.warning("Pitch point ID %d does not exist in the reference map.", point_id)
                typed_id = ""
                rebuild_reference()
                continue
            if any(selection.point_id == point_id for selection in selections):
                log.warning("Pitch point ID %d has already been selected.", point_id)
                typed_id = ""
                rebuild_reference()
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
            rebuild_reference()
            continue

    cv2.destroyAllWindows()
    return selections


def _draw_calibration_overlay(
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
