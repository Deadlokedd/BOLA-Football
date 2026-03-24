"""Shared visual helpers for temporary OpenCV UIs."""

from __future__ import annotations

import cv2
import numpy as np

COLOR_BG = (24, 31, 37)
COLOR_PANEL = (39, 49, 58)
COLOR_PANEL_ALT = (46, 59, 69)
COLOR_BORDER = (86, 102, 115)
COLOR_TEXT = (236, 241, 245)
COLOR_TEXT_MUTED = (176, 188, 197)
COLOR_ACCENT = (84, 170, 118)
COLOR_WARNING = (0, 191, 255)
COLOR_DANGER = (56, 88, 214)
COLOR_WHITE = (255, 255, 255)
COLOR_GRASS_DARK = (49, 106, 68)
COLOR_GRASS_LIGHT = (61, 126, 80)

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_panel(
    canvas: np.ndarray,
    top_left: tuple[int, int],
    size: tuple[int, int],
    fill_color: tuple[int, int, int],
    alpha: float = 0.92,
    border_color: tuple[int, int, int] | None = COLOR_BORDER,
) -> None:
    """Draw a semi-transparent rectangular panel."""
    x0, y0 = top_left
    width, height = size
    x1 = max(x0 + width, x0 + 1)
    y1 = max(y0 + height, y0 + 1)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), fill_color, -1)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)
    if border_color is not None:
        cv2.rectangle(canvas, (x0, y0), (x1, y1), border_color, 1, cv2.LINE_AA)


def draw_badge(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    fill_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = COLOR_WHITE,
    scale: float = 0.48,
    padding: tuple[int, int] = (8, 6),
) -> tuple[int, int, int, int]:
    """Draw a compact badge and return its bounding box."""
    text_size, baseline = cv2.getTextSize(text, FONT, scale, 1)
    width = text_size[0] + padding[0] * 2
    height = text_size[1] + padding[1] * 2 + baseline
    x0, y0 = origin
    draw_panel(canvas, (x0, y0), (width, height), fill_color, alpha=0.98, border_color=None)
    text_x = x0 + padding[0]
    text_y = y0 + padding[1] + text_size[1]
    cv2.putText(canvas, text, (text_x, text_y), FONT, scale, text_color, 1, cv2.LINE_AA)
    return x0, y0, width, height


def draw_status_box(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int] = (16, 16),
    fill_color: tuple[int, int, int] = (0, 0, 0),
    text_color: tuple[int, int, int] = COLOR_WHITE,
    scale: float = 0.5,
) -> tuple[int, int, int, int]:
    """Draw a minimal status box in the corner."""
    return draw_badge(
        canvas,
        text=text,
        origin=origin,
        fill_color=fill_color,
        text_color=text_color,
        scale=scale,
        padding=(10, 6),
    )


def draw_keycap(
    canvas: np.ndarray,
    label: str,
    origin: tuple[int, int],
    fill_color: tuple[int, int, int] = (0, 0, 0),
    text_color: tuple[int, int, int] = COLOR_WHITE,
    scale: float = 0.5,
) -> tuple[int, int]:
    """Draw a keyboard-like keycap and return its size."""
    text_size, baseline = cv2.getTextSize(label, FONT, scale, 1)
    width = text_size[0] + 18
    height = text_size[1] + baseline + 12
    x0, y0 = origin
    draw_panel(canvas, (x0, y0), (width, height), fill_color, alpha=0.98)
    cv2.putText(
        canvas,
        label,
        (x0 + 9, y0 + height - 8 - baseline),
        FONT,
        scale,
        text_color,
        1,
        cv2.LINE_AA,
    )
    return width, height


def draw_controls_bar(
    canvas: np.ndarray,
    controls: list[tuple[str, str]],
    bottom_margin: int = 16,
    key_fill: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Draw a shared minimal control bar aligned at the bottom-left."""
    key_scale = 0.46
    label_scale = 0.44
    gap = 14

    item_widths: list[int] = []
    for key, label in controls:
        key_size, key_baseline = cv2.getTextSize(key, FONT, key_scale, 1)
        label_size, _ = cv2.getTextSize(label, FONT, label_scale, 1)
        key_width = key_size[0] + 18
        key_height = key_size[1] + key_baseline + 12
        item_widths.append(key_width + 10 + label_size[0] + gap)

    total_width = sum(item_widths) - gap if item_widths else 0
    if total_width <= 0:
        return

    x_cursor = 16
    y_cursor = canvas.shape[0] - 36 - bottom_margin
    for key, label in controls:
        key_width, key_height = draw_keycap(
            canvas,
            key,
            (x_cursor, y_cursor),
            fill_color=key_fill,
            text_color=COLOR_WHITE,
            scale=key_scale,
        )
        cv2.putText(
            canvas,
            label,
            (x_cursor + key_width + 10, y_cursor + key_height - 10),
            FONT,
            label_scale,
            COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )
        x_cursor += key_width + 10 + cv2.getTextSize(label, FONT, label_scale, 1)[0][0] + gap


def draw_progress_bar(
    canvas: np.ndarray,
    origin: tuple[int, int],
    size: tuple[int, int],
    progress: float,
    fill_color: tuple[int, int, int] = COLOR_ACCENT,
    track_color: tuple[int, int, int] = COLOR_PANEL_ALT,
) -> None:
    """Draw a compact progress bar."""
    x0, y0 = origin
    width, height = size
    progress = max(0.0, min(1.0, progress))
    draw_panel(canvas, (x0, y0), (width, height), track_color, alpha=0.98, border_color=None)
    filled_width = max(2, int(round(width * progress))) if progress > 0 else 0
    if filled_width:
        overlay = canvas.copy()
        cv2.rectangle(
            overlay,
            (x0, y0),
            (x0 + filled_width, y0 + height),
            fill_color,
            -1,
        )
        cv2.addWeighted(overlay, 0.98, canvas, 0.02, 0, dst=canvas)


def draw_section_title(
    canvas: np.ndarray,
    title: str,
    subtitle: str,
    origin: tuple[int, int],
    title_scale: float = 0.82,
    subtitle_scale: float = 0.48,
) -> None:
    """Draw a title + subtitle block."""
    x0, y0 = origin
    cv2.putText(canvas, title, (x0, y0), FONT, title_scale, COLOR_TEXT, 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        subtitle,
        (x0, y0 + 28),
        FONT,
        subtitle_scale,
        COLOR_TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )


def draw_grass_background(canvas: np.ndarray) -> None:
    """Fill a canvas with a subtle football-pitch background."""
    height, width = canvas.shape[:2]
    stripe_h = max(28, height // 14)
    for index, y0 in enumerate(range(0, height, stripe_h)):
        color = COLOR_GRASS_LIGHT if index % 2 == 0 else COLOR_GRASS_DARK
        cv2.rectangle(
            canvas,
            (0, y0),
            (width, min(y0 + stripe_h, height)),
            color,
            -1,
        )


def create_panel_canvas(width: int, height: int, color: tuple[int, int, int] = COLOR_BG) -> np.ndarray:
    """Create a flat-color panel canvas."""
    return np.full((height, width, 3), color, dtype=np.uint8)


def stack_with_margin(
    left: np.ndarray,
    right: np.ndarray,
    gap: int = 18,
    background: tuple[int, int, int] = COLOR_BG,
) -> np.ndarray:
    """Stack two panels horizontally with a custom gap."""
    height = max(left.shape[0], right.shape[0])
    width = left.shape[1] + right.shape[1] + gap
    canvas = create_panel_canvas(width, height, background)
    canvas[: left.shape[0], : left.shape[1]] = left
    canvas[: right.shape[0], left.shape[1] + gap : left.shape[1] + gap + right.shape[1]] = right
    return canvas
