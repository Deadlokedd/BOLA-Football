"""Shared visual system for interactive UIs and raster overlays."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _rgb_to_bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return rgb[2], rgb[1], rgb[0]


def _bgr_to_rgb(bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    return bgr[2], bgr[1], bgr[0]


def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    red, green, blue = _bgr_to_rgb(bgr)
    return f"#{red:02x}{green:02x}{blue:02x}"


@dataclass(frozen=True)
class UiPalette:
    """Semantic editorial palette shared by Qt and raster overlays."""

    background: tuple[int, int, int] = _rgb_to_bgr((245, 243, 238))
    surface: tuple[int, int, int] = _rgb_to_bgr((255, 253, 249))
    surface_alt: tuple[int, int, int] = _rgb_to_bgr((236, 232, 226))
    border: tuple[int, int, int] = _rgb_to_bgr((200, 194, 185))
    text: tuple[int, int, int] = _rgb_to_bgr((35, 34, 32))
    text_muted: tuple[int, int, int] = _rgb_to_bgr((104, 99, 92))
    white: tuple[int, int, int] = (255, 255, 255)
    shadow: tuple[int, int, int] = _rgb_to_bgr((117, 111, 101))
    accent_red: tuple[int, int, int] = _rgb_to_bgr((196, 55, 45))
    accent_red_soft: tuple[int, int, int] = _rgb_to_bgr((247, 218, 214))
    accent_blue: tuple[int, int, int] = _rgb_to_bgr((47, 92, 181))
    accent_blue_soft: tuple[int, int, int] = _rgb_to_bgr((217, 229, 248))
    accent_green: tuple[int, int, int] = _rgb_to_bgr((71, 140, 95))
    accent_green_soft: tuple[int, int, int] = _rgb_to_bgr((220, 236, 226))
    accent_yellow: tuple[int, int, int] = _rgb_to_bgr((223, 173, 59))
    accent_warning: tuple[int, int, int] = _rgb_to_bgr((204, 134, 34))


@dataclass(frozen=True)
class UiMetrics:
    """Base spacing and sizing tokens."""

    panel_radius: int = 0
    chip_radius: int = 0
    badge_radius: int = 0
    border_width: int = 1
    spacing_xs: int = 4
    spacing_sm: int = 8
    spacing_md: int = 12
    spacing_lg: int = 18
    spacing_xl: int = 24
    stepper_height: int = 78
    sidebar_width: int = 420
    control_bar_height: int = 56


@dataclass(frozen=True)
class UiTypography:
    """Typography roles shared by Qt and Pillow raster rendering."""

    family_name: str = "Inter"
    title_px: int = 24
    subtitle_px: int = 16
    body_px: int = 14
    small_px: int = 12
    badge_px: int = 12
    keycap_px: int = 12


@dataclass(frozen=True)
class RenderTheme:
    """Canvas-aware rendering theme."""

    scale: float = 1.0
    palette: UiPalette = field(default_factory=UiPalette)
    metrics: UiMetrics = field(default_factory=UiMetrics)
    typography: UiTypography = field(default_factory=UiTypography)

    def px(self, value: int) -> int:
        return max(1, int(round(value * self.scale)))

    def font_px(self, value: int) -> int:
        return max(11, int(round(value * self.scale)))


PALETTE = UiPalette()
METRICS = UiMetrics()
TYPOGRAPHY = UiTypography()

COLOR_BG = PALETTE.surface
COLOR_BORDER = PALETTE.border
COLOR_WHITE = PALETTE.white
COLOR_TEXT = PALETTE.text
COLOR_MUTED = PALETTE.text_muted
COLOR_SURFACE_ALT = PALETTE.surface_alt
COLOR_RED = PALETTE.accent_red
COLOR_RED_SOFT = PALETTE.accent_red_soft
COLOR_BLUE = PALETTE.accent_blue
COLOR_BLUE_SOFT = PALETTE.accent_blue_soft
COLOR_GREEN = PALETTE.accent_green

FONT = cv2.FONT_HERSHEY_SIMPLEX


def render_theme_for_shape(shape: Sequence[int]) -> RenderTheme:
    """Resolve a theme whose sizes scale with the canvas, not its contents."""
    height = int(shape[0])
    width = int(shape[1])
    min_side = max(1, min(height, width))
    scale = max(1.0, min_side / 900.0)
    return RenderTheme(scale=scale)


def render_theme_for_canvas(canvas: np.ndarray) -> RenderTheme:
    return render_theme_for_shape(canvas.shape[:2])


def qt_stylesheet(theme: RenderTheme | None = None) -> str:
    """Return the shared Qt stylesheet for the editorial wizard."""
    theme = theme or RenderTheme()
    palette = theme.palette
    return f"""
QMainWindow {{
    background: {_bgr_to_hex(palette.background)};
}}
QWidget {{
    color: {_bgr_to_hex(palette.text)};
    font-family: "{TYPOGRAPHY.family_name}", "Liberation Sans", "Noto Sans", "DejaVu Sans", sans-serif;
    font-size: {theme.font_px(TYPOGRAPHY.body_px)}px;
}}
QFrame#surfaceCard, QFrame#sidebarCard {{
    background: {_bgr_to_hex(palette.surface)};
    border: 1px solid {_bgr_to_hex(palette.border)};
    border-radius: {theme.px(METRICS.panel_radius)}px;
}}
QLabel#titleLabel {{
    font-size: {theme.font_px(TYPOGRAPHY.title_px)}px;
    font-weight: 700;
    color: {_bgr_to_hex(palette.text)};
}}
QLabel#subtitleLabel {{
    font-size: {theme.font_px(TYPOGRAPHY.subtitle_px)}px;
    color: {_bgr_to_hex(palette.text_muted)};
}}
QLabel#mutedLabel {{
    color: {_bgr_to_hex(palette.text_muted)};
}}
QPushButton {{
    min-height: {theme.px(34)}px;
    padding: {theme.px(4)}px {theme.px(9)}px;
    border-radius: 0px;
    border: 1px solid {_bgr_to_hex(palette.border)};
    background: {_bgr_to_hex(palette.surface)};
    font-weight: 600;
}}
QPushButton:hover {{
    background: {_bgr_to_hex(palette.surface_alt)};
}}
QPushButton:disabled {{
    color: {_bgr_to_hex(palette.text_muted)};
    background: {_bgr_to_hex(palette.surface_alt)};
}}
QPushButton[variant="primary"] {{
    color: #ffffff;
    background: {_bgr_to_hex(palette.accent_blue)};
    border: 1px solid {_bgr_to_hex(palette.accent_blue)};
}}
QPushButton[variant="danger"] {{
    color: #ffffff;
    background: {_bgr_to_hex(palette.accent_red)};
    border: 1px solid {_bgr_to_hex(palette.accent_red)};
}}
QPushButton[variant="soft-red"] {{
    background: {_bgr_to_hex(palette.accent_red_soft)};
    border: 1px solid {_bgr_to_hex(palette.accent_red)};
}}
QPushButton[variant="soft-blue"] {{
    background: {_bgr_to_hex(palette.accent_blue_soft)};
    border: 1px solid {_bgr_to_hex(palette.accent_blue)};
}}
QPushButton[variant="accent-blue"] {{
    color: {_bgr_to_hex(palette.accent_blue)};
    background: {_bgr_to_hex(_rgb_to_bgr((232, 239, 251)))};
    border: 1px solid {_bgr_to_hex(palette.accent_blue)};
}}
QPushButton[variant="accent-green"] {{
    color: #ffffff;
    background: {_bgr_to_hex(palette.accent_green)};
    border: 1px solid {_bgr_to_hex(palette.accent_green)};
}}
QPushButton[variant="soft-green"] {{
    color: {_bgr_to_hex(palette.accent_green)};
    background: {_bgr_to_hex(palette.accent_green_soft)};
    border: 1px solid {_bgr_to_hex(palette.accent_green)};
}}
QPushButton[variant="accent-lime"] {{
    color: {_bgr_to_hex(palette.text)};
    background: {_bgr_to_hex(_rgb_to_bgr((126, 255, 74)))};
    border: 1px solid {_bgr_to_hex(_rgb_to_bgr((60, 194, 29)))};
}}
QPushButton[variant="soft-lime"] {{
    color: {_bgr_to_hex(_rgb_to_bgr((50, 138, 34)))};
    background: {_bgr_to_hex(_rgb_to_bgr((231, 252, 223)))};
    border: 1px solid {_bgr_to_hex(_rgb_to_bgr((60, 194, 29)))};
}}
QPushButton[variant="accent-amber"] {{
    color: {_bgr_to_hex(palette.text)};
    background: {_bgr_to_hex(palette.accent_yellow)};
    border: 1px solid {_bgr_to_hex(palette.accent_warning)};
}}
QPushButton[variant="soft-amber"] {{
    color: {_bgr_to_hex(palette.accent_warning)};
    background: {_bgr_to_hex(_rgb_to_bgr((247, 234, 202)))};
    border: 1px solid {_bgr_to_hex(palette.accent_warning)};
}}
QPushButton[variant="accent-pink"] {{
    color: #ffffff;
    background: {_bgr_to_hex(_rgb_to_bgr((255, 105, 205)))};
    border: 1px solid {_bgr_to_hex(_rgb_to_bgr((228, 57, 164)))};
}}
QPushButton[variant="soft-pink"] {{
    color: {_bgr_to_hex(_rgb_to_bgr((203, 62, 146)))};
    background: {_bgr_to_hex(_rgb_to_bgr((255, 232, 245)))};
    border: 1px solid {_bgr_to_hex(_rgb_to_bgr((228, 57, 164)))};
}}
QPushButton[variant="accent-split"] {{
    color: #ffffff;
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #c4372d, stop:0.485 #c4372d,
        stop:0.515 #2f5cb5, stop:1 #2f5cb5
    );
    border: 1px solid {_bgr_to_hex(palette.border)};
}}
QPushButton[variant="soft-split"] {{
    color: {_bgr_to_hex(palette.text)};
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #f3d6d2, stop:0.485 #f3d6d2,
        stop:0.515 #dce7f9, stop:1 #dce7f9
    );
    border: 1px solid {_bgr_to_hex(palette.border)};
}}
QPushButton[variant="pending"] {{
    color: #ffffff;
    background: {_bgr_to_hex(_rgb_to_bgr((92, 99, 112)))};
    border: 1px solid {_bgr_to_hex(_rgb_to_bgr((92, 99, 112)))};
}}
QPushButton[variant="primary"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((32, 83, 173)))};
}}
QPushButton[variant="accent-blue"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((221, 232, 249)))};
}}
QPushButton[variant="accent-green"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((58, 126, 83)))};
}}
QPushButton[variant="soft-green"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((209, 229, 215)))};
}}
QPushButton[variant="accent-lime"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((112, 244, 61)))};
}}
QPushButton[variant="soft-lime"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((220, 248, 210)))};
}}
QPushButton[variant="accent-amber"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((232, 184, 78)))};
}}
QPushButton[variant="soft-amber"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((243, 227, 188)))};
}}
QPushButton[variant="accent-pink"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((246, 92, 194)))};
}}
QPushButton[variant="soft-pink"]:hover {{
    background: {_bgr_to_hex(_rgb_to_bgr((252, 221, 239)))};
}}
QPushButton[variant="accent-split"]:hover {{
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #b83228, stop:0.485 #b83228,
        stop:0.515 #2850a4, stop:1 #2850a4
    );
}}
QPushButton[variant="soft-split"]:hover {{
    background: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #efd0cb, stop:0.485 #efd0cb,
        stop:0.515 #d5e2f7, stop:1 #d5e2f7
    );
}}
QPushButton[variant="pending"]:disabled {{
    color: #ffffff;
    background: {_bgr_to_hex(_rgb_to_bgr((92, 99, 112)))};
    border: 1px solid {_bgr_to_hex(_rgb_to_bgr((92, 99, 112)))};
}}
QListWidget, QTextEdit, QPlainTextEdit, QLineEdit {{
    background: {_bgr_to_hex(palette.surface)};
    border: 1px solid {_bgr_to_hex(palette.border)};
    border-radius: 0px;
    padding: {theme.px(4)}px;
}}
QListWidget::item {{
    padding: {theme.px(4)}px {theme.px(6)}px;
}}
QTabWidget::pane {{
    border: 1px solid {_bgr_to_hex(palette.border)};
    background: {_bgr_to_hex(palette.surface)};
    border-radius: 0px;
}}
QTabBar::tab {{
    background: {_bgr_to_hex(palette.surface_alt)};
    padding: {theme.px(6)}px {theme.px(12)}px;
    border: 1px solid {_bgr_to_hex(palette.border)};
    border-bottom: none;
    margin-right: {theme.px(4)}px;
}}
QTabBar::tab:selected {{
    background: {_bgr_to_hex(palette.surface)};
    border: 1px solid {_bgr_to_hex(palette.border)};
    border-bottom-color: {_bgr_to_hex(palette.surface)};
}}
QProgressBar {{
    min-height: {theme.px(10)}px;
    border: 1px solid {_bgr_to_hex(palette.border)};
    background: {_bgr_to_hex(palette.surface_alt)};
    text-align: center;
}}
QProgressBar::chunk {{
    background: {_bgr_to_hex(palette.accent_blue)};
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QSplitter::handle {{
    background: transparent;
}}
"""


def preferred_font_paths() -> dict[str, list[Path]]:
    """Candidate font files used by both Qt and Pillow."""
    root = Path(__file__).resolve().parents[2]
    bundled = root / "assets" / "fonts"
    return {
        "regular": [
            bundled / "Inter-Regular.ttf",
            bundled / "SourceSans3-Regular.ttf",
            Path("/usr/share/fonts/opentype/inter/Inter-Regular.otf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ],
        "bold": [
            bundled / "Inter-SemiBold.ttf",
            bundled / "SourceSans3-SemiBold.ttf",
            Path("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"),
            Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSans-Medium.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ],
    }


def resolve_font_path(weight: str = "regular") -> str:
    """Return the first available TTF path for the requested weight."""
    for candidate in preferred_font_paths().get(weight, []):
        if candidate.exists():
            return str(candidate)
    return str(Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))


@lru_cache(maxsize=64)
def load_pil_font(size_px: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(resolve_font_path(weight=weight), size=max(11, int(size_px)))


def measure_raster_text(
    text: str,
    *,
    font_px: int,
    weight: str = "regular",
    stroke_width: int = 0,
) -> tuple[int, int]:
    """Measure text width and height in pixels."""
    font = load_pil_font(font_px, weight=weight)
    probe = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    draw = ImageDraw.Draw(probe)
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _compose_rgba(canvas: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).convert("RGBA")


def _apply_rgba(canvas: np.ndarray, image_rgba: Image.Image) -> None:
    canvas[:] = cv2.cvtColor(np.array(image_rgba.convert("RGB")), cv2.COLOR_RGB2BGR)


def _alpha_color(color: tuple[int, int, int], alpha: int) -> tuple[int, int, int, int]:
    red, green, blue = _bgr_to_rgb(color)
    return red, green, blue, alpha


def draw_raster_panel(
    canvas: np.ndarray,
    top_left: tuple[int, int],
    size: tuple[int, int],
    *,
    fill_color: tuple[int, int, int],
    alpha: float = 0.96,
    border_color: tuple[int, int, int] | None = COLOR_BORDER,
    radius: int = 0,
    border_width: int = 1,
) -> None:
    """Draw a semi-transparent panel with crisp edges."""
    width = max(1, int(size[0]))
    height = max(1, int(size[1]))
    x0, y0 = int(top_left[0]), int(top_left[1])
    x1, y1 = x0 + width, y0 + height
    base = _compose_rgba(canvas)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    panel_bounds = (x0, y0, x1, y1)
    corner_radius = max(0, int(radius))
    if corner_radius == 0:
        draw.rectangle(
            panel_bounds,
            fill=_alpha_color(fill_color, int(round(max(0.0, min(alpha, 1.0)) * 255))),
        )
    else:
        draw.rounded_rectangle(
            panel_bounds,
            radius=corner_radius,
            fill=_alpha_color(fill_color, int(round(max(0.0, min(alpha, 1.0)) * 255))),
        )
    if border_color is not None:
        if corner_radius == 0:
            draw.rectangle(
                panel_bounds,
                outline=_alpha_color(border_color, 255),
                width=max(1, int(border_width)),
            )
        else:
            draw.rounded_rectangle(
                panel_bounds,
                radius=corner_radius,
                outline=_alpha_color(border_color, 255),
                width=max(1, int(border_width)),
            )
    _apply_rgba(canvas, Image.alpha_composite(base, overlay))


def draw_raster_text(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    font_px: int,
    color: tuple[int, int, int] = COLOR_TEXT,
    weight: str = "regular",
    stroke_width: int = 0,
    stroke_color: tuple[int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Draw high-definition text using a real TTF font."""
    font = load_pil_font(font_px, weight=weight)
    width, height = measure_raster_text(
        text,
        font_px=font_px,
        weight=weight,
        stroke_width=stroke_width,
    )
    x0, y0 = int(origin[0]), int(origin[1])
    base = _compose_rgba(canvas)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.text(
        (x0, y0),
        text,
        font=font,
        fill=_alpha_color(color, 255),
        stroke_width=max(0, int(stroke_width)),
        stroke_fill=_alpha_color(stroke_color or color, 255),
    )
    _apply_rgba(canvas, Image.alpha_composite(base, overlay))
    return x0, y0, width, height


def draw_raster_multiline_text(
    canvas: np.ndarray,
    lines: Iterable[str],
    origin: tuple[int, int],
    *,
    font_px: int,
    color: tuple[int, int, int] = COLOR_TEXT,
    weight: str = "regular",
    line_gap: int = 4,
) -> tuple[int, int]:
    """Draw a text block and return its final width and height."""
    x0, y0 = origin
    y_cursor = y0
    max_width = 0
    for line in lines:
        width, height = measure_raster_text(line, font_px=font_px, weight=weight)
        draw_raster_text(
            canvas,
            line,
            (x0, y_cursor),
            font_px=font_px,
            color=color,
            weight=weight,
        )
        y_cursor += height + line_gap
        max_width = max(max_width, width)
    return max_width, max(0, y_cursor - y0 - line_gap)


def draw_panel(
    canvas: np.ndarray,
    top_left: tuple[int, int],
    size: tuple[int, int],
    fill_color: tuple[int, int, int],
    alpha: float = 0.92,
    border_color: tuple[int, int, int] | None = COLOR_BORDER,
) -> None:
    """Draw a shared rounded panel with the editorial theme."""
    theme = render_theme_for_canvas(canvas)
    draw_raster_panel(
        canvas,
        top_left,
        size,
        fill_color=fill_color,
        alpha=alpha,
        border_color=border_color,
        radius=theme.px(METRICS.panel_radius),
        border_width=theme.px(METRICS.border_width),
    )


def draw_badge(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    fill_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = COLOR_TEXT,
    scale: float = 0.48,
    padding: tuple[int, int] = (8, 6),
) -> tuple[int, int, int, int]:
    """Draw a compact badge and return its bounding box."""
    theme = render_theme_for_canvas(canvas)
    font_px = max(theme.font_px(TYPOGRAPHY.badge_px), int(round(28 * scale)))
    pad_x = theme.px(padding[0])
    pad_y = theme.px(padding[1])
    text_width, text_height = measure_raster_text(text, font_px=font_px, weight="bold")
    width = text_width + pad_x * 2
    height = text_height + pad_y * 2
    x0, y0 = origin
    draw_panel(
        canvas,
        (x0, y0),
        (width, height),
        fill_color=fill_color,
        alpha=0.98,
        border_color=None,
    )
    draw_raster_text(
        canvas,
        text,
        (x0 + pad_x, y0 + pad_y - 1),
        font_px=font_px,
        color=text_color,
        weight="bold",
    )
    return x0, y0, width, height


def draw_status_box(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int] = (16, 16),
    fill_color: tuple[int, int, int] = COLOR_SURFACE_ALT,
    text_color: tuple[int, int, int] = COLOR_TEXT,
    scale: float = 0.5,
) -> tuple[int, int, int, int]:
    """Draw a minimal but crisp status box in the corner."""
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
    fill_color: tuple[int, int, int] = COLOR_SURFACE_ALT,
    text_color: tuple[int, int, int] = COLOR_TEXT,
    scale: float = 0.5,
) -> tuple[int, int]:
    """Draw a keyboard-like keycap and return its size."""
    theme = render_theme_for_canvas(canvas)
    font_px = max(theme.font_px(TYPOGRAPHY.keycap_px), int(round(28 * scale)))
    text_width, text_height = measure_raster_text(label, font_px=font_px, weight="bold")
    width = text_width + theme.px(20)
    height = text_height + theme.px(14)
    x0, y0 = origin
    draw_panel(canvas, (x0, y0), (width, height), fill_color, alpha=0.98)
    draw_raster_text(
        canvas,
        label,
        (x0 + theme.px(10), y0 + theme.px(6) - 1),
        font_px=font_px,
        color=text_color,
        weight="bold",
    )
    return width, height


def draw_controls_bar(
    canvas: np.ndarray,
    controls: list[tuple[str, str]],
    bottom_margin: int = 16,
    key_fill: tuple[int, int, int] = COLOR_SURFACE_ALT,
) -> None:
    """Draw a shared control bar aligned at the bottom-left."""
    theme = render_theme_for_canvas(canvas)
    key_font_px = theme.font_px(TYPOGRAPHY.keycap_px)
    label_font_px = theme.font_px(TYPOGRAPHY.small_px)
    gap = theme.px(14)
    x_cursor = theme.px(16)
    y_cursor = canvas.shape[0] - theme.px(42) - theme.px(bottom_margin)
    for key, label in controls:
        key_width, key_height = draw_keycap(
            canvas,
            key,
            (x_cursor, y_cursor),
            fill_color=key_fill,
            text_color=COLOR_TEXT,
            scale=max(0.5, key_font_px / 28.0),
        )
        draw_raster_text(
            canvas,
            label,
            (x_cursor + key_width + theme.px(10), y_cursor + theme.px(8)),
            font_px=label_font_px,
            color=COLOR_TEXT,
            weight="regular",
        )
        label_width, _ = measure_raster_text(label, font_px=label_font_px)
        x_cursor += key_width + theme.px(10) + label_width + gap
