from __future__ import annotations

import reflex as rx

from ..state import VideoState
from ..ui.shared import (
    BORDER,
    BORDER_DIM,
    COLOR_ACCENT,
    COLOR_BG,
    COLOR_BORDER_DIM,
    COLOR_DANGER,
    COLOR_INK,
    COLOR_MUTED,
    COLOR_SURFACE,
    COLOR_SURFACE_ALT,
    FONT_DISPLAY,
    FONT_MONO,
    app_button,
    calibration_preview_viewport,
    nav_header,
    page_column,
    status_chip,
    surface_card,
    whistle_icon,
)


class LightboxState(rx.State):
    open: bool = False
    url: str = ""

    @rx.event
    def show(self, url: str):
        # Ignore empty placeholders so click handlers can stay simple.
        if not url:
            return
        self.url = url
        self.open = True

    @rx.event
    def hide(self):
        self.open = False
        self.url = ""


# ────────────────────────────────────────────────────────────────────
# LIGHTBOX DIALOG
# ────────────────────────────────────────────────────────────────────

def _lightbox() -> rx.Component:
    return rx.dialog.root(
        rx.dialog.content(
            rx.box(
                rx.hstack(
                    rx.spacer(),
                    rx.box(
                        rx.icon("x", size=18, color=COLOR_BG),
                        padding="0.4rem",
                        background=COLOR_INK,
                        cursor="pointer",
                        on_click=LightboxState.hide,
                        _hover={"background": COLOR_ACCENT},
                    ),
                    width="100%",
                    padding_bottom="0.5rem",
                ),
                rx.image(
                    src=LightboxState.url,
                    width="100%",
                    height="auto",
                    max_height="80vh",
                    object_fit="contain",
                ),
                background=COLOR_BG,
                padding="1rem",
                border=BORDER,
                width="100%",
            ),
            padding="0",
            background=COLOR_BG,
            border="none",
            border_radius="0",
            max_width="90vw",
            width="90vw",
        ),
        open=LightboxState.open,
        on_open_change=LightboxState.set_open,
    )


# ────────────────────────────────────────────────────────────────────
# STACKED RESULT IMAGES
# ────────────────────────────────────────────────────────────────────

def _image_slot_with_overlay(url, title: str, on_click) -> rx.Component:
    overlay = rx.box(
        rx.text(
            title,
            font_family=FONT_DISPLAY,
            font_weight="900",
            font_size="0.85rem",
            letter_spacing="0.1em",
            text_transform="uppercase",
            color=COLOR_INK,
        ),
        position="absolute",
        top="0",
        left="0",
        right="0",
        bottom="0",
        background="rgba(0, 0, 0, 0.75)",
        display="flex",
        align_items="center",
        justify_content="center",
        transition="background 0.2s ease",
        _hover={"background": "rgba(0, 0, 0, 0.4)"},
    )

    image_comp = rx.cond(
        url != "",
        rx.image(
            src=url,
            width="100%",
            height="100%",
            object_fit="cover",
        ),
        rx.box(
            width="100%",
            height="100%",
            background=COLOR_BG,
        ),
    )

    return rx.box(
        image_comp,
        overlay,
        position="relative",
        width="100%",
        height="100%",
        cursor=rx.cond(url != "", "pointer", "default"),
        on_click=on_click,
    )


def _stacked_images() -> rx.Component:
    return rx.box(
        # Bottom card — team cluster
        rx.box(
            _image_slot_with_overlay(
                VideoState.calibration_team_cluster_url,
                "CLUSTERS",
                LightboxState.show(VideoState.calibration_team_cluster_url),
            ),
            style={
                "position": "absolute",
                "top": "22%",
                "left": "45%",
                "right": "0",
                "bottom": "18%",
                "zIndex": "1",
                "border": f"1px solid {COLOR_INK}",
                "background": COLOR_SURFACE_ALT,
                "overflow": "hidden",
                "transition": "transform 0.2s ease, z-index 0s",
            },
            _hover={
                "transform": "translate(0, -6px)",
                "zIndex": "3",
            },
        ),
        # Top card — homography
        rx.box(
            _image_slot_with_overlay(
                VideoState.calibration_homography_url,
                "HOMOGRAFÍA",
                LightboxState.show(VideoState.calibration_homography_url),
            ),
            style={
                "position": "absolute",
                "top": "0",
                "left": "0",
                "right": "45%",
                "bottom": "40%",
                "zIndex": "2",
                "border": f"1px solid {COLOR_INK}",
                "background": COLOR_SURFACE,
                "overflow": "hidden",
                "opacity": "0.85",
                "transition": "transform 0.2s ease, z-index 0s, opacity 0.2s ease",
            },
            _hover={
                "transform": "translate(0, -6px)",
                "zIndex": "3",
                "opacity": "1",
            },
        ),
        style={
            "position": "relative",
            "width": "100%",
            "height": "220px",
        },
    )


# ────────────────────────────────────────────────────────────────────
# COLUMN PANELS
# ────────────────────────────────────────────────────────────────────

def _left_column() -> rx.Component:
    return rx.vstack(
        # Compact status row
        rx.hstack(
            rx.hstack(
                rx.box(
                    width="8px",
                    height="8px",
                    background=rx.cond(VideoState.source_running, COLOR_ACCENT, COLOR_DANGER),
                    style={"border_radius": "50%"},
                ),
                rx.text(
                    rx.cond(VideoState.source_running, "FUENTE CONECTADA", "SIN FUENTE"),
                    font_family=FONT_MONO,
                    font_size="0.7rem",
                    letter_spacing="0.16em",
                    color=rx.cond(VideoState.source_running, COLOR_ACCENT, COLOR_DANGER),
                    font_weight="700",
                ),
                spacing="2",
                align="center",
                padding="0.45rem 0.75rem",
                background=COLOR_SURFACE,
                border=f"2px solid {rx.cond(VideoState.source_running, COLOR_ACCENT, COLOR_DANGER)}",
                flex="1",
            ),
            rx.hstack(
                rx.box(
                    width="8px",
                    height="8px",
                    background=rx.cond(VideoState.calibration_status_value == "uncalibrated", COLOR_DANGER, COLOR_ACCENT),
                    style={"border_radius": "50%"},
                ),
                rx.text(
                    VideoState.calibration_status_label,
                    font_family=FONT_MONO,
                    font_size="0.7rem",
                    letter_spacing="0.16em",
                    color=rx.cond(VideoState.calibration_status_value == "uncalibrated", COLOR_DANGER, COLOR_ACCENT),
                    font_weight="700",
                ),
                spacing="2",
                align="center",
                padding="0.45rem 0.75rem",
                background=COLOR_SURFACE,
                border=f"2px solid {COLOR_BORDER_DIM}",
                flex="1",
            ),
            spacing="2",
            width="100%",
            wrap="wrap",
        ),
        # Live preview
        calibration_preview_viewport(),
        spacing="3",
        width="100%",
        align="stretch",
    )


def _calibration_done_var():
    return (VideoState.calibration_homography_url != "") & (VideoState.calibration_team_cluster_url != "")


def _launch_button() -> rx.Component:
    both_ready = _calibration_done_var()
    return rx.fragment(
        rx.link(
            rx.box(
                rx.hstack(
                    rx.image(src="/whistle_b.png", width="20px", height="20px", object_fit="contain", flex_shrink="0"),
                    rx.text(
                        "INICIAR STREAMING Y ARBITRAJE",
                        font_family=FONT_DISPLAY,
                        font_weight="900",
                        font_size="0.82rem",
                        letter_spacing="0.14em",
                        text_transform="uppercase",
                    ),
                    spacing="3",
                    align="center",
                    justify="center",
                    width="100%",
                ),
                width="100%",
                padding="1.2rem 1rem",
                border_radius="0",
                cursor=rx.cond(both_ready, "pointer", "not-allowed"),
                background=rx.cond(both_ready, COLOR_ACCENT, "transparent"),
                color=rx.cond(both_ready, COLOR_BG, COLOR_MUTED),
                border=rx.cond(
                    both_ready,
                    f"2px solid {COLOR_ACCENT}",
                    f"2px solid {COLOR_BORDER_DIM}",
                ),
                opacity=rx.cond(both_ready, "1", "0.42"),
                box_shadow=rx.cond(
                    both_ready,
                    f"6px 6px 0 {COLOR_INK}",
                    "none",
                ),
                transition=(
                    "transform 0.08s ease, "
                    "opacity 0.45s ease, "
                    "background 0.35s ease, "
                    "color 0.35s ease, "
                    "border 0.35s ease, "
                    "box-shadow 0.2s ease"
                ),
                _hover=rx.cond(
                    both_ready,
                    {
                        "transform": "translate(-2px, -2px)",
                        "box_shadow": f"8px 8px 0 {COLOR_INK}",
                    },
                    {},
                ),
            ),
            href=rx.cond(both_ready, "/arbitraje", "#"),
            width="100%",
            style={
                "text_decoration": "none",
                "pointer_events": rx.cond(both_ready, "auto", "none"),
                "display": "block",
            },
        ),
    )


def _right_column() -> rx.Component:
    return rx.box(
        # Actions + Results pinned at top
        rx.vstack(
            # Action buttons
            rx.vstack(
                rx.text(
                    "ACCIONES",
                    font_family=FONT_MONO,
                    font_size="0.64rem",
                    letter_spacing="0.22em",
                    color=COLOR_MUTED,
                ),
                # Loading indicator replaces the start button in-place
                rx.box(
                    rx.cond(
                        VideoState.calibration_loading,
                        rx.box(
                            rx.hstack(
                                rx.box(
                                    width="8px",
                                    height="8px",
                                    background=COLOR_ACCENT,
                                    style={"animation": "pulse 1s infinite"},
                                    flex_shrink="0",
                                ),
                                rx.text(
                                    "CARGANDO…",
                                    font_family=FONT_DISPLAY,
                                    font_weight="800",
                                    font_size="0.78rem",
                                    letter_spacing="0.12em",
                                    text_transform="uppercase",
                                    color=COLOR_ACCENT,
                                    line_height="1",
                                ),
                                spacing="2",
                                align="center",
                                justify="center",
                                width="100%",
                            ),
                            width="100%",
                            height="100%",
                            padding="0 1.1rem",
                            border=f"2px solid {COLOR_ACCENT}",
                            background="transparent",
                            display="flex",
                            align_items="center",
                            box_sizing="border-box",
                        ),
                        app_button(
                            "▶  INICIAR CALIBRACIÓN",
                            on_click=VideoState.iniciar_calibracion,
                            variant_kind="primary",
                            disabled=_calibration_done_var(),
                            width="100%",
                            height="100%",
                            padding="0 1.1rem",
                            _hover={
                                "background": COLOR_INK,
                                "color": COLOR_BG,
                                "border": f"2px solid {COLOR_INK}",
                                "transform": "translate(-2px, -2px)",
                                "box_shadow": f"4px 4px 0 {COLOR_ACCENT}",
                            },
                        ),
                    ),
                    width="100%",
                    height="2rem",
                ),
                app_button(
                    "↺  REINICIAR",
                    on_click=VideoState.reset_app,
                    variant_kind="default",
                    width="100%",
                    _hover={
                        "background": COLOR_INK,
                        "color": COLOR_BG,
                        "border": f"2px solid {COLOR_INK}",
                        "transform": "translate(-2px, -2px)",
                        "box_shadow": f"4px 4px 0 {COLOR_DANGER}",
                    },
                ),
                # Fixed-height slot for post-calibration status message
                rx.box(
                    rx.cond(
                        VideoState.calibration_status_message != "",
                        rx.text(
                            VideoState.calibration_status_message,
                            font_family=FONT_MONO,
                            font_size="0.74rem",
                            color=COLOR_INK,
                            opacity="0.78",
                        ),
                        rx.box(),
                    ),
                    height="2rem",
                    width="100%",
                    display="flex",
                    align_items="center",
                    overflow="hidden",
                ),
                spacing="3",
                width="100%",
                align="stretch",
            ),
            # Result images
            rx.vstack(
                rx.text(
                    "RESULTADOS",
                    font_family=FONT_MONO,
                    font_size="0.64rem",
                    letter_spacing="0.22em",
                    color=COLOR_MUTED,
                ),
                _stacked_images(),
                spacing="3",
                width="100%",
                align="start",
            ),
            spacing="0",
            width="100%",
        ),
        # Launch button pushed to the bottom of the column
        _launch_button(),
        display="flex",
        flex_direction="column",
        justify_content="space-between",
        gap="1.5rem",
        width="100%",
        height="100%",
    )


# ────────────────────────────────────────────────────────────────────
# PAGE
# ────────────────────────────────────────────────────────────────────

def calibracion_page() -> rx.Component:
    return rx.box(
        _lightbox(),
        rx.vstack(
            nav_header("/calibracion"),
            page_column(
                rx.grid(
                    _left_column(),
                    _right_column(),
                    grid_template_columns=rx.breakpoints(initial="1fr", lg="7fr 3fr"),
                    spacing="5",
                    width="100%",
                    align="stretch",
                ),
            ),
        ),
        width="100%",
        min_height="100vh",
        on_mount=VideoState.start_live_sync,
        on_unmount=VideoState.stop_live_sync,
    )
