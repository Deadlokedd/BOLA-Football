from __future__ import annotations

import reflex as rx

from ..state import VideoState
from ..ui.shared import (
    BORDER,
    COLOR_ACCENT,
    COLOR_BG,
    COLOR_BORDER_DIM,
    COLOR_INK,
    COLOR_MUTED,
    COLOR_SURFACE,
    CONTENT_WIDTH,
    FONT_DISPLAY,
    FONT_MONO,
    OFFSET_SHADOW,
)

_DESCRIPTION = (
    "BOLA (Basic Offside Line Assistance) es una herramienta de visión por ordenador "
    "que analiza de forma semi-automática posiciones de fuera de juego en tiempo real."
)


def home_page() -> rx.Component:
    return rx.box(
        rx.center(
            rx.flex(
                # ── Left Column: Logo ────────────────────────────────
                rx.image(
                    src="/logo_black.png",
                    width="clamp(250px, 35vw, 500px)",
                    height="auto",
                    cursor="pointer",
                    on_click=VideoState.reset_app,
                    style={"animation": "pageEnter 0.5s ease both"},
                ),
                # ── Right Column: Text & CTA ─────────────────────────
                rx.vstack(
                    # ── Description card ─────────────────────────────────
                    rx.box(
                        rx.text(
                            _DESCRIPTION,
                            font_family=FONT_MONO,
                            font_size="clamp(0.78rem, 1.4vw, 0.9rem)",
                            color=COLOR_MUTED,
                            text_align="left",
                            line_height="1.7",
                            letter_spacing="0.03em",
                        ),
                        width="100%",
                        max_width="640px",
                        padding="1.4rem 1.8rem",
                        border=f"2px solid {COLOR_BORDER_DIM}",
                        background=COLOR_SURFACE,
                        style={"animation": "pageEnter 0.5s 0.16s ease both"},
                    ),
                    # ── CTA button ───────────────────────────────────────
                    rx.link(
                        rx.box(
                            rx.hstack(
                                rx.text(
                                    "COMENZAR",
                                    font_family=FONT_DISPLAY,
                                    font_weight="900",
                                    font_size="clamp(1rem, 2.2vw, 1.3rem)",
                                    letter_spacing="0.22em",
                                    text_transform="uppercase",
                                    color=COLOR_BG,
                                ),
                                rx.icon("arrow-right", size=22, color=COLOR_BG),
                                spacing="3",
                                align="center",
                            ),
                            padding="1.1rem 3rem",
                            background=COLOR_ACCENT,
                            border=f"2px solid {COLOR_ACCENT}",
                            border_radius="0",
                            cursor="pointer",
                            transition="all 0.12s ease",
                            _hover={
                                "transform": "translate(-4px, -4px)",
                                "box_shadow": OFFSET_SHADOW,
                                "background": COLOR_INK,
                                "border": f"2px solid {COLOR_INK}",
                            },
                            _active={"transform": "translate(0,0)", "box_shadow": "none"},
                        ),
                        href="/calibracion",
                        style={
                            "text_decoration": "none",
                            "animation": "pageEnter 0.5s 0.24s ease both",
                        },
                    ),
                    # ── Version hint ─────────────────────────────────────
                    rx.text(
                        "1 / CALIBRACIÓN  →  2 / ARBITRAJE",
                        font_family=FONT_MONO,
                        font_size="0.66rem",
                        letter_spacing="0.22em",
                        color=COLOR_MUTED,
                        opacity="0.55",
                        style={"animation": "pageEnter 0.5s 0.32s ease both"},
                    ),
                    spacing="6",
                    align="start",
                ),
                direction=rx.breakpoints(initial="column", md="row"),
                spacing="9",
                align="center",
                justify="center",
                width="100%",
                max_width="1200px",
                padding_x="2rem",
                padding_y="4rem",
            ),
            width="100%",
            min_height="100vh",
        ),
        width="100%",
        min_height="100vh",
        background=COLOR_BG,
        on_mount=VideoState.start_live_sync,
        on_unmount=VideoState.stop_live_sync,
    )
