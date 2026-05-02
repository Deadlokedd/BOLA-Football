from __future__ import annotations

import reflex as rx

from ..components import fila_categoria
from ..state import GraficaState, VideoState


# ────────────────────────────────────────────────────────────────────
# TOKENS
# ────────────────────────────────────────────────────────────────────

COLOR_BG = "#0a0a0a"
COLOR_SURFACE = "#111111"
COLOR_SURFACE_ALT = "#1a1a1a"
COLOR_INK = "#f5f5f0"
COLOR_MUTED = "#7a7a74"
COLOR_ACCENT = "#c6ff3d"
COLOR_DANGER = "#ff3d3d"
COLOR_BORDER = "#f5f5f0"
COLOR_BORDER_DIM = "#2a2a2a"

BORDER = f"2px solid {COLOR_INK}"
BORDER_DIM = f"2px solid {COLOR_BORDER_DIM}"
OFFSET_SHADOW = f"6px 6px 0 {COLOR_ACCENT}"
OFFSET_SHADOW_INK = f"6px 6px 0 {COLOR_INK}"

FONT_DISPLAY = "'Space Grotesk', 'Archivo Black', 'Inter', sans-serif"
FONT_MONO = "'JetBrains Mono', 'IBM Plex Mono', 'Courier New', monospace"

CONTENT_WIDTH = "min(96vw, 1400px)"

estilos_base = {
    "background": COLOR_BG,
    "color": COLOR_INK,
    "font_family": FONT_DISPLAY,
    "::selection": {"background": COLOR_ACCENT, "color": COLOR_BG},
}


# ────────────────────────────────────────────────────────────────────
# PRIMITIVES
# ────────────────────────────────────────────────────────────────────

def surface_card(*children, **props) -> rx.Component:
    card_props = {
        "width": "100%",
        "border": BORDER,
        "border_radius": "0",
        "background": COLOR_SURFACE,
        "padding": "1.1rem",
    }
    card_props.update(props)
    return rx.box(*children, **card_props)


def page_column(*children, gap: str = "4", padding_y: str = "2rem") -> rx.Component:
    return rx.center(
        rx.vstack(
            *children,
            width=CONTENT_WIDTH,
            spacing=gap,
            align="stretch",
            padding_y=padding_y,
            padding_x="0.2rem",
        ),
        width="100%",
    )


def app_button(*children, **props) -> rx.Component:
    variant = props.pop("variant_kind", "default")
    is_primary = variant == "primary"
    is_danger = variant == "danger"
    bg = rx.cond(is_primary, COLOR_ACCENT, rx.cond(is_danger, COLOR_DANGER, "transparent"))
    fg = rx.cond(is_primary, COLOR_BG, rx.cond(is_danger, COLOR_INK, COLOR_INK))
    bd = rx.cond(is_primary, COLOR_ACCENT, rx.cond(is_danger, COLOR_DANGER, COLOR_INK))
    hover_bg = rx.cond(is_primary, COLOR_INK, rx.cond(is_danger, COLOR_INK, COLOR_ACCENT))
    hover_fg = rx.cond(is_primary, COLOR_BG, rx.cond(is_danger, COLOR_DANGER, COLOR_BG))

    button_props = dict(props)
    button_props.setdefault("cursor", "pointer")
    button_props.setdefault("radius", "none")
    button_props.setdefault("font_family", FONT_DISPLAY)
    button_props.setdefault("font_weight", "800")
    button_props.setdefault("font_size", "0.78rem")
    button_props.setdefault("letter_spacing", "0.12em")
    button_props.setdefault("text_transform", "uppercase")
    button_props.setdefault("padding", "0.75rem 1.1rem")
    button_props.setdefault("border_radius", "0")
    button_props.setdefault("border", f"2px solid {bd}")
    button_props.setdefault("background", bg)
    button_props.setdefault("color", fg)
    button_props.setdefault("box_shadow", "none")
    button_props.setdefault("transition", "transform 0.08s ease, background 0.12s ease, color 0.12s ease")
    button_props.setdefault(
        "_hover",
        {
            "background": hover_bg,
            "color": hover_fg,
            "border": f"2px solid {hover_bg}",
            "transform": "translate(-2px, -2px)",
            "box_shadow": f"4px 4px 0 {COLOR_INK}",
        },
    )
    button_props.setdefault(
        "_active",
        {"transform": "translate(0, 0)", "box_shadow": "none"},
    )
    button_props["_disabled"] = {
        "cursor": "not-allowed",
        "opacity": "0.42",
        "_hover": {"transform": "none", "box_shadow": "none"},
        **button_props.get("_disabled", {}),
    }
    return rx.button(*children, **button_props)


# ────────────────────────────────────────────────────────────────────
# HEADER
# ────────────────────────────────────────────────────────────────────

_NAV_ORDER = ["/", "/calibracion", "/arbitraje"]


def whistle_icon(size: str = "20px", opacity="1") -> rx.Component:
    return rx.image(
        src="/whistle_w.png",
        width=size,
        height=size,
        object_fit="contain",
        opacity=opacity,
        flex_shrink="0",
    )


def _timeline_step(icon_name: str, step_index: int, active_index: int, href: str, disabled=None) -> rx.Component:
    is_active = step_index == active_index
    is_past = step_index < active_index

    if is_active:
        icon_color = COLOR_ACCENT
        border_color = COLOR_ACCENT
        base_opacity = "1"
    elif is_past:
        icon_color = COLOR_INK
        border_color = COLOR_INK
        base_opacity = "0.85"
    else:
        icon_color = COLOR_MUTED
        border_color = COLOR_BORDER_DIM
        base_opacity = "0.6"

    if disabled is None:
        disabled_var = False
    else:
        disabled_var = disabled

    step_size = "2.05rem"

    icon_comp = rx.cond(
        icon_name == "flag",
        whistle_icon(
            size="20px",
            opacity=rx.cond(disabled_var, "0.7", base_opacity),
        ),
        rx.icon(icon_name, size=14, color=rx.cond(disabled_var, COLOR_MUTED, icon_color)),
    )

    box = rx.box(
        icon_comp,
        width=step_size,
        height=step_size,
        background=COLOR_BG,
        display="flex",
        align_items="center",
        justify_content="center",
        border=rx.cond(
            disabled_var,
            f"1.5px solid {COLOR_BORDER_DIM}",
            f"1.5px solid {border_color}",
        ),
        border_radius="0",
        opacity=rx.cond(disabled_var, "0.35", base_opacity),
        cursor=rx.cond(disabled_var, "not-allowed", "pointer"),
        transition="border 0.15s ease, opacity 0.15s ease, transform 0.15s ease",
        _hover=rx.cond(
            disabled_var,
            {},
            {
                "border": f"1.5px solid {COLOR_ACCENT}",
                "opacity": "1",
                "transform": "translateY(2px)",
            },
        ),
    )

    return rx.link(
        box,
        href=rx.cond(disabled_var, "#", href),
        style={
            "text_decoration": "none",
            "pointer_events": rx.cond(disabled_var, "none", "auto"),
        },
    )


def _timeline_connector(reached: bool) -> rx.Component:
    return rx.icon(
        "chevron-right",
        size=11,
        color=COLOR_ACCENT if reached else COLOR_MUTED,
        style={
            "opacity": "0.7" if reached else "0.3",
            "pointer_events": "none",
        },
    )


def nav_header(active_route: str = "/") -> rx.Component:
    active_idx = _NAV_ORDER.index(active_route) if active_route in _NAV_ORDER else 0

    return rx.fragment(
        rx.el.style("""
            @keyframes nav-spin360 {
                from { transform: rotate(0deg); }
                to   { transform: rotate(360deg); }
            }
            .nav-logo-group {
                display: inline-flex;
                align-items: center;
                cursor: pointer;
                position: relative;
            }
            .nav-logo-group .nav-logo-stack {
                display: inline-flex;
                position: relative;
            }
            .nav-logo-group .nav-ball {
                display: block;
                transform-origin: center;
            }
            .nav-logo-group .nav-offside {
                display: block;
                position: absolute;
                top: -3px;
                left: 50%;
                transform: translateX(-50%);
            }
            .nav-logo-group:hover .nav-ball {
                animation: nav-spin360 0.65s cubic-bezier(0.4, 0, 0.2, 1);
            }
            .nav-logo-group .nav-tagline {
                opacity: 0;
                white-space: nowrap;
                transform: translate(-0.4rem, -50%);
                position: absolute;
                left: calc(100% + 0.6rem);
                top: 50%;
                overflow: hidden;
                font-family: 'Space Grotesk', 'Archivo Black', 'Inter', sans-serif;
                font-weight: 700;
                font-size: 0.6rem;
                letter-spacing: 0.2em;
                text-transform: uppercase;
                color: #7a7a74;
                pointer-events: none;
                transition: opacity 0.32s ease 0.12s, transform 0.32s ease 0.12s;
            }
            .nav-logo-group:hover .nav-tagline {
                opacity: 1;
                transform: translate(0, -50%);
            }
        """),
        rx.box(
            rx.center(
                rx.hstack(
                    rx.el.div(
                        rx.el.div(
                            rx.image(src="/ball.png", height="28px", width="auto", class_name="nav-ball"),
                            rx.image(src="/offside.png", height="34px", width="auto", class_name="nav-offside"),
                            class_name="nav-logo-stack",
                        ),
                        rx.el.span("Basic Offside Line Assistance", class_name="nav-tagline"),
                        class_name="nav-logo-group",
                    ),
                    rx.spacer(),
                    rx.hstack(
                        _timeline_step("house", 0, active_idx, "/"),
                        _timeline_connector(active_idx >= 1),
                        _timeline_step("wrench", 1, active_idx, "/calibracion"),
                        _timeline_connector(active_idx >= 2),
                        _timeline_step(
                            "flag",
                            2,
                            active_idx,
                            "/arbitraje",
                            disabled=~(
                                (VideoState.calibration_homography_url != "")
                                & (VideoState.calibration_team_cluster_url != "")
                            ),
                        ),
                        spacing="2",
                        align="center",
                    ),
                    rx.spacer(),
                    rx.box(width="22px"),
                    width="100%",
                    max_width=CONTENT_WIDTH,
                    align="center",
                    padding="0.5rem 0.2rem",
                ),
                width="100%",
            ),
            width="100%",
            padding_x="1rem",
            border_bottom=f"1px solid {COLOR_BORDER_DIM}",
            background=COLOR_BG,
            position="sticky",
            top="0",
            z_index="20",
        ),
    )


# ────────────────────────────────────────────────────────────────────
# STATUS ELEMENTS
# ────────────────────────────────────────────────────────────────────

def status_chip(label: str, value, ok_color: str = COLOR_ACCENT) -> rx.Component:
    return rx.box(
        rx.vstack(
            rx.hstack(
                rx.text(
                    "▸",
                    font_family=FONT_MONO,
                    color=ok_color,
                    font_size="0.85rem",
                ),
                rx.text(
                    label,
                    font_family=FONT_MONO,
                    font_size="0.68rem",
                    letter_spacing="0.18em",
                    text_transform="uppercase",
                    color=COLOR_MUTED,
                ),
                spacing="2",
                align="center",
            ),
            rx.text(
                value,
                font_family=FONT_DISPLAY,
                font_size="1.25rem",
                font_weight="800",
                color=ok_color,
                line_height="1.1",
                letter_spacing="0.02em",
            ),
            spacing="2",
            align="start",
        ),
        padding="0.95rem 1.05rem",
        border=BORDER,
        background=COLOR_SURFACE,
        flex="1 1 200px",
        min_width="0",
    )


def section_title(title: str, subtitle: str | None = None) -> rx.Component:
    children = [
        rx.hstack(
            rx.box(
                background=COLOR_ACCENT,
                width="10px",
                height="28px",
            ),
            rx.heading(
                title,
                font_family=FONT_DISPLAY,
                font_weight="900",
                font_size="1.6rem",
                letter_spacing="0.06em",
                text_transform="uppercase",
                color=COLOR_INK,
            ),
            spacing="3",
            align="center",
        ),
    ]
    if subtitle:
        children.append(
            rx.text(
                subtitle,
                font_family=FONT_MONO,
                font_size="0.78rem",
                color=COLOR_MUTED,
                letter_spacing="0.08em",
            )
        )
    return rx.vstack(*children, spacing="1", align="start", width="100%")


# ────────────────────────────────────────────────────────────────────
# HOME HERO
# ────────────────────────────────────────────────────────────────────

def hero_card(title: str, body: str, href: str, number: str = "") -> rx.Component:
    content = rx.vstack(
        rx.hstack(
            rx.text(
                number,
                font_family=FONT_MONO,
                font_size="0.8rem",
                letter_spacing="0.2em",
                color=COLOR_ACCENT,
            ),
            rx.spacer(),
            rx.icon("arrow-up-right", size=22, color=COLOR_INK),
            width="100%",
            align="center",
        ),
        rx.spacer(),
        rx.heading(
            title,
            font_family=FONT_DISPLAY,
            font_weight="900",
            font_size="2.4rem",
            letter_spacing="0.02em",
            text_transform="uppercase",
            color=COLOR_INK,
            line_height="1",
        ),
        rx.text(
            body,
            font_family=FONT_MONO,
            font_size="0.82rem",
            color=COLOR_MUTED,
            line_height="1.45",
        ) if body else rx.box(),
        spacing="3",
        align="start",
        width="100%",
        height="100%",
    )

    return rx.link(
        rx.box(
            content,
            width="100%",
            min_height="220px",
            background=COLOR_SURFACE,
            border=BORDER,
            border_radius="0",
            padding="1.4rem",
            cursor="pointer",
            transition="all 0.12s ease",
            _hover={
                "transform": "translate(-4px, -4px)",
                "box_shadow": OFFSET_SHADOW,
                "background": COLOR_SURFACE_ALT,
            },
        ),
        href=href,
        width="100%",
        style={"cursor": "pointer", "text_decoration": "none"},
    )


# ────────────────────────────────────────────────────────────────────
# LIBRARY
# ────────────────────────────────────────────────────────────────────

def biblioteca_panel() -> rx.Component:
    return surface_card(
        rx.vstack(
            rx.hstack(
                section_title("Biblioteca", "Clips guardados"),
                rx.spacer(),
                rx.text(
                    VideoState.ui_status_message,
                    font_family=FONT_MONO,
                    font_size="0.78rem",
                    color=COLOR_MUTED,
                ),
                width="100%",
                align="center",
            ),
            rx.foreach(VideoState.biblioteca.items(), fila_categoria),
            spacing="5",
            width="100%",
        ),
    )


# ────────────────────────────────────────────────────────────────────
# VIDEO VIEWPORTS
# ────────────────────────────────────────────────────────────────────

def _viewport_header(title: str, description: str) -> rx.Component:
    return rx.vstack(
        rx.hstack(
            rx.box(
                rx.text(
                    "LIVE",
                    font_family=FONT_MONO,
                    font_size="0.62rem",
                    letter_spacing="0.2em",
                    color=COLOR_BG,
                    font_weight="800",
                ),
                padding="0.16rem 0.4rem",
                background=COLOR_ACCENT,
            ),
            rx.heading(
                title,
                font_family=FONT_DISPLAY,
                font_weight="900",
                font_size="1.1rem",
                letter_spacing="0.06em",
                text_transform="uppercase",
                color=COLOR_INK,
            ),
            spacing="3",
            align="center",
        ),
        rx.text(
            description,
            font_family=FONT_MONO,
            font_size="0.76rem",
            color=COLOR_MUTED,
            line_height="1.5",
        ),
        spacing="2",
        align="start",
        padding="0 0.1rem 0.6rem 0.1rem",
    )


def video_viewport(*children, **props) -> rx.Component:
    inner_props = {
        "width": "100%",
        "min_height": "520px",
        "overflow": "hidden",
        "background": "#000",
        "border": BORDER_DIM,
    }
    inner_props.update(props)
    return surface_card(
        rx.box(*children, **inner_props),
        padding="0.6rem",
        background=COLOR_BG,
    )


def webrtc_viewport(title: str, description: str, src, fallback_src) -> rx.Component:
    return surface_card(
        rx.vstack(
            _viewport_header(title, description),
            rx.cond(
                src != "",
                rx.el.iframe(
                    src=src,
                    width="100%",
                    height="460px",
                    style={
                        "display": "block",
                        "width": "100%",
                        "height": "460px",
                        "border": f"2px solid {COLOR_BORDER_DIM}",
                        "background": "#000",
                    },
                    allow="autoplay; fullscreen; picture-in-picture",
                ),
                rx.cond(
                    fallback_src != "",
                    rx.image(
                        src=fallback_src,
                        width="100%",
                        height="460px",
                        object_fit="cover",
                        background="#000",
                        border=f"2px solid {COLOR_BORDER_DIM}",
                    ),
                    rx.center(
                        rx.vstack(
                            rx.text(
                                "SIN SEÑAL",
                                font_family=FONT_DISPLAY,
                                font_size="2rem",
                                font_weight="900",
                                letter_spacing="0.12em",
                                color=COLOR_DANGER,
                            ),
                            rx.text(
                                "El preview de arbitraje aparecerá aquí cuando MediaMTX tenga una fuente activa.",
                                font_family=FONT_MONO,
                                font_size="0.8rem",
                                color=COLOR_MUTED,
                                text_align="center",
                            ),
                            spacing="2",
                            align="center",
                        ),
                        min_height="460px",
                        background="#000",
                        border=f"2px solid {COLOR_BORDER_DIM}",
                    ),
                ),
            ),
            rx.hstack(
                rx.text(
                    rx.cond(
                        src != "",
                        "PREVIEW WEBRTC",
                        rx.cond(fallback_src != "", "PREVIEW MJPEG", "SIN PREVIEW"),
                    ),
                    font_family=FONT_MONO,
                    font_size="0.7rem",
                    letter_spacing="0.16em",
                    color=COLOR_MUTED,
                ),
                rx.spacer(),
                rx.cond(
                    fallback_src != "",
                    rx.link(
                        rx.hstack(
                            rx.text(
                                "FALLBACK MJPEG",
                                font_family=FONT_MONO,
                                font_size="0.7rem",
                                letter_spacing="0.16em",
                            ),
                            rx.icon("external-link", size=12),
                            spacing="1",
                            align="center",
                        ),
                        href=fallback_src,
                        target="_blank",
                        color=COLOR_ACCENT,
                        style={"text_decoration": "none"},
                    ),
                    rx.box(),
                ),
                width="100%",
                align="center",
                padding="0.7rem 0.1rem 0 0.1rem",
            ),
            spacing="0",
            width="100%",
        ),
        padding="1rem",
    )


def calibration_preview_viewport() -> rx.Component:
    return surface_card(
        rx.vstack(
            rx.box(
                _viewport_header("Preview de cámara", ""),
                padding="0.9rem 0.9rem 0 0.9rem",
                width="100%",
            ),
            rx.box(
                rx.cond(
                    VideoState.calibration_preview_kind == "image",
                    rx.image(
                        src=VideoState.calibration_preview_image_url,
                        width="100%",
                        height="460px",
                        object_fit="cover",
                        background="#000",
                        display="block",
                    ),
                    rx.cond(
                        VideoState.calibration_preview_kind == "mjpeg",
                        rx.image(
                            src=VideoState.calibration_preview_url,
                            width="100%",
                            height="460px",
                            object_fit="cover",
                            background="#000",
                            display="block",
                        ),
                        rx.cond(
                            VideoState.streaming_preview_webrtc_url != "",
                            rx.el.iframe(
                                src=VideoState.streaming_preview_webrtc_url,
                                width="100%",
                                height="460px",
                                style={
                                    "display": "block",
                                    "width": "100%",
                                    "height": "460px",
                                    "border": "none",
                                    "background": "#000",
                                    "object-fit": "cover",
                                },
                                allow="autoplay; fullscreen; picture-in-picture",
                            ),
                            rx.center(
                                rx.text(
                                    "ESPERANDO SEÑAL…",
                                    font_family=FONT_MONO,
                                    font_size="0.9rem",
                                    letter_spacing="0.16em",
                                    color=COLOR_MUTED,
                                ),
                                height="460px",
                                width="100%",
                                background="#000",
                            ),
                        ),
                    ),
                ),
                padding_x="0.9rem",
                width="100%",
            ),
            rx.box(
                rx.hstack(
                    rx.text(
                        rx.cond(
                            VideoState.calibration_preview_kind == "image",
                            "FRAME CONGELADO",
                            rx.cond(
                                VideoState.calibration_preview_kind == "mjpeg",
                                "ARBITRAJE MJPEG",
                                "",
                            ),
                        ),
                        font_family=FONT_MONO,
                        font_size="0.7rem",
                        letter_spacing="0.16em",
                        color=COLOR_MUTED,
                    ),
                    rx.cond(
                        VideoState.streaming_preview_mjpeg_url != "",
                        rx.box(
                            rx.link(
                                "FALLBACK MJPEG ↗",
                                href=VideoState.streaming_preview_mjpeg_url,
                                target="_blank",
                                color=COLOR_ACCENT,
                                font_family=FONT_MONO,
                                font_size="0.7rem",
                                style={
                                    "display": "block",
                                    "letter_spacing": "0.16em",
                                    "text_decoration": "none",
                                    "text_align": "right",
                                },
                            ),
                            display="flex",
                            justify_content="flex-end",
                            width="100%",
                        ),
                        rx.box(),
                    ),
                    width="100%",
                    align="center",
                ),
                padding="0.6rem 0.9rem 0.8rem 0.9rem",
                width="100%",
            ),
            spacing="0",
            width="100%",
        ),
        padding="0",
    )


def saved_clip_viewport() -> rx.Component:
    return surface_card(
        rx.vstack(
            _viewport_header(
                "Clip para arbitraje",
                "Navega el clip guardado y captura el frame exacto a analizar.",
            ),
            rx.video(
                src=VideoState.video_actual_url,
                width="100%",
                height="auto",
                controls=True,
                preload="metadata",
                custom_attrs={"data-arbitration-player": "true"},
                border_radius="0",
                style={"border": f"2px solid {COLOR_BORDER_DIM}"},
            ),
            spacing="0",
            width="100%",
        ),
        padding="1rem",
    )


# ────────────────────────────────────────────────────────────────────
# ARBITRAJE PANELS
# ────────────────────────────────────────────────────────────────────

def arbitraje_live_panel() -> rx.Component:
    return rx.vstack(
        webrtc_viewport(
            "Arbitraje en vivo",
            "Stream por WebRTC. Guarda los últimos 2 minutos para abrir un clip navegable.",
            VideoState.streaming_preview_webrtc_url,
            VideoState.streaming_preview_mjpeg_url,
        ),
        surface_card(
            rx.hstack(
                app_button(
                    "▸ Guardar 2 min",
                    on_click=VideoState.guardar_clip_arbitraje,
                    variant_kind="primary",
                    disabled=VideoState.live_buffer_saving,
                ),
                app_button(
                    "◉ Analizar frame",
                    on_click=rx.call_script(
                        """(() => {
                            const selector = 'video[data-arbitration-player="true"], video[src*="/videos/"]';
                            const player = document.querySelector(selector);
                            if (!player) {
                                return {
                                    error: "No se encontró un reproductor de arbitraje listo para captura.",
                                };
                            }
                            return {
                                current_time: Number.isFinite(player.currentTime) ? player.currentTime : 0,
                            };
                        })()""",
                        callback=VideoState.capturar_frame_desde_reproductor,
                    ),
                    variant_kind=rx.cond(
                        VideoState.video_actual_url != "",
                        "primary",
                        "default",
                    ),
                    disabled=VideoState.video_actual_url == "",
                ),
                rx.spacer(),
                rx.text(
                    rx.cond(
                        VideoState.video_actual_url != "",
                        "▸ CLIP LISTO PARA ANÁLISIS",
                        "▸ GUARDA UN CLIP O ELIGE UNO DE LA BIBLIOTECA",
                    ),
                    font_family=FONT_MONO,
                    font_size="0.74rem",
                    letter_spacing="0.14em",
                    color=rx.cond(
                        VideoState.video_actual_url != "",
                        COLOR_ACCENT,
                        COLOR_MUTED,
                    ),
                    text_align="right",
                ),
                spacing="3",
                wrap="wrap",
                align="center",
                width="100%",
            ),
        ),
        rx.cond(
            VideoState.video_actual_url != "",
            saved_clip_viewport(),
            surface_card(
                rx.center(
                    rx.text(
                        "NO HAY CLIP SELECCIONADO",
                        font_family=FONT_MONO,
                        font_size="0.82rem",
                        letter_spacing="0.18em",
                        color=COLOR_MUTED,
                    ),
                    min_height="100px",
                ),
            ),
        ),
        spacing="3",
        width="100%",
    )


def analisis_panel() -> rx.Component:
    return surface_card(
        rx.vstack(
            section_title("Análisis", "Resultado del motor de offside"),
            rx.hstack(
                status_chip("Decisión", VideoState.analisis_decision),
                status_chip("Línea de fuera de juego", VideoState.analisis_linea_fuera_juego),
                status_chip("Último defensor", VideoState.analisis_ultimo_defensor),
                status_chip("Dirección de ataque", VideoState.analisis_direccion_ataque),
                spacing="3",
                wrap="wrap",
                width="100%",
            ),
            rx.hstack(
                rx.box(
                    rx.cond(
                        VideoState.frame_actual != "",
                        rx.image(
                            src=VideoState.frame_actual,
                            width="100%",
                            height="auto",
                            style={"border": f"2px solid {COLOR_BORDER_DIM}"},
                        ),
                        rx.center(
                            rx.text(
                                "FRAME ANOTADO",
                                font_family=FONT_MONO,
                                font_size="0.8rem",
                                letter_spacing="0.18em",
                                color=COLOR_MUTED,
                            ),
                            min_height="320px",
                            background=COLOR_BG,
                            border=BORDER_DIM,
                        ),
                    ),
                    flex="2",
                    width="100%",
                ),
                rx.box(
                    rx.cond(
                        VideoState.birds_eye_actual != "",
                        rx.image(
                            src=VideoState.birds_eye_actual,
                            width="100%",
                            height="auto",
                            style={"border": f"2px solid {COLOR_BORDER_DIM}"},
                        ),
                        rx.center(
                            rx.text(
                                "MINIMAPA",
                                font_family=FONT_MONO,
                                font_size="0.8rem",
                                letter_spacing="0.18em",
                                color=COLOR_MUTED,
                            ),
                            min_height="320px",
                            background=COLOR_BG,
                            border=BORDER_DIM,
                        ),
                    ),
                    flex="1",
                    width="100%",
                ),
                spacing="3",
                width="100%",
                align="stretch",
                wrap="wrap",
            ),
            spacing="4",
            width="100%",
        ),
    )


def graph_panel() -> rx.Component:
    return surface_card(
        rx.vstack(
            rx.hstack(
                section_title("Players Offside", "Contador en tiempo real"),
                rx.spacer(),
                rx.box(
                    rx.text(
                        "LIVE",
                        font_family=FONT_MONO,
                        font_size="0.7rem",
                        letter_spacing="0.2em",
                        color=COLOR_BG,
                        font_weight="800",
                    ),
                    padding="0.2rem 0.5rem",
                    background=COLOR_ACCENT,
                ),
                width="100%",
                align="center",
            ),
            rx.center(
                rx.vstack(
                    rx.heading(
                        GraficaState.ultimo_valor,
                        font_family=FONT_DISPLAY,
                        font_size="8rem",
                        font_weight="900",
                        letter_spacing="-0.02em",
                        color=COLOR_ACCENT,
                        line_height="1",
                    ),
                    rx.text(
                        "JUGADORES EN FUERA DE JUEGO",
                        font_family=FONT_MONO,
                        font_size="0.74rem",
                        letter_spacing="0.22em",
                        color=COLOR_MUTED,
                    ),
                    spacing="2",
                    align="center",
                ),
                width="100%",
                padding_y="1rem",
                background=COLOR_BG,
                border=BORDER_DIM,
            ),
            rx.recharts.line_chart(
                rx.recharts.line(
                    data_key="value",
                    stroke=COLOR_ACCENT,
                    stroke_width=3,
                    type_="step",
                    is_animation_active=False,
                    dot=False,
                ),
                rx.recharts.x_axis(data_key="time", stroke=COLOR_MUTED),
                rx.recharts.y_axis(domain=["auto", "auto"], stroke=COLOR_MUTED),
                rx.recharts.cartesian_grid(stroke=COLOR_BORDER_DIM, vertical=False),
                data=GraficaState.datos,
                width="100%",
                height=280,
            ),
            width="100%",
            spacing="4",
        ),
    )
