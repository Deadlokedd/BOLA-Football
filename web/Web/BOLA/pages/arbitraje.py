from __future__ import annotations

import reflex as rx

from ..state import GraficaState, VideoState
from ..ui.shared import (
    BORDER,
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
    nav_header,
    page_column,
    surface_card,
)


class LightboxState(rx.State):
    open: bool = False
    url: str = ""

    @rx.event
    def show(self, url: str):
        if not url:
            return
        self.url = url
        self.open = True

    @rx.event
    def hide(self):
        self.open = False
        self.url = ""


# ────────────────────────────────────────────────────────────────────
# LEFT COLUMN — STREAMING STATUS + PREVIEW + BACK BUTTON
# ────────────────────────────────────────────────────────────────────

def _section_label(text: str) -> rx.Component:
    return rx.text(
        text,
        font_family=FONT_MONO,
        font_size="0.64rem",
        letter_spacing="0.22em",
        color=COLOR_MUTED,
    )


def _status_line(label: str, value, color=COLOR_INK) -> rx.Component:
    return rx.hstack(
        rx.text(
            label,
            font_family=FONT_MONO,
            font_size="0.68rem",
            letter_spacing="0.18em",
            text_transform="uppercase",
            color=COLOR_MUTED,
        ),
        rx.spacer(),
        rx.text(
            value,
            font_family=FONT_DISPLAY,
            font_size="0.92rem",
            font_weight="800",
            letter_spacing="0.04em",
            color=color,
        ),
        width="100%",
        align="center",
        padding="0.55rem 0.75rem",
        background=COLOR_SURFACE,
        border=f"1px solid {COLOR_BORDER_DIM}",
    )


def _metric_cell(label: str, value) -> rx.Component:
    return rx.hstack(
        rx.text(
            label,
            font_family=FONT_MONO,
            font_size="0.52rem",
            letter_spacing="0.18em",
            text_transform="uppercase",
            color=COLOR_MUTED,
            opacity="0.7",
        ),
        rx.spacer(),
        rx.box(
            rx.text(
                value,
                font_family=FONT_MONO,
                font_size="0.68rem",
                font_weight="600",
                letter_spacing="0.02em",
                color=COLOR_MUTED,
                text_align="right",
            ),
            min_width="2.5rem",
        ),
        spacing="2",
        align="center",
        flex="1",
    )


def _streaming_status() -> rx.Component:
    state_color = rx.cond(VideoState.streaming_running, COLOR_ACCENT, COLOR_DANGER)
    state_label = rx.cond(
        VideoState.streaming_running,
        "ENCENDIDO",
        "APAGADO",
    )
    return rx.vstack(
        _section_label("STREAMING"),
        rx.hstack(
            rx.box(
                width="8px",
                height="8px",
                background=state_color,
                style={"border_radius": "50%"},
            ),
            rx.text(
                state_label,
                font_family=FONT_MONO,
                font_size="0.7rem",
                letter_spacing="0.16em",
                color=state_color,
                font_weight="700",
            ),
            spacing="2",
            align="center",
            padding="0.45rem 0.75rem",
            background=COLOR_SURFACE,
            border=f"2px solid {state_color}",
            width="100%",
        ),
        rx.hstack(
            _metric_cell("Resolución", VideoState.streaming_resolucion),
            rx.box(width="1px", height="16px", background=COLOR_BORDER_DIM),
            _metric_cell("FPS", VideoState.streaming_fps),
            width="100%",
            align="center",
            padding="0.28rem 0.55rem",
            background=COLOR_SURFACE,
            border=f"1px solid {COLOR_BORDER_DIM}",
            spacing="2",
        ),
        spacing="2",
        width="100%",
        align="stretch",
    )


def _live_offside_chart() -> rx.Component:
    return rx.vstack(
        rx.hstack(
            _section_label("JUGADORES EN FUERA DE JUEGO"),
            rx.spacer(),
            rx.text(
                GraficaState.ultimo_valor,
                font_family=FONT_DISPLAY,
                font_weight="900",
                font_size="1.4rem",
                color=COLOR_ACCENT,
                line_height="1",
            ),
            width="100%",
            align="center",
        ),
        rx.box(
            rx.recharts.line_chart(
                rx.recharts.line(
                    data_key="value",
                    stroke=COLOR_ACCENT,
                    stroke_width=1,
                    type_="step",
                    is_animation_active=False,
                    dot=False,
                ),
                rx.recharts.x_axis(data_key="time", stroke=COLOR_MUTED, hide=True),
                rx.recharts.y_axis(domain=["auto", "auto"], stroke=COLOR_MUTED, hide=True),
                rx.recharts.cartesian_grid(stroke=COLOR_BORDER_DIM, vertical=False),
                data=GraficaState.datos,
                width="100%",
                height=140,
            ),
            width="100%",
            padding="0.5rem",
            background=COLOR_SURFACE,
            border=f"1px solid {COLOR_BORDER_DIM}",
        ),
        spacing="2",
        width="100%",
        align="stretch",
    )


def _yt_preview() -> rx.Component:
    preview_height = "180px"

    return rx.vstack(
        rx.box(
            rx.cond(
                VideoState.streaming_running,
                rx.cond(
                    VideoState.streaming_preview_output_url != "",
                    rx.image(
                        src=VideoState.streaming_preview_output_url,
                        width="100%",
                        height=preview_height,
                        object_fit="contain",
                        background="#000",
                        style={"border": f"1px solid {COLOR_BORDER_DIM}"},
                    ),
                    rx.cond(
                        VideoState.streaming_preview_mjpeg_url != "",
                        rx.image(
                            src=VideoState.streaming_preview_mjpeg_url,
                            width="100%",
                            height=preview_height,
                            object_fit="contain",
                            background="#000",
                            style={"border": f"1px solid {COLOR_BORDER_DIM}"},
                        ),
                        rx.center(
                            rx.vstack(
                                rx.icon("video-off", size=22, color=COLOR_MUTED),
                                rx.text(
                                    "SIN PREVIEW",
                                    font_family=FONT_MONO,
                                    font_size="0.72rem",
                                    letter_spacing="0.18em",
                                    color=COLOR_MUTED,
                                ),
                                spacing="2",
                                align="center",
                            ),
                            width="100%",
                            height=preview_height,
                            background=COLOR_BG,
                            border=f"1px solid {COLOR_BORDER_DIM}",
                        ),
                    ),
                ),
                rx.center(
                    rx.vstack(
                        rx.icon("triangle-alert", size=22, color=COLOR_DANGER),
                        rx.text(
                            "STREAM NO ACTIVO",
                            font_family=FONT_MONO,
                            font_size="0.72rem",
                            letter_spacing="0.18em",
                            color=COLOR_DANGER,
                            font_weight="700",
                        ),
                        spacing="2",
                        align="center",
                    ),
                    width="100%",
                    height=preview_height,
                    background=COLOR_BG,
                    border=f"2px dashed {COLOR_DANGER}",
                ),
            ),
            width="100%",
        ),
        spacing="2",
        width="100%",
        align="stretch",
    )


def _left_column() -> rx.Component:
    return rx.vstack(
        rx.vstack(
            _streaming_status(),
            _yt_preview(),
            spacing="3",
            width="100%",
            align="stretch",
        ),
        _live_offside_chart(),
        spacing="5",
        width="100%",
        align="stretch",
    )


# ────────────────────────────────────────────────────────────────────
# RIGHT COLUMN — ACTIONS + CLIP ALBUM + CLIP/RESULT VIEWER
# ────────────────────────────────────────────────────────────────────

def _loading_slot(text: str, color: str) -> rx.Component:
    return rx.box(
        rx.hstack(
            rx.box(
                width="8px",
                height="8px",
                background=color,
                style={"animation": "pulse 1s infinite"},
                flex_shrink="0",
            ),
            rx.text(
                text,
                font_family=FONT_DISPLAY,
                font_weight="800",
                font_size="0.76rem",
                letter_spacing="0.14em",
                text_transform="uppercase",
                color=color,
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
        border=f"2px solid {color}",
        background="transparent",
        display="flex",
        align_items="center",
        box_sizing="border-box",
    )


def _action_buttons() -> rx.Component:
    clip_ready = VideoState.video_actual_url != ""
    return rx.vstack(
        _section_label("ACCIONES"),
        # GUARDAR CLIP — fixed-height wrapper swaps button ↔ loading
        rx.box(
            rx.cond(
                VideoState.live_buffer_saving,
                _loading_slot("GUARDANDO…", COLOR_ACCENT),
                app_button(
                    rx.hstack(
                        rx.icon("save", size=16),
                        rx.text(
                            "GUARDAR CLIP",
                            font_family=FONT_DISPLAY,
                            font_weight="900",
                            font_size="0.76rem",
                            letter_spacing="0.14em",
                        ),
                        spacing="2",
                        align="center",
                        justify="center",
                    ),
                    on_click=VideoState.guardar_clip_arbitraje,
                    variant_kind="primary",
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
            height="1.8rem",
        ),
        # ANALIZAR FRAME — fixed-height wrapper, inactive = no hover, no pointer
        rx.box(
            rx.cond(
                VideoState.frame_analyzing,
                _loading_slot("ANALIZANDO…", COLOR_DANGER),
                rx.cond(
                    clip_ready,
                    app_button(
                        rx.hstack(
                            rx.icon("search", size=16),
                            rx.text(
                                "ANALIZAR FRAME",
                                font_family=FONT_DISPLAY,
                                font_weight="900",
                                font_size="0.76rem",
                                letter_spacing="0.14em",
                            ),
                            spacing="2",
                            align="center",
                            justify="center",
                        ),
                        on_click=rx.call_script(
                            """(() => {
                                const player = document.querySelector('video.arbitration-video-player, .arbitration-video-player video')
                                    || document.querySelector('video[src*="/videos/"]');
                                if (!player) {
                                    return { error: "No se encontró un reproductor listo para captura." };
                                }
                                return {
                                    current_time: Number.isFinite(player.currentTime) ? player.currentTime : 0,
                                };
                            })()""",
                            callback=VideoState.capturar_frame_desde_reproductor,
                        ),
                        variant_kind="default",
                        width="100%",
                        height="100%",
                        padding="0 1.1rem",
                        _hover={
                            "background": COLOR_INK,
                            "color": COLOR_BG,
                            "border": f"2px solid {COLOR_INK}",
                            "transform": "translate(-2px, -2px)",
                            "box_shadow": f"4px 4px 0 {COLOR_DANGER}",
                        },
                    ),
                    # Inactive state: looks like a button but no interaction
                    rx.box(
                        rx.hstack(
                            rx.icon("search", size=16, color=COLOR_MUTED),
                            rx.text(
                                "ANALIZAR FRAME",
                                font_family=FONT_DISPLAY,
                                font_weight="800",
                                font_size="0.76rem",
                                letter_spacing="0.14em",
                                text_transform="uppercase",
                                color=COLOR_MUTED,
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
                        border=f"2px solid {COLOR_BORDER_DIM}",
                        background="transparent",
                        display="flex",
                        align_items="center",
                        box_sizing="border-box",
                        opacity="0.42",
                        cursor="default",
                    ),
                ),
            ),
            width="100%",
            height="1.8rem",
        ),
        spacing="3",
        width="100%",
        align="stretch",
    )


def _action_status() -> rx.Component:
    return rx.cond(
        VideoState.live_buffer_saving,
        rx.hstack(
            rx.box(
                width="8px",
                height="8px",
                background=COLOR_ACCENT,
                style={"animation": "pulse 1s infinite"},
            ),
            rx.text(
                "GUARDANDO CLIP…",
                font_family=FONT_MONO,
                font_size="0.74rem",
                letter_spacing="0.18em",
                color=COLOR_ACCENT,
                font_weight="700",
            ),
            spacing="2",
            align="center",
        ),
        rx.cond(
            VideoState.ui_status_message != "",
            rx.text(
                VideoState.ui_status_message,
                font_family=FONT_MONO,
                font_size="0.74rem",
                color=COLOR_INK,
                opacity="0.78",
            ),
            rx.box(height="0.5rem"),
        ),
    )


def _clip_square(ruta_video: rx.Var[str], idx: rx.Var[int]) -> rx.Component:
    is_selected = VideoState.video_actual_url.contains(ruta_video.split("/")[-1])
    return rx.box(
        rx.center(
            rx.text(
                (idx + 1).to_string(),
                font_family=FONT_DISPLAY,
                font_weight="900",
                font_size="1.1rem",
                color=COLOR_INK,
                line_height="1",
            ),
            width="100%",
            height="100%",
        ),
        rx.cond(
            is_selected,
            rx.box(
                rx.icon("x", size=10, color=COLOR_BG),
                on_click=[rx.stop_propagation, VideoState.borrar_clip(ruta_video)],
                position="absolute",
                top="-7px",
                right="-7px",
                width="14px",
                height="14px",
                background=COLOR_DANGER,
                display="flex",
                align_items="center",
                justify_content="center",
                cursor="pointer",
                z_index="10",
                _hover={"background": "#ff0000"},
            ),
            rx.box(),
        ),
        on_click=[rx.stop_propagation, VideoState.seleccionar_video(ruta_video)],
        cursor="pointer",
        position="relative",
        width="56px",
        height="56px",
        background=COLOR_SURFACE,
        border=rx.cond(
            is_selected,
            f"2px solid {COLOR_ACCENT}",
            f"2px solid {COLOR_BORDER_DIM}",
        ),
        transform=rx.cond(is_selected, "translate(-2px, -2px)", "translate(0,0)"),
        box_shadow=rx.cond(is_selected, f"3px 3px 0 {COLOR_ACCENT}", "none"),
        transition="all 0.12s ease",
        _hover={
            "border": f"2px solid {COLOR_ACCENT}",
            "transform": "translate(-2px, -2px)",
            "box_shadow": f"3px 3px 0 {COLOR_ACCENT}",
        },
    )


def _clips_category(item) -> rx.Component:
    return rx.hstack(
        rx.foreach(item[1], _clip_square),
        spacing="3",
        wrap="wrap",
    )


def _clips_album() -> rx.Component:
    return rx.vstack(
        rx.hstack(
            _section_label("CLIPS GUARDADOS"),
            width="100%",
            align="center",
        ),
        rx.box(
            rx.hstack(
                rx.foreach(VideoState.biblioteca.items(), _clips_category),
                spacing="3",
                wrap="wrap",
                align="center",
            ),
            on_click=VideoState.deseleccionar_video,
            cursor="default",
            width="100%",
            padding="0.75rem",
            background=COLOR_SURFACE,
            border=f"1px solid {COLOR_BORDER_DIM}",
            flex="1",
            min_height="0",
        ),
        spacing="2",
        width="100%",
        height="100%",
        align="stretch",
    )


_THUMB_SIZE = "56px"


def _empty_slot() -> rx.Component:
    return rx.box(
        width=_THUMB_SIZE,
        height=_THUMB_SIZE,
        flex_shrink="0",
        background=COLOR_SURFACE,
        border=f"2px dashed {COLOR_BORDER_DIM}",
        opacity="0.4",
    )


def _analysis_thumbnail(item, idx) -> rx.Component:
    is_selected = VideoState.selected_analysis_index == idx
    return rx.box(
        rx.image(
            src=item["frame"],
            width="100%",
            height="100%",
            object_fit="cover",
        ),
        rx.box(
            rx.text(
                "#" + (idx + 1).to_string(),
                font_family=FONT_DISPLAY,
                font_weight="900",
                font_size="0.62rem",
                color=COLOR_BG,
                line_height="1",
            ),
            position="absolute",
            bottom="3px",
            left="3px",
            padding="1px 4px",
            background=COLOR_DANGER,
        ),
        rx.cond(
            is_selected,
            rx.box(
                rx.icon("x", size=10, color=COLOR_BG),
                on_click=[rx.stop_propagation, VideoState.borrar_analisis(idx)],
                position="absolute",
                top="-7px",
                right="-7px",
                width="14px",
                height="14px",
                background=COLOR_DANGER,
                display="flex",
                align_items="center",
                justify_content="center",
                cursor="pointer",
                z_index="10",
                _hover={"background": "#ff0000"},
            ),
            rx.box(),
        ),
        on_click=[rx.stop_propagation, VideoState.seleccionar_analisis(idx)],
        cursor="pointer",
        position="relative",
        width=_THUMB_SIZE,
        height=_THUMB_SIZE,
        flex_shrink="0",
        background=COLOR_SURFACE,
        border=rx.cond(
            is_selected,
            f"2px solid {COLOR_DANGER}",
            f"2px solid {COLOR_BORDER_DIM}",
        ),
        transform=rx.cond(is_selected, "translate(-2px, -2px)", "translate(0,0)"),
        box_shadow=rx.cond(is_selected, f"3px 3px 0 {COLOR_DANGER}", "none"),
        transition="all 0.12s ease",
        _hover={
            "border": f"2px solid {COLOR_DANGER}",
            "transform": "translate(-2px, -2px)",
            "box_shadow": f"3px 3px 0 {COLOR_DANGER}",
        },
    )


def _analysis_row() -> rx.Component:
    return rx.hstack(
        rx.vstack(
            rx.text(
                "FRAMES",
                font_family=FONT_MONO,
                font_size="0.62rem",
                letter_spacing="0.18em",
                color=COLOR_MUTED,
                line_height="1.2",
            ),
            rx.text(
                "ANALIZADOS",
                font_family=FONT_MONO,
                font_size="0.62rem",
                letter_spacing="0.18em",
                color=COLOR_MUTED,
                line_height="1.2",
            ),
            spacing="0",
            align="start",
            flex_shrink="0",
        ),
        rx.box(
            rx.cond(
                VideoState.analysis_history.length() > 0,
                rx.hstack(
                    rx.foreach(VideoState.analysis_history, _analysis_thumbnail),
                    spacing="2",
                    align="center",
                ),
                rx.box(
                    display="flex",
                    align_items="center",
                    justify_content="flex-start",
                    width="100%",
                    height=_THUMB_SIZE,
                ),
            ),
            on_click=VideoState.volver_al_video,
            cursor="default",
            width="100%",
            padding="0.75rem",
            background=COLOR_SURFACE,
            border=f"1px solid {COLOR_BORDER_DIM}",
            overflow_x="auto",
            flex="1",
            min_width="0",
        ),
        spacing="4",
        align="center",
        width="100%",
    )


def _annotation_row(label: str, value) -> rx.Component:
    return rx.hstack(
        rx.text(
            label,
            font_family=FONT_MONO,
            font_size="0.56rem",
            letter_spacing="0.18em",
            text_transform="uppercase",
            color=COLOR_MUTED,
        ),
        rx.spacer(),
        rx.text(
            value,
            font_family=FONT_DISPLAY,
            font_size="0.72rem",
            font_weight="800",
            letter_spacing="0.04em",
            color=COLOR_INK,
            text_align="right",
        ),
        width="100%",
        align="center",
        padding="0.3rem 0.55rem",
        background=COLOR_SURFACE,
        border=f"1px solid {COLOR_BORDER_DIM}",
    )


def _video_view() -> rx.Component:
    clip_loaded = VideoState.video_actual_url != ""
    return rx.box(
        rx.cond(
            clip_loaded,
            rx.el.video(
                src=VideoState.video_actual_url,
                class_name="arbitration-video-player",
                controls=True,
                preload="metadata",
                style={
                    "display": "block",
                    "width": "100%",
                    "height": "100%",
                    "background": "#000",
                    "object-fit": "contain",
                },
            ),
            rx.center(
                rx.vstack(
                    rx.icon("film", size=30, color=COLOR_MUTED),
                    rx.text(
                        "SIN CLIP SELECCIONADO",
                        font_family=FONT_MONO,
                        font_size="0.82rem",
                        letter_spacing="0.18em",
                        color=COLOR_MUTED,
                    ),
                    spacing="3",
                    align="center",
                ),
                width="100%",
                height="100%",
            ),
        ),
        width="100%",
        height="100%",
        background=COLOR_BG,
    )


def _analysis_view() -> rx.Component:
    is_offside_decision = VideoState.current_displayed_decision == "Fuera de juego"
    decision_color = rx.cond(is_offside_decision, COLOR_DANGER, COLOR_ACCENT)

    main_image = rx.box(
        rx.cond(
            VideoState.current_displayed_frame != "",
            rx.image(
                src=VideoState.current_displayed_frame,
                id="arbitration-analysis-image",
                width="100%",
                height="100%",
                object_fit="contain",
                background=COLOR_BG,
            ),
            rx.center(
                rx.text(
                    "SIN FRAME",
                    font_family=FONT_MONO,
                    font_size="0.82rem",
                    letter_spacing="0.18em",
                    color=COLOR_MUTED,
                ),
                width="100%",
                height="100%",
            ),
        ),
        position="relative",
        flex="3",
        min_width="0",
        height="100%",
        background=COLOR_BG,
        border=f"1px solid {COLOR_BORDER_DIM}",
        cursor=rx.cond(VideoState.current_displayed_frame != "", "pointer", "default"),
        on_click=LightboxState.show(VideoState.current_displayed_frame),
    )

    birds_eye_box = rx.box(
        rx.cond(
            VideoState.current_displayed_birds_eye != "",
            rx.image(
                src=VideoState.current_displayed_birds_eye,
                width="100%",
                height="100%",
                object_fit="contain",
                background=COLOR_BG,
            ),
            rx.center(
                rx.text(
                    "MINIMAPA 2D",
                    font_family=FONT_MONO,
                    font_size="0.64rem",
                    letter_spacing="0.18em",
                    color=COLOR_MUTED,
                ),
                width="100%",
                height="100%",
            ),
        ),
        width="100%",
        height="130px",
        flex_shrink="0",
        background=COLOR_BG,
        border=f"1px solid {COLOR_BORDER_DIM}",
        cursor=rx.cond(VideoState.current_displayed_birds_eye != "", "pointer", "default"),
        on_click=LightboxState.show(VideoState.current_displayed_birds_eye),
    )

    decision_banner = rx.box(
        rx.text(
            VideoState.current_displayed_decision,
            font_family=FONT_DISPLAY,
            font_weight="900",
            font_size="0.82rem",
            letter_spacing="0.08em",
            text_transform="uppercase",
            color=COLOR_BG,
            text_align="center",
        ),
        width="100%",
        padding="0.45rem 0.6rem",
        background=decision_color,
    )

    side_panel = rx.vstack(
        birds_eye_box,
        decision_banner,
        _annotation_row("Confianza", VideoState.current_displayed_confianza),
        _annotation_row("Jug. offside", VideoState.current_displayed_offside_count),
        _annotation_row("Instante", VideoState.current_displayed_tiempo),
        spacing="1",
        width="260px",
        flex_shrink="0",
        align="stretch",
        height="100%",
        overflow_y="auto",
    )

    return rx.box(
        rx.box(
            rx.icon("x", size=16, color=COLOR_BG),
            position="absolute",
            top="8px",
            right="8px",
            padding="0.4rem",
            background=COLOR_INK,
            cursor="pointer",
            on_click=VideoState.volver_al_video,
            z_index="5",
            _hover={"background": COLOR_DANGER},
        ),
        rx.hstack(
            main_image,
            side_panel,
            spacing="3",
            align="stretch",
            width="100%",
            height="100%",
        ),
        position="relative",
        width="100%",
        height="100%",
        background=COLOR_BG,
    )


def _main_display() -> rx.Component:
    viewing_analysis = VideoState.selected_analysis_index >= 0
    return rx.box(
        _lightbox(),
        rx.cond(viewing_analysis, _analysis_view(), _video_view()),
        position="relative",
        width="100%",
        height="460px",
        background=COLOR_BG,
        overflow="hidden",
        flex="1",
        min_width="0",
    )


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


def _clip_header() -> rx.Component:
    viewing_analysis = VideoState.selected_analysis_index >= 0
    badge_bg = rx.cond(viewing_analysis, COLOR_DANGER, COLOR_ACCENT)
    badge_text = rx.cond(viewing_analysis, "FRAME", "CLIP")
    title_text = rx.cond(viewing_analysis, "Análisis de jugada", "Preview de vídeo")
    return rx.hstack(
        rx.box(
            rx.text(
                badge_text,
                font_family=FONT_MONO,
                font_size="0.62rem",
                letter_spacing="0.2em",
                color=COLOR_BG,
                font_weight="800",
            ),
            padding="0.16rem 0.4rem",
            background=badge_bg,
        ),
        rx.heading(
            title_text,
            font_family=FONT_DISPLAY,
            font_weight="900",
            font_size="1.1rem",
            letter_spacing="0.06em",
            text_transform="uppercase",
            color=COLOR_INK,
        ),
        spacing="3",
        align="center",
        padding="0 0.1rem 0.6rem 0.1rem",
    )


def _clip_panel() -> rx.Component:
    return surface_card(
        rx.vstack(
            rx.box(
                _clip_header(),
                padding="0.9rem 0.9rem 0 0.9rem",
                width="100%",
            ),
            rx.box(
                _main_display(),
                padding="0 0.9rem 0.9rem 0.9rem",
                width="100%",
            ),
            spacing="0",
            width="100%",
        ),
        padding="0",
    )


def _right_column() -> rx.Component:
    return rx.vstack(
        rx.grid(
            rx.box(_action_buttons(), width="100%", height="100%"),
            rx.box(_clips_album(), width="100%", height="100%"),
            grid_template_columns=rx.breakpoints(initial="1fr", md="minmax(220px, 280px) 1fr"),
            spacing="4",
            width="100%",
            align="stretch",
        ),
        _clip_panel(),
        _analysis_row(),
        spacing="4",
        width="100%",
        align="stretch",
    )


# ────────────────────────────────────────────────────────────────────
# PAGE
# ────────────────────────────────────────────────────────────────────

def arbitraje_page() -> rx.Component:
    return rx.box(
        rx.vstack(
            nav_header("/arbitraje"),
            page_column(
                rx.grid(
                    _left_column(),
                    _right_column(),
                    grid_template_columns=rx.breakpoints(initial="1fr", lg="3fr 7fr"),
                    spacing="5",
                    width="100%",
                    align="start",
                ),
            ),
        ),
        width="100%",
        min_height="100vh",
        on_mount=[
            VideoState.start_live_sync,
            VideoState.load_persisted_analysis_history,
            GraficaState.start_graph_sync,
        ],
        on_unmount=[VideoState.stop_live_sync, GraficaState.stop_graph_sync],
    )
