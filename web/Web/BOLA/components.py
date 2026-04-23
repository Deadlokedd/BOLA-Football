import reflex as rx
from .state import VideoState


COLOR_BG = "#0a0a0a"
COLOR_SURFACE = "#111111"
COLOR_INK = "#f5f5f0"
COLOR_MUTED = "#7a7a74"
COLOR_ACCENT = "#c6ff3d"
COLOR_BORDER_DIM = "#2a2a2a"

FONT_DISPLAY = "'Space Grotesk', 'Archivo Black', 'Inter', sans-serif"
FONT_MONO = "'JetBrains Mono', 'IBM Plex Mono', 'Courier New', monospace"


def video_card(ruta_video: rx.Var[str]):
    nombre_archivo = ruta_video.split("/")[-1]

    return rx.box(
        rx.vstack(
            rx.hstack(
                rx.icon("play", size=14, color=COLOR_ACCENT),
                rx.text(
                    "CLIP",
                    font_family=FONT_MONO,
                    font_size="0.62rem",
                    letter_spacing="0.22em",
                    color=COLOR_MUTED,
                ),
                spacing="2",
                align="center",
                width="100%",
            ),
            rx.spacer(),
            rx.text(
                nombre_archivo,
                font_family=FONT_MONO,
                font_size="0.78rem",
                font_weight="700",
                color=COLOR_INK,
                truncate=True,
                width="100%",
                line_height="1.35",
            ),
            align="start",
            spacing="2",
            width="100%",
            height="100%",
        ),
        on_click=VideoState.seleccionar_video(ruta_video),
        cursor="pointer",
        width="188px",
        min_height="108px",
        padding="0.85rem",
        background=COLOR_SURFACE,
        border=f"2px solid {COLOR_BORDER_DIM}",
        border_radius="0",
        transition="all 0.12s ease",
        _hover={
            "transform": "translate(-3px, -3px)",
            "border": f"2px solid {COLOR_ACCENT}",
            "box_shadow": f"3px 3px 0 {COLOR_ACCENT}",
        },
    )


def fila_categoria(item):
    nombre_cat = item[0]
    lista_vids = item[1]

    return rx.vstack(
        rx.hstack(
            rx.box(
                width="8px",
                height="18px",
                background=COLOR_ACCENT,
            ),
            rx.heading(
                nombre_cat,
                font_family=FONT_DISPLAY,
                font_weight="900",
                font_size="1rem",
                letter_spacing="0.12em",
                text_transform="uppercase",
                color=COLOR_INK,
            ),
            spacing="2",
            align="center",
        ),
        rx.scroll_area(
            rx.hstack(
                rx.foreach(lista_vids, video_card),
                spacing="3",
                padding="0.5rem 0.1rem 0.5rem 0.1rem",
            ),
            scrollbars="horizontal",
            style={"width": "100%"},
        ),
        width="100%",
        align_items="start",
        spacing="2",
    )
