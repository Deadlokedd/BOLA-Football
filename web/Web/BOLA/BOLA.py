import reflex as rx

from .components import fila_categoria
from .state import GraficaState, VideoState

estilos_base = {
    "background": "linear-gradient(180deg, #0a0a0a 0%, #121212 100%)",
    "color": "#f5f5f5",
    "font_family": "system-ui, sans-serif",
}


def header():
    return rx.hstack(
        rx.hstack(
             rx.image(
                src="/logo.png",
                height="110px",
                width="auto",
                cursor="pointer",
                on_click=VideoState.reset_app,  # Mantenido de BOLA.py
            ),
            rx.vstack(
                rx.heading("BOLA", size="6"),
                rx.text(
                    "Basic Offside Line Assistance", font_size="0.8em", opacity="0.6"
                ),
                spacing="0",
            ),
            spacing="3",
            align="center",
        ),
        rx.spacer(),
        # Botones combinados
        rx.button(
            "Grabar",
            on_click=VideoState.iniciar_grabacion,
            color_scheme="red",
            variant="solid",
            radius="full",
            size="3",
        ),
        rx.button(
            "Iniciar YouTube",
            on_click=VideoState.iniciar_streaming_youtube,
            color_scheme="grass",
            variant="solid",
            radius="full",
            size="3",
        ),
        rx.button(
            "Configuración manual", 
            on_click=VideoState.abrir_formulario, 
            color_scheme="green", 
            variant="solid", 
            radius="full", 
            size="3"
        ),
        rx.link(
            rx.button(
                "Ver Gráfica",
                color_scheme="grass",
                variant="soft",
                radius="full",
                size="3",
            ),
            href="/grafica",
        ),
        rx.text("Biblioteca de vídeos", opacity="0.6"),
        width="100%",
        padding="1.5em",
        border_bottom="1px solid rgba(255,255,255,0.05)",
        backdrop_filter="blur(10px)",
        background="rgba(10,10,10,0.7)",
        position="sticky",
        top="0",
        z_index="10",
        align_items="center",
    )


def reproductor():
    return rx.box(
        rx.cond(
            VideoState.video_actual != "",
            rx.vstack(
                # Video player
                rx.video(
                    src=VideoState.video_actual,
                    width="100%",
                    height="auto",
                    controls=True,
                    border_radius="xl",
                    box_shadow="0 20px 60px rgba(0,0,0,0.7)",
                ),
                # Botón para capturar frame
                rx.button(
                    "Capturar frame",
                    on_click=rx.call_script(
                        """(() => {
                            const v = document.querySelector("video");
                            if (!v) {
                                console.log("No se encontró el reproductor");
                                return 0;
                            }
                            console.log("Tiempo actual del video:", v.currentTime);
                            return v.currentTime;
                        })()""",
                        callback=VideoState.capturar_frame,
                    ),
                    size="3",
                ),
                rx.cond(
                    VideoState.frame_listo_para_enviar,
                    rx.button(
                        "Enviar frame",
                        on_click=VideoState.enviar_frame_youtube,
                        size="3",
                        color_scheme="amber",
                        variant="solid",
                    ),
                ),
                # Mostrar el frame capturado
                rx.cond(
                    VideoState.frame_actual != "",
                    rx.image(
                        src=VideoState.frame_actual,
                        width="100%",
                        height="auto",
                        border_radius="xl",
                        box_shadow="0 10px 30px rgba(0,0,0,0.5)",
                    ),
                    rx.text("Aquí aparecerá el frame capturado", opacity=0.6),
                ),
                spacing="3",
            ),
            # Contenido alternativo cuando no hay vídeo
            rx.center(
                rx.vstack(
                    rx.image(src="/logo.png", height="120px", opacity="0.7"),
                    rx.text("Selecciona un vídeo de la biblioteca", opacity=0.6),
                    align="center",
                    spacing="4",
                ),
                height="100%",
            ),
        ),
        width="100%",
        max_width="1100px",
        height="auto",
        background="rgba(255,255,255,0.03)",
        border="1px solid rgba(255,255,255,0.08)",
        border_radius="xl",
        padding="1em",
    )

def formulario_config():
    # Recuperado de BOLA.py
    return rx.cond(
        VideoState.mostrar_formulario,
        rx.center(
            rx.vstack(
                rx.heading("Configuración Manual", size="6", margin_bottom="0.5em"),
                
                rx.vstack(
                    *[
                        rx.hstack(
                            rx.text(label, font_size="0.9em", weight="medium"),
                            rx.input(
                                type="color",
                                value=state_var,
                                on_change=change_handler,
                                style={
                                    "width": "35px", 
                                    "height": "35px", 
                                    "border": "none", 
                                    "cursor": "pointer",
                                    "padding": "0",
                                    "background": "none"
                                }
                            ),
                            width="100%",
                            align_items="center",
                            justify_content="space-between",
                            padding_y="2px",
                        )
                        for label, state_var, change_handler in [
                            ("Equipo A", VideoState.color_equipo_a, VideoState.set_color_equipo_a),
                            ("Equipo B", VideoState.color_equipo_b, VideoState.set_color_equipo_b),
                            ("Portero A", VideoState.color_portero_a, VideoState.set_color_portero_a),
                            ("Portero B", VideoState.color_portero_b, VideoState.set_color_portero_b),
                            ("Árbitro", VideoState.color_arbitro, VideoState.set_color_arbitro),
                        ]
                    ],
                    width="100%",
                    spacing="2",
                ),

                rx.divider(margin_y="1em"),

                rx.hstack(
                    rx.button(
                        "Guardar", 
                        on_click=VideoState.guardar_config, 
                        color_scheme="green", 
                        flex="1"
                    ),
                    rx.button(
                        "Cancelar", 
                        on_click=VideoState.cerrar_formulario, 
                        variant="soft", 
                        color_scheme="red", 
                        flex="1"
                    ),
                    spacing="3",
                    width="100%",
                ),
                
                spacing="4",
                padding="1.5em",
                border_radius="xl",
                box_shadow="0 10px 25px rgba(0,0,0,0.3)",
                background=rx.color_mode_cond(
                    light="white",
                    dark="#1e1e1e",
                ),
                width="350px",
            ),
            position="fixed",
            top="0",
            left="0",
            width="100vw",
            height="100vh",
            background="rgba(0, 0, 0, 0.4)",
            backdrop_filter="blur(8px)",
            z_index="1000",
        ),
    )


def index() -> rx.Component:
    return rx.vstack(
        header(),
        formulario_config(), # Incluido el formulario
        rx.center(
            rx.vstack(
                reproductor(),
                spacing="6",
                padding_top="2em",
                width="100%",
                align="center",
            ),
            width="100%",
        ),
        rx.container(
            rx.vstack(
                rx.heading("Biblioteca", size="6"),
                rx.foreach(VideoState.biblioteca.items(), fila_categoria),
                spacing="7",
                width="100%",
            ),
            size="4",
            padding_y="3em",
        ),
        width="100%",
        min_height="100vh",
        spacing="0",
    )


# --- NUEVA VISTA PARA SMARTWATCH / SMARTPHONE --- (De BOLA2.py)
def vista_grafica() -> rx.Component:
    return rx.center(
        rx.vstack(
            rx.hstack(
                rx.heading("En vivo", size="4", color="#3B6840"),
                rx.spacer(),
                rx.link(
                    rx.button("Volver ", color_scheme="gray", variant="soft", size="2"),
                    href="/",
                ),
                width="100%",
                align_items="center",
                padding_bottom="1em",
            ),
            rx.vstack(
                rx.text("Players Offside", size="2", color="#8a8a8a"),
                rx.heading(
                    GraficaState.ultimo_valor,
                    size="9",
                    color="#f5f5f5",
                ),
                width="100%",
                align="center",
                spacing="1",
                padding_bottom="1em",
            ),
            rx.recharts.line_chart(
                rx.recharts.line(
                    data_key="value",
                    stroke="#3B6840",
                    stroke_width=3,
                    type_="monotone",
                    is_animation_active=False,
                ),
                rx.recharts.x_axis(data_key="time", stroke="#666"),
                rx.recharts.y_axis(domain=["auto", "auto"], stroke="#666"),
                data=GraficaState.datos,
                width="100%",
                height=250,
            ),
            width="100%",
            max_width="800px",
        ),
        width="100vw",
        height="100vh",
        background="#0a0a0a",
        padding="1.5em",
    )


app = rx.App(
    style=estilos_base,
    theme=rx.theme(
        appearance="dark",
        accent_color="grass",
        radius="large",
    ),
)

# Registramos las páginas
app.add_page(index, on_load=VideoState.setup_watchdog)
app.add_page(vista_grafica, route="/grafica", on_load=GraficaState.escuchar_mqtt)
