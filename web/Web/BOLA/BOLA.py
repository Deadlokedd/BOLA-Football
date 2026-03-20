import reflex as rx

from .components import fila_categoria
from .state import VideoState, GraficaState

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
        # --- BOTONES DE ACCIÓN Y NAVEGACIÓN ---
        rx.button(
            "Grabar",
            on_click=VideoState.iniciar_grabacion,
            color_scheme="red",
            variant="solid",
            radius="full",
            size="3",
        ),
        # Nuevo botón para ir a la gráfica
        rx.link(
            rx.button(
                "Ver Gráfica 📈",
                color_scheme="grass",
                variant="soft",
                radius="full",
                size="3",
            ),
            href="/grafica",
        ),
        # --------------------------------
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
                rx.video(
                    src=VideoState.video_actual,
                    width="100%",
                    height="auto",
                    controls=True,
                    border_radius="xl",
                    box_shadow="0 20px 60px rgba(0,0,0,0.7)",
                ),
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


def index() -> rx.Component:
    return rx.vstack(
        header(),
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

# --- NUEVA VISTA PARA SMARTWATCH / SMARTPHONE ---
def vista_grafica() -> rx.Component:
    return rx.center(
        rx.vstack(
            # Header minimalista para la gráfica
            rx.hstack(
                rx.heading("En vivo", size="4", color="#3B6840"),
                rx.spacer(),
                # Botón de retorno al inicio
                rx.link(
                    rx.button("Volver 🏠", color_scheme="gray", variant="soft", size="2"),
                    href="/",
                ),
                width="100%",
                align_items="center",
                padding_bottom="1em"
            ),
            # Gráfica
            rx.recharts.line_chart(
                rx.recharts.line(
                    data_key="valor", 
                    stroke="#3B6840", 
                    stroke_width=3,
                    type_="monotone",
                    is_animation_active=False # Necesario para que la ventana móvil fluya
                ),
                rx.recharts.x_axis(data_key="tiempo", stroke="#666"), 
                rx.recharts.y_axis(domain=["auto", "auto"], stroke="#666"),
                
                data=GraficaState.datos,
                width="100%",
                height=250, # Altura adaptada a pantallas pequeñas
            ),
            width="100%",
            max_width="800px", # Limita el ancho por si lo abren en PC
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

# Página de la gráfica que lanza el listener MQTT al cargar
app.add_page(vista_grafica, route="/grafica", on_load=GraficaState.escuchar_mqtt)