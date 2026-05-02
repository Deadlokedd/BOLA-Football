import reflex as rx

from .pages.calibracion import calibracion_page
from .pages.arbitraje import arbitraje_page
from .pages.home import home_page
from .ui.shared import COLOR_ACCENT, COLOR_BG, COLOR_INK, estilos_base


_STYLESHEETS = [
    "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Archivo+Black&family=JetBrains+Mono:wght@400;500;700&display=swap",
]

_GLOBAL_STYLE = {
    **estilos_base,
    "body": {"background": COLOR_BG, "color": COLOR_INK},
    "*::-webkit-scrollbar": {"height": "10px", "width": "10px"},
    "*::-webkit-scrollbar-track": {"background": COLOR_BG},
    "*::-webkit-scrollbar-thumb": {"background": COLOR_ACCENT, "border_radius": "0"},
    "@keyframes pulse": {
        "0%, 100%": {"opacity": "1"},
        "50%": {"opacity": "0.3"},
    },
    "@keyframes pageEnter": {
        "0%": {"opacity": "0", "transform": "translateY(18px)"},
        "100%": {"opacity": "1", "transform": "translateY(0)"},
    },
    "@keyframes glowPulse": {
        "0%, 100%": {
            "box-shadow": "0 0 14px rgba(198,255,61,0.55), 0 0 28px rgba(198,255,61,0.25)",
        },
        "50%": {
            "box-shadow": "0 0 30px rgba(198,255,61,1), 0 0 60px rgba(198,255,61,0.55), 0 0 90px rgba(198,255,61,0.2)",
        },
    },
}

app = rx.App(
    head_components=[
        rx.el.link(rel="icon", type_="image/png", href="/icon.png"),
    ],
    style=_GLOBAL_STYLE,
    stylesheets=_STYLESHEETS,
    theme=rx.theme(
        appearance="dark",
        accent_color="lime",
        gray_color="mauve",
        radius="none",
    ),
)

app.add_page(home_page, route="/", title="BOLA")
app.add_page(calibracion_page, route="/calibracion", title="BOLA Calibración")
app.add_page(arbitraje_page, route="/arbitraje", title="BOLA Arbitraje")
