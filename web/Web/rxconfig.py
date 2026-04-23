import os

import reflex as rx

config = rx.Config(
    app_name="BOLA",
    backend_port=int(os.getenv("REFLEX_BACKEND_PORT", "9095")),
    frontend_port=int(os.getenv("REFLEX_FRONTEND_PORT", "9094")),
    plugins=[
        rx.plugins.SitemapPlugin(),
        rx.plugins.TailwindV4Plugin(),
    ],
)
