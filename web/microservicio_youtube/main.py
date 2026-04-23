from __future__ import annotations

import uvicorn

from .api import app, settings


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.listen_host,
        port=settings.listen_port,
    )
