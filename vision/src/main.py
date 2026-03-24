"""CLI entry point for the offside-detection workflow."""

from __future__ import annotations

from .app.logging import configure_logging
from .app.workflow import run


def main() -> None:
    """Run the application with the default local logging setup."""
    configure_logging()
    run()


if __name__ == "__main__":
    main()
