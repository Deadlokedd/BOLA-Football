"""CLI entry point for the offside-detection workflow."""

from __future__ import annotations

import argparse

from .app.logging import configure_logging
from .app.workflow import run


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the offside workflow UI.",
    )
    parser.add_argument(
        "--nlc",
        "--no-lens-correction",
        action="store_true",
        help="Use raw frames without undistorting the camera image.",
    )
    return parser


def main() -> None:
    """Run the application with the default local logging setup."""
    args = _build_parser().parse_args()
    configure_logging()
    run(apply_lens_correction=not args.nlc)


if __name__ == "__main__":
    main()
