"""CLI entry point for the offside-detection workflow."""

from __future__ import annotations

import argparse

from .app.debug_player_data import run_player_debug
from .app.debug_run import run_debug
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
    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Run vision headless and dump intermediate PNGs "
            "(homography lines, team clustering, pose projection, etc.) "
            "to data/results/debug/. Requires cached pitch pairs."
        ),
    )
    parser.add_argument(
        "--debug-players",
        action="store_true",
        help=(
            "Run vision headless and save per-player data to "
            "data/results/debug/player_data/: bbox crop PNGs, "
            "3D pose CSV (H36M), 2D body17 CSV, and ground-projection CSV."
        ),
    )
    return parser


def main() -> None:
    """Run the application with the default local logging setup."""
    args = _build_parser().parse_args()
    configure_logging()
    if args.debug:
        run_debug(apply_lens_correction=not args.nlc)
        return
    if args.debug_players:
        run_player_debug(apply_lens_correction=not args.nlc)
        return
    run(apply_lens_correction=not args.nlc)


if __name__ == "__main__":
    main()
