"""Path helpers for local project execution."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent

IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "images"
VIDEOS_DIR = PROJECT_ROOT / "data" / "raw" / "videos"
PRELOAD_DIR = PROJECT_ROOT / "data" / "preload"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
RESULTS_IMAGES_DIR = RESULTS_DIR / "images"
RESULTS_DEBUG_IMAGES_DIR = RESULTS_IMAGES_DIR / "debug"
RESULTS_JSON_DIR = RESULTS_DIR / "json"
