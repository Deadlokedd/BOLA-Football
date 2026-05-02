"""Path helpers for local project execution."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent

CAMERA_DIR = PROJECT_ROOT / "data" / "camera"
CAMERA_INTRINSICS_PATH = CAMERA_DIR / "camera_calibration.npz"
VIDEOS_DIR = PROJECT_ROOT / "data" / "raw" / "videos"
PRELOAD_DIR = PROJECT_ROOT / "data" / "preload"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
RESULTS_IMAGES_DIR = RESULTS_DIR / "images"
RESULTS_JSON_DIR = RESULTS_DIR / "json"
