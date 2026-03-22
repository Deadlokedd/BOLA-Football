"""Utility functions for file I/O."""

import json
import cv2
import shutil
import numpy as np


def clean_dirs(*dirs):
    """Remove and recreate directories to start fresh."""
    for d in dirs:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)


def save_img(image, path, filename):
    """Save image to disk."""
    full_path = path / filename
    cv2.imwrite(str(full_path), image)


def save_json(data, path, filename):
    """Save a JSON-serializable object to disk."""
    full_path = path / filename
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path):
    """Load a JSON file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def serialize_results(results: list[dict]) -> list[dict]:
    """Convierte arrays numpy a tipos Python nativos para serialización JSON."""
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj

    return [convert(r) for r in results]
