"""Utility functions for file I/O."""

import json
import cv2
import shutil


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


def serialize_results(results):
    """Convert numpy arrays to lists for JSON serialization."""
    import numpy as np
    
    out = []
    for r in results:
        entry = {}
        for key, val in r.items():
            if isinstance(val, np.ndarray):
                entry[key] = val.tolist()
            elif isinstance(val, dict):
                entry[key] = {
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in val.items()
                }
            else:
                entry[key] = val
        out.append(entry)
    return out
