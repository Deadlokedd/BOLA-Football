"""Load intrinsic camera calibration files from disk."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..domain.models import CameraIntrinsics


def load_camera_intrinsics(path: str | Path) -> CameraIntrinsics:
    """Load a camera calibration file in NPZ or OpenCV YAML format."""
    resolved_path = Path(path).expanduser().resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Camera calibration file not found: {resolved_path}")

    suffix = resolved_path.suffix.lower()
    if suffix == ".npz":
        return _load_camera_intrinsics_npz(resolved_path)
    if suffix in {".yaml", ".yml"}:
        return _load_camera_intrinsics_yaml(resolved_path)
    raise ValueError(
        f"Unsupported camera calibration format {resolved_path.suffix!r} for {resolved_path}"
    )


def _load_camera_intrinsics_npz(path: Path) -> CameraIntrinsics:
    with np.load(path, allow_pickle=True) as data:
        camera_matrix = _require_array(data, "camera_matrix")
        dist_coeffs = _first_available_array(data, ("dist_coeffs", "dist_coefficients"))
        image_width = int(_first_available_scalar(data, ("image_width",)))
        image_height = int(_first_available_scalar(data, ("image_height",)))

    return CameraIntrinsics(
        camera_matrix=_normalise_camera_matrix(camera_matrix),
        dist_coeffs=_normalise_dist_coeffs(dist_coeffs),
        image_width=image_width,
        image_height=image_height,
        source_path=str(path),
    )


def _load_camera_intrinsics_yaml(path: Path) -> CameraIntrinsics:
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise RuntimeError(f"Could not open camera calibration YAML: {path}")
    try:
        camera_matrix = storage.getNode("camera_matrix").mat()
        if camera_matrix is None:
            raise KeyError("camera_matrix")

        dist_coeffs = storage.getNode("dist_coefficients").mat()
        if dist_coeffs is None:
            dist_coeffs = storage.getNode("dist_coeffs").mat()
        if dist_coeffs is None:
            raise KeyError("dist_coefficients")

        image_width = int(storage.getNode("image_width").real())
        image_height = int(storage.getNode("image_height").real())
    finally:
        storage.release()

    return CameraIntrinsics(
        camera_matrix=_normalise_camera_matrix(camera_matrix),
        dist_coeffs=_normalise_dist_coeffs(dist_coeffs),
        image_width=image_width,
        image_height=image_height,
        source_path=str(path),
    )


def _require_array(data: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    if key not in data:
        raise KeyError(f"Missing {key!r} in camera calibration file.")
    return np.asarray(data[key], dtype=np.float64)


def _first_available_array(
    data: np.lib.npyio.NpzFile,
    keys: tuple[str, ...],
) -> np.ndarray:
    for key in keys:
        if key in data:
            return np.asarray(data[key], dtype=np.float64)
    raise KeyError(f"Missing any of {keys!r} in camera calibration file.")


def _first_available_scalar(
    data: np.lib.npyio.NpzFile,
    keys: tuple[str, ...],
) -> float:
    for key in keys:
        if key in data:
            return float(np.asarray(data[key]).item())
    raise KeyError(f"Missing any of {keys!r} in camera calibration file.")


def _normalise_camera_matrix(camera_matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"camera_matrix must have shape (3, 3), got {matrix.shape!r}")
    return matrix


def _normalise_dist_coeffs(dist_coeffs: np.ndarray) -> np.ndarray:
    coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(1, -1)
    if coeffs.shape[1] < 4:
        raise ValueError(
            f"dist_coeffs must contain at least 4 coefficients, got shape {coeffs.shape!r}"
        )
    return coeffs
