"""Camera calibration helpers."""

from __future__ import annotations

import cv2
import numpy as np

from .models import CameraCalibration, PitchPair


def calculate_homography(
    image_points: np.ndarray,
    pitch_points: np.ndarray,
) -> np.ndarray:
    """Compute the homography from image pixels to pitch coordinates."""
    homography, _ = cv2.findHomography(image_points, pitch_points)
    if homography is None:
        raise RuntimeError("Could not compute a homography from the selected points.")
    return homography


def transform_point(homography: np.ndarray, pixel_uv: np.ndarray) -> np.ndarray:
    """Warp a single pixel point through a homography."""
    point = np.array([[pixel_uv]], dtype=np.float32)
    return cv2.perspectiveTransform(point, homography)[0, 0]


def compute_camera_center(
    image_points: np.ndarray,
    pitch_points: np.ndarray,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Estimate the camera ground footprint through solvePnP."""
    camera_matrix = np.array(
        [
            [image_width, 0, image_width / 2.0],
            [0, image_height, image_height / 2.0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )

    object_points_3d = np.pad(pitch_points, ((0, 0), (0, 1))).astype(np.float64)
    image_points = np.asarray(image_points, dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        object_points_3d,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        raise RuntimeError("Could not estimate the camera centre from the pitch pairs.")

    rotation_matrix, _ = cv2.Rodrigues(rvec)
    return (-rotation_matrix.T @ tvec).flatten()[:2]


def build_camera_calibration(
    image_points: np.ndarray,
    pitch_points: np.ndarray,
    image_width: int,
    image_height: int,
    pitch_pairs: list[PitchPair] | None = None,
) -> CameraCalibration:
    """Build the calibration bundle used by the processing pipeline."""
    homography = calculate_homography(image_points, pitch_points)
    camera_center = compute_camera_center(
        image_points=image_points,
        pitch_points=pitch_points,
        image_width=image_width,
        image_height=image_height,
    )
    return CameraCalibration(
        homography=homography,
        camera_center=camera_center,
        pitch_pairs=list(pitch_pairs or []),
    )
