"""Camera calibration helpers."""

from __future__ import annotations

import cv2
import numpy as np

from .models import CameraCalibration, CameraIntrinsics, PitchPair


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


def reproject_pitch_points(
    homography: np.ndarray,
    pitch_points: np.ndarray,
) -> np.ndarray:
    """Project pitch coordinates back onto the image plane."""
    inverse_homography = np.linalg.inv(np.asarray(homography, dtype=np.float64))
    points = np.asarray(pitch_points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, inverse_homography).reshape(-1, 2)


def compute_reprojection_errors(
    homography: np.ndarray,
    image_points: np.ndarray,
    pitch_points: np.ndarray,
) -> np.ndarray:
    """Measure image-space reprojection error for each selected pair."""
    image_points = np.asarray(image_points, dtype=np.float32).reshape(-1, 2)
    reprojected = reproject_pitch_points(homography, pitch_points)
    return np.linalg.norm(reprojected - image_points, axis=1)


def compute_camera_center(
    image_points: np.ndarray,
    pitch_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate the camera ground footprint through solvePnP."""
    object_points_3d = np.pad(pitch_points, ((0, 0), (0, 1))).astype(np.float64)
    image_points = np.asarray(image_points, dtype=np.float64)
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
    if dist_coeffs is None:
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    else:
        dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(1, -1)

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
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
    pitch_pairs: list[PitchPair] | None = None,
) -> CameraCalibration:
    """Build the calibration bundle used by the processing pipeline."""
    if camera_matrix is None:
        camera_matrix = build_default_camera_matrix(
            image_width=image_width,
            image_height=image_height,
        )
    homography = calculate_homography(image_points, pitch_points)
    camera_center = compute_camera_center(
        image_points=image_points,
        pitch_points=pitch_points,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
    )
    return CameraCalibration(
        homography=homography,
        camera_center=camera_center,
        pitch_pairs=list(pitch_pairs or []),
    )


def build_default_camera_matrix(image_width: int, image_height: int) -> np.ndarray:
    """Build the legacy synthetic intrinsics used when no calibration file exists."""
    return np.array(
        [
            [image_width, 0, image_width / 2.0],
            [0, image_height, image_height / 2.0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )


def build_generic_camera_matrix(
    image_width: int,
    image_height: int,
    focal_length_scale: float = 1.0,
) -> np.ndarray:
    """Build a centred synthetic matrix with a shared focal length."""
    focal_length = max(float(image_width), float(image_height)) * float(focal_length_scale)
    return np.array(
        [
            [focal_length, 0.0, image_width / 2.0],
            [0.0, focal_length, image_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def resolve_camera_matrix(
    intrinsics: CameraIntrinsics,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Scale the calibration matrix to the current frame resolution."""
    scale_x = float(image_width) / float(intrinsics.image_width)
    scale_y = float(image_height) / float(intrinsics.image_height)
    camera_matrix = np.asarray(intrinsics.camera_matrix, dtype=np.float64).copy()
    camera_matrix[0, 0] *= scale_x
    camera_matrix[0, 1] *= scale_x
    camera_matrix[0, 2] *= scale_x
    camera_matrix[1, 1] *= scale_y
    camera_matrix[1, 2] *= scale_y
    return camera_matrix


def resolve_undistort_camera_matrix(
    intrinsics: CameraIntrinsics,
    image_width: int,
    image_height: int,
    alpha: float = 0.0,
) -> np.ndarray:
    """Build the optimized camera matrix used after undistortion."""
    camera_matrix = resolve_camera_matrix(
        intrinsics,
        image_width=image_width,
        image_height=image_height,
    )
    optimised_camera_matrix, _roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        np.asarray(intrinsics.dist_coeffs, dtype=np.float64),
        (image_width, image_height),
        alpha,
        (image_width, image_height),
    )
    return np.asarray(optimised_camera_matrix, dtype=np.float64)


def undistort_frame(frame: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Correct barrel distortion using the optimized alpha=0 camera matrix."""
    image_height, image_width = frame.shape[:2]
    camera_matrix = resolve_camera_matrix(
        intrinsics,
        image_width=image_width,
        image_height=image_height,
    )
    optimised_camera_matrix = resolve_undistort_camera_matrix(
        intrinsics,
        image_width=image_width,
        image_height=image_height,
        alpha=0.0,
    )
    return cv2.undistort(
        frame,
        camera_matrix,
        np.asarray(intrinsics.dist_coeffs, dtype=np.float64),
        None,
        optimised_camera_matrix,
    )
