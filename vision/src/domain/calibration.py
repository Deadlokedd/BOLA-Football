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


def solve_camera_extrinsics(
    image_points: np.ndarray,
    pitch_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the full 3D camera centre and world→camera rotation via solvePnP.

    The world frame is the pitch with Z pointing up (pitch plane at Z=0).
    """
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
        raise RuntimeError("Could not estimate the camera pose from the pitch pairs.")

    rotation_world_to_camera, _ = cv2.Rodrigues(rvec)
    camera_center_3d = (-rotation_world_to_camera.T @ tvec).flatten()
    if camera_center_3d[2] <= 0.0:
        # solvePnP can return a mirrored solution if the pitch axes are left-handed
        # for the picked points. Flip Z so the camera sits above the pitch.
        camera_center_3d = camera_center_3d * np.array([1.0, 1.0, -1.0])
    return camera_center_3d, rotation_world_to_camera


def compute_camera_center(
    image_points: np.ndarray,
    pitch_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
) -> np.ndarray:
    """Backwards-compatible 2D camera footprint helper."""
    camera_center_3d, _ = solve_camera_extrinsics(
        image_points,
        pitch_points,
        camera_matrix,
        dist_coeffs,
    )
    return camera_center_3d[:2]


def build_camera_calibration(
    image_points: np.ndarray,
    pitch_points: np.ndarray,
    image_width: int,
    image_height: int,
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
    pitch_pairs: list[PitchPair] | None = None,
    refine_focal_from_homography: bool = False,
) -> CameraCalibration:
    """Build the calibration bundle used by the processing pipeline.

    When ``refine_focal_from_homography`` is true (typical for runs without a
    real intrinsics file), the focal length is estimated directly from the
    homography via Zhang's r1/r2 constraint instead of relying on the synthetic
    placeholder. Without this refinement, solvePnP can return a wildly wrong
    camera height because the synthetic guess is inconsistent with the actual
    optics, which then breaks the height-ratio projection downstream.
    """
    homography = calculate_homography(image_points, pitch_points)
    if refine_focal_from_homography or camera_matrix is None:
        camera_matrix = refine_camera_matrix_from_homography(
            homography,
            image_width=image_width,
            image_height=image_height,
        )
    camera_center_3d, _ = solve_camera_extrinsics(
        image_points=image_points,
        pitch_points=pitch_points,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
    )
    return CameraCalibration(
        homography=homography,
        camera_center=camera_center_3d[:2],
        camera_center_3d=camera_center_3d,
        pitch_pairs=list(pitch_pairs or []),
    )


def build_default_camera_matrix(image_width: int, image_height: int) -> np.ndarray:
    """Square-pixel synthetic intrinsics used as initial guess before refinement."""
    focal = float(max(image_width, image_height))
    return np.array(
        [
            [focal, 0, image_width / 2.0],
            [0, focal, image_height / 2.0],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )


def derive_focal_from_homography(
    homography: np.ndarray,
    image_width: int,
    image_height: int,
) -> float | None:
    """Estimate the focal length from a single ground-plane homography.

    Assumes square pixels and a principal point at the image centre, applies
    Zhang's r1/r2 orthogonality constraint to the pitch-to-image homography.
    Returns None if the constraint is degenerate.
    """
    homography_pitch_to_image = np.linalg.inv(np.asarray(homography, dtype=np.float64))
    column_x = homography_pitch_to_image[:, 0]
    column_y = homography_pitch_to_image[:, 1]
    centre_x = float(image_width) / 2.0
    centre_y = float(image_height) / 2.0

    centred_x = np.array(
        [column_x[0] - centre_x * column_x[2], column_x[1] - centre_y * column_x[2]],
        dtype=np.float64,
    )
    centred_y = np.array(
        [column_y[0] - centre_x * column_y[2], column_y[1] - centre_y * column_y[2]],
        dtype=np.float64,
    )

    numerator = -(centred_x[0] * centred_y[0] + centred_x[1] * centred_y[1])
    denominator = column_x[2] * column_y[2]
    if abs(denominator) < 1e-12:
        return None
    focal_squared = numerator / denominator
    if focal_squared <= 0.0 or not np.isfinite(focal_squared):
        return None
    return float(np.sqrt(focal_squared))


def refine_camera_matrix_from_homography(
    homography: np.ndarray,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Build a square-pixel camera matrix whose focal is consistent with the homography."""
    focal = derive_focal_from_homography(homography, image_width, image_height)
    if focal is None:
        return build_default_camera_matrix(image_width, image_height)
    return np.array(
        [
            [focal, 0.0, float(image_width) / 2.0],
            [0.0, focal, float(image_height) / 2.0],
            [0.0, 0.0, 1.0],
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
