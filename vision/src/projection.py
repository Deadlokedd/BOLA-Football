"""Phase 5: Project elevated keypoints onto the pitch surface."""

import numpy as np
import cv2

def compute_camera_center(image_points, object_points, image_width, image_height):
    """
    Computes the 2D world coordinates of the camera center on the pitch plane using solvePnP.

    Args:
        image_points: Array of 2D pixel coordinates.
        object_points: Array of 2D pitch coordinates in meters.
        image_width: Width of the camera image.
        image_height: Height of the camera image.

    Returns:
        C_2d: Array [X_c, Y_c] representing the camera's ground footprint in meters.
    """

    # Approximate camera matrix
    camera_matrix = np.array([
        [image_width,  0,           image_width / 2.0],
        [0,            image_width, image_height / 2.0],
        [0,            0,           1]
    ], dtype=np.float64)

    # Extend 2D object points to 3D with Z=0 (points lie on the pitch plane)
    obj_pts_3d = np.pad(object_points, ((0, 0), (0, 1))).astype(np.float64)
    img_pts = np.asarray(image_points, dtype=np.float64)

    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    
    success, rvec, tvec = cv2.solvePnP(
        obj_pts_3d, img_pts, camera_matrix,
        dist_coeffs, 
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    R, _ = cv2.Rodrigues(rvec)
    return (-R.T @ tvec).flatten()[:2]


def calculate_projection(C, heel_pitch_xy, apparent_ground_point, planar_distance):
    """
    Finds the true ground projection by intersecting the camera-to-apparent-point ray
    with a circle of radius `planar_distance` centered on the heel anchor.

    Args:
        C: Camera center ground coordinates [Xc, Yc].
        heel_pitch_xy: Anchor ground coordinates (heel) [Xa, Ya].
        apparent_ground_point: False projection ground coordinates [Xf, Yf].
        planar_distance: Radius from heel anchor (distance from 3D model).

    Returns:
        projected_ground_point: True projection ground coordinates [Xe, Ye].
    """
    C = np.asarray(C, dtype=np.float64)
    heel = np.asarray(heel_pitch_xy, dtype=np.float64)
    apparent = np.asarray(apparent_ground_point, dtype=np.float64)

    ray = apparent - C          # direction vector from camera to apparent point
    origin_offset = C - heel    # vector from heel anchor to camera

    a = ray @ ray
    b = 2.0 * (ray @ origin_offset)
    c = (origin_offset @ origin_offset) - planar_distance ** 2

    # Degenerate ray: camera and apparent point are the same
    if a < 1e-10:
        return apparent.astype(np.float32)

    discriminant = b ** 2 - 4 * a * c

    if discriminant < 0:
        # No real intersection — clamp to the closest point on the ray in [0, 1]
        t = np.clip(-b / (2 * a), 0.0, 1.0)
    else:
        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b + sqrt_disc) / (2 * a)
        t2 = (-b - sqrt_disc) / (2 * a)

        # Prefer solutions inside the camera→apparent segment (0 < t < 1),
        # and among those, the one closest to the apparent point (t → 1).
        valid = [t for t in (t1, t2) if 0.0 <= t <= 1.0]
        t = max(valid) if valid else min((t1, t2), key=lambda t: abs(t - 1.0))

    return (C + t * ray).astype(np.float32)