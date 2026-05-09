"""Ground projection helpers for elevated 3D keypoints."""

from __future__ import annotations

import numpy as np


def project_ground_point(
    camera_center_xy: np.ndarray,
    camera_height_m: float,
    apparent_ground_point: np.ndarray,
    keypoint_height_m: float,
) -> np.ndarray:
    """Project an elevated keypoint onto the pitch by similar triangles.

    The image ray from the camera centre through the keypoint pixel hits
    Z=0 at ``apparent_ground_point`` (the homography of the pixel). The
    keypoint's true ground footprint sits on the segment from the camera
    footprint to that apparent point, scaled by the camera/keypoint heights:

        G_xy = C_xy + ((H - h) / H) * (P_xy - C_xy)
    """
    camera_xy = np.asarray(camera_center_xy, dtype=np.float64).reshape(2)
    apparent = np.asarray(apparent_ground_point, dtype=np.float64).reshape(2)
    height = float(camera_height_m)
    keypoint_height = float(keypoint_height_m)

    if not np.isfinite(height) or height <= 0.0:
        # Degenerate camera pose; fall back to the homography projection.
        return apparent.astype(np.float32)

    if not np.isfinite(keypoint_height) or abs(keypoint_height) < 1e-4:
        # Keypoint is essentially on the ground, the homography already gives the answer.
        return apparent.astype(np.float32)

    if keypoint_height >= height:
        # Keypoint reported above the camera (impossible for a stadium camera).
        # Clamp to a minimum-positive ratio to avoid sign flips.
        keypoint_height = max(0.0, height - 1e-3)

    ratio = (height - keypoint_height) / height
    projected = camera_xy + ratio * (apparent - camera_xy)
    return projected.astype(np.float32)
