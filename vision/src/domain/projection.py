"""Ground projection helpers for elevated 3D keypoints."""

from __future__ import annotations

import numpy as np

from . import settings


def project_ground_point(
    camera_center: np.ndarray,
    anchor_pitch_xy: np.ndarray,
    apparent_ground_point: np.ndarray,
    planar_distance: float,
) -> np.ndarray:
    """Project a 3D body keypoint onto the pitch surface."""
    camera_center = np.asarray(camera_center, dtype=np.float64)
    anchor = np.asarray(anchor_pitch_xy, dtype=np.float64)
    apparent = np.asarray(apparent_ground_point, dtype=np.float64)
    planar_distance = float(planar_distance)

    # Multiple 2D foot landmarks may share the same H36M 3D joint. In that case,
    # any tiny apparent displacement is just image noise and should collapse to the anchor.
    if planar_distance <= settings.PROJECTION_ZERO_DISTANCE_EPS_M:
        return anchor.astype(np.float32)

    ray = apparent - camera_center
    origin_offset = camera_center - anchor

    a = ray @ ray
    b = 2.0 * (ray @ origin_offset)
    c = (origin_offset @ origin_offset) - planar_distance**2

    if a < 1e-10:
        return anchor.astype(np.float32)

    def point_at(t_value: float) -> np.ndarray:
        return camera_center + float(t_value) * ray

    def radial_error(t_value: float) -> float:
        candidate = point_at(t_value)
        return abs(float(np.linalg.norm(candidate - anchor)) - planar_distance)

    t_closest = float(np.clip(-b / (2.0 * a), 0.0, 1.0))
    candidates = {0.0, 1.0, t_closest}

    discriminant = b**2 - 4 * a * c
    if discriminant >= 0.0:
        sqrt_discriminant = float(np.sqrt(discriminant))
        t1 = (-b + sqrt_discriminant) / (2.0 * a)
        t2 = (-b - sqrt_discriminant) / (2.0 * a)
        for t_value in (t1, t2):
            if 0.0 <= t_value <= 1.0:
                candidates.add(float(t_value))

    best_t = min(
        candidates,
        key=lambda t_value: (radial_error(t_value), abs(1.0 - float(t_value))),
    )
    projected = point_at(best_t)
    return projected.astype(np.float32)
