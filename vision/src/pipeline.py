"""Offside detection pipeline.

Phases:
    1. 2D pose estimation on the target frame
    2. Planar distance computation (ankle - keypoints)
    3. Ground projection
    4. Visualization
"""

import numpy as np

from . import config
from .pose2d import PoseEstimator2D
from .pose3d import PoseLifter3D
from .homography import transform_point
from .projection import calculate_projection
from .visualization import draw_keypoints_on_image, draw_birds_eye_view


class Pipeline:
    """Orchestrates the offside detection pipeline."""

    def __init__(self):
        self.pose2d = PoseEstimator2D()
        self.pose3d = PoseLifter3D()
        self.H: np.ndarray | None = None
        self.C: np.ndarray | None = None

    def process_target_frame(self, target_img, kps_3d_frame):
        """Run phases 1, 4, 5 on the target frame.

        Args:
            target_img: BGR image of the target frame.
            kps_3d_frame: List of (17, 3) arrays from Phase 3 for this frame.

        Returns:
            List of result dicts, one per player.
        """
        if self.H is None or self.C is None:
            raise RuntimeError(
                "Homography or Camera Center (C) not set."
            )

        # -- Phase 1: 2D wholebody pose on the target frame
        detections = self.pose2d.predict(target_img)
        if not detections:
            return []

        n_3d = len(kps_3d_frame)
        results: list[dict] = []

        for i, det in enumerate(detections):
            # Get 3D keypoints for this person
            if i < n_3d:
                kps_3d = kps_3d_frame[i]
            else:
                kps_3d = np.zeros((config.BODY_KP_COUNT, 3), dtype=np.float32)

            # Locate heel on pitch via homography
            heel_pixel = det["foot_pixels"].get(
                "left_heel",
                det["keypoints_17"][config.ANKLE_LEFT_IDX] # fallback
            )
            heel_pitch_xy = transform_point(self.H, heel_pixel)

            projected = {}
            base_kp_3d = kps_3d[config.ANKLE_LEFT_IDX]

            for name, idx in config.OFFSIDE_KP_INDICES.items():
                kp_3d = kps_3d[idx]
                
                pixel_uv = det["keypoints_17"][idx]
                apparent_ground_point = transform_point(self.H, pixel_uv)
                
                # -- Phase 2: Planar distance computation
                dx = kp_3d[0] - base_kp_3d[0]
                dz = kp_3d[2] - base_kp_3d[2]
                planar_distance = np.sqrt(dx**2 + dz**2) * config.SCALE_3D_TO_METRES
                
                # -- Phase 3: Ground projection
                projected_ground_point = calculate_projection(self.C, heel_pitch_xy, apparent_ground_point, planar_distance)
                
                projected[name] = projected_ground_point

            results.append(
                {
                    "kpts_3d": kps_3d,
                    "heel_pitch_xy": heel_pitch_xy,
                    "projected_kpts": projected,
                }
            )

        return results

    # -- Phase 4: Visualization
    def visualize(self, img, results):
        """Generate annotated original image + bird's-eye view."""
        if self.H is None:
            raise RuntimeError("Homography not set.")

        all_projected = [r["projected_kpts"] for r in results]
        annotated_img = draw_keypoints_on_image(img, all_projected, self.H)
        birds_eye_img = draw_birds_eye_view(all_projected)

        return annotated_img, birds_eye_img
