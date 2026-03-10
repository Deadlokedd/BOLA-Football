"""Phase 1: 2D whole-body pose estimation using MMPose (133 keypoints)."""

import numpy as np
from mmpose.apis import MMPoseInferencer

from . import config


class PoseEstimator2D:
    """Estimate 2D poses with the COCO-WholeBody 133-keypoint model."""

    def __init__(self) -> None:
        self._inferencer = MMPoseInferencer(
            pose2d=config.MMPOSE_POSE2D_MODEL,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def predict(self, img):
        """Run 2D pose estimation on a BGR image.

        Returns a list of dicts, one per detected person, each containing:
            - keypoints_133 : np.ndarray (133, 2)  — full pixel coords
            - scores_133    : np.ndarray (133,)    — confidence scores
            - keypoints_17  : np.ndarray (17, 2)   — body-only subset
            - foot_pixels   : dict[str, np.ndarray] — foot kp name → (u, v)
            - bbox          : np.ndarray (4,)      — [x1, y1, x2, y2]
        """
        generator = self._inferencer(
            img,
            return_vis=False,
        )
        result = next(generator)

        predictions = result.get("predictions", [[]])[0]
        detections: list[dict] = []

        for pred in predictions:
            kps = np.array(pred["keypoints"], dtype=np.float32)       # (133, 2)
            scores = np.array(pred["keypoint_scores"], dtype=np.float32)  # (133,)
            bbox = np.array(pred.get("bbox", [[0, 0, 0, 0]])[0], dtype=np.float32)

            # First 17 body keypoints for the 3D lifting model
            kps_17 = kps[: config.BODY_KP_COUNT].copy()

            # Foot keypoints (assumed at ground level)
            foot_pixels = {
                name: kps[idx].copy()
                for name, idx in config.FOOT_KP_INDICES.items()
            }

            detections.append(
                {
                    "keypoints_133": kps,
                    "scores_133": scores,
                    "keypoints_17": kps_17,
                    "foot_pixels": foot_pixels,
                    "bbox": bbox,
                }
            )

        return detections
