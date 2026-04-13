"""Abstractions for pose-estimation backends."""

from __future__ import annotations

from typing import Protocol, TypedDict

import numpy as np


class PoseResult(TypedDict):
    """Aligned 2D/3D pose output for one frame."""

    keypoints_3d: np.ndarray
    keypoint_scores_3d: np.ndarray
    keypoints_2d: np.ndarray
    keypoint_scores_2d: np.ndarray
    keypoints_2d_h36m: np.ndarray
    keypoint_scores_2d_h36m: np.ndarray
    bboxes: np.ndarray
    bbox_scores: np.ndarray


class PoseBackend(Protocol):
    """Backend contract consumed by the offside pipeline."""

    def process_frame(
        self,
        frame: np.ndarray,
    ) -> PoseResult | None:
        """Run pose inference on one frame."""

    def reset_sequence(self) -> None:
        """Reset temporal state before processing a new frame window."""
