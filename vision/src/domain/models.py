"""Data models shared across the offside detection workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass(slots=True)
class PitchPair:
    """Pair linking an image point with a known pitch coordinate."""

    point_id: int
    image_point: tuple[float, float]
    pitch_point: tuple[float, float]

    @classmethod
    def from_dict(cls, data: dict) -> "PitchPair":
        """Build a pitch pair from legacy or current JSON."""
        point_id = data.get("point_id", data.get("id"))
        image_point = data.get("image_point", data.get("img_pt"))
        pitch_point = data.get("pitch_point", data.get("pitch_pt"))
        return cls(
            point_id=int(point_id),
            image_point=(float(image_point[0]), float(image_point[1])),
            pitch_point=(float(pitch_point[0]), float(pitch_point[1])),
        )

    def to_dict(self) -> dict[str, object]:
        """Convert the pitch pair into a serialisable dict."""
        return {
            "point_id": self.point_id,
            "image_point": [self.image_point[0], self.image_point[1]],
            "pitch_point": [self.pitch_point[0], self.pitch_point[1]],
        }


@dataclass(slots=True)
class CameraCalibration:
    """Camera calibration artifacts required for projection."""

    homography: np.ndarray
    camera_center: np.ndarray
    pitch_pairs: list[PitchPair] = field(default_factory=list)


@dataclass(slots=True)
class ProjectedKeypointDebug:
    """Detailed debug information for one projected keypoint."""

    name: str
    score_2d: float
    image_point_xy: np.ndarray
    apparent_pitch_xy: np.ndarray
    projected_pitch_xy: np.ndarray | None
    keypoint_3d: np.ndarray
    planar_distance_m: float
    used: bool
    skip_reason: str | None = None


@dataclass(slots=True)
class PlayerProjectionDebug:
    """Detailed debug bundle for a player's projection process."""

    anchor_name: str
    anchor_pixel_xy: np.ndarray
    anchor_score: float
    anchor_pitch_xy: np.ndarray
    anchor_3d_index: int
    anchor_3d_point: np.ndarray
    camera_center: np.ndarray
    keypoints: dict[str, ProjectedKeypointDebug]


@dataclass(slots=True)
class PlayerProjection:
    """Projected information for one detected player."""

    index: int
    keypoints_2d: np.ndarray
    keypoints_body17: np.ndarray
    keypoints_3d: np.ndarray
    foot_pixels: dict[str, np.ndarray]
    anchor_name: str
    anchor_pitch_xy: np.ndarray
    projected_keypoints: dict[str, np.ndarray]
    bbox: np.ndarray
    bbox_score: float
    keypoint_scores_body17: np.ndarray | None = None
    projection_debug: PlayerProjectionDebug | None = None

    def leading_projected_x(self, attack_direction: int = 1) -> float:
        """Return the projected X coordinate that is most advanced in the play direction."""
        xs = [float(point[0]) for point in self.projected_keypoints.values()]
        if not xs:
            return 0.0
        return max(xs) if attack_direction >= 0 else min(xs)

    def leading_projected_keypoint_name(self, attack_direction: int = 1) -> str:
        """Return the projected keypoint that is most advanced in the play direction."""
        if not self.projected_keypoints:
            raise ValueError("Projected keypoints are required to compute max X.")
        chooser = max if attack_direction >= 0 else min
        return chooser(
            self.projected_keypoints,
            key=lambda key: float(self.projected_keypoints[key][0]),
        )

    def max_projected_x(self) -> float:
        """Backward-compatible alias for rightward play."""
        return self.leading_projected_x(attack_direction=1)

    def max_projected_keypoint_name(self) -> str:
        """Backward-compatible alias for rightward play."""
        return self.leading_projected_keypoint_name(attack_direction=1)


@dataclass(slots=True)
class AttackerState:
    """Offside state for one attacking player."""

    is_offside: bool
    leading_x: float
    keypoint_name: str

    @property
    def max_x(self) -> float:
        """Backward-compatible alias kept for older debug/JSON consumers."""
        return self.leading_x


@dataclass(slots=True)
class OffsideDecision:
    """Final offside-line decision for the analysed frame."""

    offside_x: float
    last_defender_index: int
    attackers: dict[int, AttackerState]
    attack_direction: int = 1


@dataclass(slots=True)
class FrameProcessingResult:
    """Projected data and timings for the target frame."""

    frame: np.ndarray
    players: list[PlayerProjection]
    timings: dict[str, float]


def pitch_pairs_to_arrays(
    pitch_pairs: Iterable[PitchPair],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pitch pairs into homography-ready NumPy arrays."""
    pairs = list(pitch_pairs)
    image_points = np.array([pair.image_point for pair in pairs], dtype=np.float32)
    pitch_points = np.array([pair.pitch_point for pair in pairs], dtype=np.float32)
    return image_points, pitch_points
