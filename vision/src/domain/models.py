"""Data models shared across the offside detection workflow."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from . import settings


@dataclass(slots=True)
class PitchPair:
    """Pair linking an image point with its chosen pitch coordinate."""

    point_id: int
    image_point: tuple[float, float]
    pitch_point: tuple[float, float]

    @classmethod
    def from_dict(cls, data: dict) -> "PitchPair":
        """Build a pitch pair from legacy or current JSON.

        The stored ``pitch_point`` is authoritative for downstream homography
        and calibration steps. ``point_id`` remains a visual/reference label.
        """
        point_id = data.get("point_id", data.get("id"))
        image_point = data.get("image_point", data.get("img_pt"))
        point_id_int = int(point_id)
        pitch_point = data.get("pitch_point", data.get("pitch_pt"))
        if pitch_point is None:
            pitch_point = settings.PITCH_REFERENCE_POINTS.get(point_id_int)
        if pitch_point is None:
            raise ValueError(
                f"PitchPair {point_id_int} is missing a stored pitch_point and no reference exists."
            )
        pitch_x = float(pitch_point[0])
        pitch_y = float(pitch_point[1])

        return cls(
            point_id=point_id_int,
            image_point=(float(image_point[0]), float(image_point[1])),
            pitch_point=(pitch_x, pitch_y),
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
    camera_center_3d: np.ndarray
    pitch_pairs: list[PitchPair] = field(default_factory=list)

    @property
    def camera_height(self) -> float:
        """Camera height above the pitch plane in metres."""
        return float(self.camera_center_3d[2])


@dataclass(slots=True)
class CameraIntrinsics:
    """Intrinsic camera parameters used to undistort frames and solve PnP."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_width: int
    image_height: int
    source_path: str

    @property
    def signature(self) -> str:
        """Stable fingerprint used to validate cached annotations."""
        digest = hashlib.sha256()
        digest.update(np.asarray(self.camera_matrix, dtype=np.float64).tobytes())
        digest.update(np.asarray(self.dist_coeffs, dtype=np.float64).tobytes())
        digest.update(f"{self.image_width}x{self.image_height}".encode("utf-8"))
        return digest.hexdigest()


@dataclass(slots=True)
class ProjectedKeypointDebug:
    """Detailed debug information for one projected keypoint."""

    name: str
    score_2d: float
    image_point_xy: np.ndarray
    apparent_pitch_xy: np.ndarray
    projected_pitch_xy: np.ndarray | None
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
    camera_center: np.ndarray
    keypoints: dict[str, ProjectedKeypointDebug]


@dataclass(slots=True)
class PlayerProjection:
    """Projected information for one detected player."""

    index: int
    keypoints_body17: np.ndarray
    anchor_name: str
    anchor_pitch_xy: np.ndarray
    projected_keypoints: dict[str, np.ndarray]
    bbox: np.ndarray
    bbox_score: float
    keypoint_scores_body17: np.ndarray | None = None
    projection_debug: PlayerProjectionDebug | None = None
    keypoints_3d_h36m: np.ndarray | None = None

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


@dataclass(slots=True)
class AttackerState:
    """Offside state for one attacking player."""

    is_offside: bool


@dataclass(slots=True)
class OffsideDecision:
    """Final offside-line decision for the analysed frame."""

    offside_x: float
    last_defender_index: int
    attackers: dict[int, AttackerState]
    attack_direction: int = 1


@dataclass(slots=True)
class FrameProcessingResult:
    """Projected data for the target frame."""

    frame: np.ndarray
    players: list[PlayerProjection]


@dataclass(slots=True)
class TeamColorProfile:
    """Reusable color profile for automatic team-role labelling."""

    attack_direction: int
    team_a_color_ab: np.ndarray
    team_b_color_ab: np.ndarray
    team_a_radius: float | None = None
    team_b_radius: float | None = None
    team_a_mean_rgb: tuple[int, int, int] | None = None
    team_b_mean_rgb: tuple[int, int, int] | None = None
    referee_color_ab: np.ndarray | None = None
    referee_radius: float | None = None
    goalkeeper_defender_color_ab: np.ndarray | None = None
    goalkeeper_defender_radius: float | None = None
    referee_mean_rgb: tuple[int, int, int] | None = None
    goalkeeper_defender_mean_rgb: tuple[int, int, int] | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "TeamColorProfile":
        return cls(
            attack_direction=int(data["attack_direction"]),
            team_a_color_ab=np.asarray(data["team_a_color_ab"], dtype=np.float32),
            team_b_color_ab=np.asarray(data["team_b_color_ab"], dtype=np.float32),
            team_a_radius=_float_or_none(data.get("team_a_radius")),
            team_b_radius=_float_or_none(data.get("team_b_radius")),
            team_a_mean_rgb=_rgb_tuple_or_none(data.get("team_a_mean_rgb")),
            team_b_mean_rgb=_rgb_tuple_or_none(data.get("team_b_mean_rgb")),
            referee_color_ab=_array_or_none(data.get("referee_color_ab")),
            referee_radius=_float_or_none(data.get("referee_radius")),
            goalkeeper_defender_color_ab=_array_or_none(
                data.get("goalkeeper_defender_color_ab")
            ),
            goalkeeper_defender_radius=_float_or_none(
                data.get("goalkeeper_defender_radius")
            ),
            referee_mean_rgb=_rgb_tuple_or_none(data.get("referee_mean_rgb")),
            goalkeeper_defender_mean_rgb=_rgb_tuple_or_none(
                data.get("goalkeeper_defender_mean_rgb")
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "attack_direction": int(self.attack_direction),
            "team_a_color_ab": np.asarray(self.team_a_color_ab, dtype=np.float32).tolist(),
            "team_b_color_ab": np.asarray(self.team_b_color_ab, dtype=np.float32).tolist(),
            "team_a_radius": float(self.team_a_radius) if self.team_a_radius is not None else None,
            "team_b_radius": float(self.team_b_radius) if self.team_b_radius is not None else None,
            "team_a_mean_rgb": list(self.team_a_mean_rgb) if self.team_a_mean_rgb else None,
            "team_b_mean_rgb": list(self.team_b_mean_rgb) if self.team_b_mean_rgb else None,
            "referee_color_ab": (
                np.asarray(self.referee_color_ab, dtype=np.float32).tolist()
                if self.referee_color_ab is not None
                else None
            ),
            "referee_radius": (
                float(self.referee_radius) if self.referee_radius is not None else None
            ),
            "goalkeeper_defender_color_ab": (
                np.asarray(
                    self.goalkeeper_defender_color_ab,
                    dtype=np.float32,
                ).tolist()
                if self.goalkeeper_defender_color_ab is not None
                else None
            ),
            "goalkeeper_defender_radius": (
                float(self.goalkeeper_defender_radius)
                if self.goalkeeper_defender_radius is not None
                else None
            ),
            "referee_mean_rgb": (
                list(self.referee_mean_rgb) if self.referee_mean_rgb else None
            ),
            "goalkeeper_defender_mean_rgb": (
                list(self.goalkeeper_defender_mean_rgb)
                if self.goalkeeper_defender_mean_rgb
                else None
            ),
        }


def _array_or_none(value: object) -> np.ndarray | None:
    if value is None:
        return None
    return np.asarray(value, dtype=np.float32)


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _rgb_tuple_or_none(value: object) -> tuple[int, int, int] | None:
    if value is None:
        return None
    red, green, blue = value
    return int(red), int(green), int(blue)


def pitch_pairs_to_arrays(
    pitch_pairs: Iterable[PitchPair],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert pitch pairs into homography-ready NumPy arrays."""
    pairs = list(pitch_pairs)
    image_points = np.array([pair.image_point for pair in pairs], dtype=np.float32)
    pitch_points = np.array([pair.pitch_point for pair in pairs], dtype=np.float32)
    return image_points, pitch_points
