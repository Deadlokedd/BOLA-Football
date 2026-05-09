"""Service that turns pose outputs into projected player data."""

from __future__ import annotations

import logging
import time
from typing import Sequence

import numpy as np

from ..domain import settings
from ..domain.calibration import transform_point
from ..domain.models import (
    CameraCalibration,
    FrameProcessingResult,
    PlayerProjection,
    PlayerProjectionDebug,
    ProjectedKeypointDebug,
)
from ..domain.projection import project_ground_point
from .pose_backend import PoseBackend, PoseResult
from .pose_estimator import MMPoseBackend

log = logging.getLogger(__name__)


class OffsidePipeline:
    """Orchestrate pose inference and geometric projection."""

    def __init__(
        self,
        estimator: PoseBackend | None = None,
    ) -> None:
        self._estimator = estimator or MMPoseBackend()
        self._calibration: CameraCalibration | None = None

    def set_calibration(self, calibration: CameraCalibration) -> None:
        """Set the calibration bundle used during projection."""
        self._calibration = calibration

    def reset_sequence(self) -> None:
        """Reset the temporal state of the underlying estimator."""
        self._estimator.reset_sequence()

    def process_frames(
        self,
        frames: Sequence[np.ndarray],
        target_frame_index: int,
        fps: float | None = None,
    ) -> FrameProcessingResult:
        """Process a causal frame window and project the target frame."""
        calibration = self._require_calibration()
        total_frames = len(frames)
        if total_frames == 0:
            raise RuntimeError("The pose-lift frame window is empty.")
        if target_frame_index < 0 or target_frame_index >= total_frames:
            raise RuntimeError(
                f"Target frame index {target_frame_index} is outside the frame window."
            )

        if fps is None:
            log.info("Processing pose-lift frame window: %d frame(s)", total_frames)
        else:
            log.info(
                "Processing pose-lift frame window: %d frame(s) at %.1f fps",
                total_frames,
                fps,
            )

        frame_image: np.ndarray | None = None
        players: list[PlayerProjection] = []
        pose_times: list[float] = []

        self._estimator.reset_sequence()

        for current_index, frame in enumerate(frames):
            start = time.perf_counter()
            try:
                pose_result = self._estimator.process_frame(frame)
            except RuntimeError as exc:
                if current_index != target_frame_index:
                    log.warning(
                        "Ignoring invalid pose output at frame %d: %s",
                        current_index,
                        exc,
                    )
                    continue
                raise
            elapsed = time.perf_counter() - start
            pose_times.append(elapsed)

            if current_index != target_frame_index:
                continue

            frame_image = frame.copy()
            if pose_result is None:
                raise RuntimeError(
                    "Pose estimation did not return a valid aligned result for the target frame."
                )
            players = self._project_players(pose_result, calibration)
            break

        if frame_image is None:
            raise RuntimeError(
                f"Target frame {target_frame_index} was not reached in the frame window."
            )

        if not players:
            raise RuntimeError(
                "No players could be projected for the target frame."
            )

        total_pose_time = sum(pose_times)
        avg_pose_time = total_pose_time / len(pose_times) if pose_times else 0.0

        log.info(
            "Processed %d frame(s) | avg %.3fs/frame | total %.3fs | projected %d player(s)",
            len(pose_times),
            avg_pose_time,
            total_pose_time,
            len(players),
        )

        return FrameProcessingResult(
            frame=frame_image,
            players=players,
        )

    def process_live_frame(
        self,
        frame: np.ndarray,
    ) -> FrameProcessingResult:
        """Process one live frame while preserving the estimator temporal state."""
        calibration = self._require_calibration()
        pose_result = self._estimator.process_frame(frame)
        if pose_result is None:
            raise RuntimeError(
                "Pose estimation did not return a valid aligned result for the live frame."
            )

        players = self._project_players(pose_result, calibration)
        if not players:
            raise RuntimeError("No players could be projected for the live frame.")

        return FrameProcessingResult(
            frame=frame.copy(),
            players=players,
        )

    def _project_players(
        self,
        pose_result: PoseResult,
        calibration: CameraCalibration,
    ) -> list[PlayerProjection]:
        """Project 3D pose outputs onto the pitch."""
        players: list[PlayerProjection] = []
        keypoints_2d_all = pose_result["keypoints_2d"]
        keypoint_scores_2d_all = pose_result["keypoint_scores_2d"]
        keypoints_2d_h36m_all = pose_result["keypoints_2d_h36m"]
        keypoint_scores_2d_h36m_all = pose_result["keypoint_scores_2d_h36m"]
        keypoints_3d_all = pose_result["keypoints_3d"]
        bboxes_all = pose_result["bboxes"]
        bbox_scores_all = pose_result["bbox_scores"]

        for player_index in range(len(keypoints_2d_all)):
            keypoints_2d = keypoints_2d_all[player_index]
            keypoint_scores_2d = keypoint_scores_2d_all[player_index]
            keypoints_2d_h36m = keypoints_2d_h36m_all[player_index]
            keypoint_scores_2d_h36m = keypoint_scores_2d_h36m_all[player_index]
            keypoints_3d = keypoints_3d_all[player_index]
            body17_2d = keypoints_2d[:17]

            anchor_selection = _select_anchor_point(
                keypoints_2d,
                keypoint_scores_2d,
            )
            if anchor_selection is None:
                log.debug(
                    "Skipping player %d because no reliable ground anchor was available.",
                    player_index,
                )
                continue
            anchor_name, anchor_pixel, anchor_score, anchor_3d_index = anchor_selection
            anchor_pitch_xy = transform_point(calibration.homography, anchor_pixel)
            anchor_3d = np.asarray(keypoints_3d[anchor_3d_index], dtype=np.float64)
            camera_height = calibration.camera_height
            camera_footprint_xy = calibration.camera_center_3d[:2]

            projected_keypoints: dict[str, np.ndarray] = {}
            keypoint_debug: dict[str, ProjectedKeypointDebug] = {}
            for (
                keypoint_name,
                source_2d,
                keypoint_index_2d,
                keypoint_index_3d,
            ) in settings.OFFSIDE_RELEVANT_KEYPOINTS:
                if source_2d == "wholebody":
                    keypoint_score = float(keypoint_scores_2d[keypoint_index_2d])
                    image_point_xy = keypoints_2d[keypoint_index_2d]
                else:
                    keypoint_score = float(keypoint_scores_2d_h36m[keypoint_index_2d])
                    image_point_xy = keypoints_2d_h36m[keypoint_index_2d]
                keypoint_3d = np.asarray(keypoints_3d[keypoint_index_3d], dtype=np.float64)
                apparent_ground_point = transform_point(
                    calibration.homography,
                    image_point_xy,
                )
                # MMPose H36M lifter already outputs gravity-aligned, root-relative
                # 3D keypoints in metres with Z up. The keypoint height above the
                # anchor (which is on the pitch) is just the Z-difference.
                delta_pose = keypoint_3d - anchor_3d
                keypoint_height_m = float(delta_pose[2])
                planar_distance = float(np.hypot(delta_pose[0], delta_pose[1]))

                if keypoint_score < settings.KEYPOINT_SCORE_THRESHOLD:
                    keypoint_debug[keypoint_name] = ProjectedKeypointDebug(
                        name=keypoint_name,
                        score_2d=keypoint_score,
                        image_point_xy=image_point_xy.astype(np.float32),
                        apparent_pitch_xy=apparent_ground_point.astype(np.float32),
                        projected_pitch_xy=None,
                        planar_distance_m=planar_distance,
                        used=False,
                        skip_reason="score_below_threshold",
                    )
                    continue

                projected_ground_point = project_ground_point(
                    camera_footprint_xy,
                    camera_height,
                    apparent_ground_point,
                    keypoint_height_m,
                )
                if not np.all(np.isfinite(projected_ground_point)):
                    keypoint_debug[keypoint_name] = ProjectedKeypointDebug(
                        name=keypoint_name,
                        score_2d=keypoint_score,
                        image_point_xy=image_point_xy.astype(np.float32),
                        apparent_pitch_xy=apparent_ground_point.astype(np.float32),
                        projected_pitch_xy=None,
                        planar_distance_m=planar_distance,
                        used=False,
                        skip_reason="projection_invalid",
                    )
                    continue

                projected_keypoints[keypoint_name] = projected_ground_point
                keypoint_debug[keypoint_name] = ProjectedKeypointDebug(
                    name=keypoint_name,
                    score_2d=keypoint_score,
                    image_point_xy=image_point_xy.astype(np.float32),
                    apparent_pitch_xy=apparent_ground_point.astype(np.float32),
                    projected_pitch_xy=projected_ground_point.astype(np.float32),
                    planar_distance_m=planar_distance,
                    used=True,
                )

            if not projected_keypoints:
                projected_keypoints[anchor_name] = anchor_pitch_xy.astype(np.float32)

            projection_debug = PlayerProjectionDebug(
                anchor_name=anchor_name,
                anchor_pixel_xy=anchor_pixel.astype(np.float32),
                anchor_score=float(anchor_score),
                anchor_pitch_xy=anchor_pitch_xy.astype(np.float32),
                camera_center=calibration.camera_center.astype(np.float32),
                keypoints=keypoint_debug,
            )

            candidate = PlayerProjection(
                index=len(players),
                keypoints_body17=body17_2d,
                keypoint_scores_body17=keypoint_scores_2d[:17],
                anchor_name=anchor_name,
                anchor_pitch_xy=anchor_pitch_xy,
                projected_keypoints=projected_keypoints,
                bbox=bboxes_all[player_index],
                bbox_score=float(np.asarray(bbox_scores_all[player_index]).squeeze()),
                projection_debug=projection_debug,
                keypoints_3d_h36m=keypoints_3d.astype(np.float32),
            )
            if not _should_keep_player(candidate):
                continue
            players.append(
                candidate
            )

        return players

    def _require_calibration(self) -> CameraCalibration:
        if self._calibration is None:
            raise RuntimeError("Calibration must be set before processing the clip.")
        return self._calibration


def _select_anchor_point(
    keypoints_2d: np.ndarray,
    keypoint_scores_2d: np.ndarray,
) -> tuple[str, np.ndarray, float, int] | None:
    """Select the best ground anchor available for a player."""
    candidate_groups = [
        [
            (
                "left_heel",
                keypoints_2d[settings.HEEL_LEFT_INDEX_WB],
                float(keypoint_scores_2d[settings.HEEL_LEFT_INDEX_WB]),
                settings.H36M_LEFT_FOOT_INDEX,
            ),
            (
                "right_heel",
                keypoints_2d[settings.HEEL_RIGHT_INDEX_WB],
                float(keypoint_scores_2d[settings.HEEL_RIGHT_INDEX_WB]),
                settings.H36M_RIGHT_FOOT_INDEX,
            ),
        ],
        [
            (
                "left_big_toe",
                keypoints_2d[settings.BIG_TOE_LEFT_INDEX_WB],
                float(keypoint_scores_2d[settings.BIG_TOE_LEFT_INDEX_WB]),
                settings.H36M_LEFT_FOOT_INDEX,
            ),
            (
                "right_big_toe",
                keypoints_2d[settings.BIG_TOE_RIGHT_INDEX_WB],
                float(keypoint_scores_2d[settings.BIG_TOE_RIGHT_INDEX_WB]),
                settings.H36M_RIGHT_FOOT_INDEX,
            ),
        ],
        [
            (
                "left_small_toe",
                keypoints_2d[settings.SMALL_TOE_LEFT_INDEX_WB],
                float(keypoint_scores_2d[settings.SMALL_TOE_LEFT_INDEX_WB]),
                settings.H36M_LEFT_FOOT_INDEX,
            ),
            (
                "right_small_toe",
                keypoints_2d[settings.SMALL_TOE_RIGHT_INDEX_WB],
                float(keypoint_scores_2d[settings.SMALL_TOE_RIGHT_INDEX_WB]),
                settings.H36M_RIGHT_FOOT_INDEX,
            ),
        ],
        [
            (
                "left_ankle",
                keypoints_2d[settings.ANKLE_LEFT_INDEX],
                float(keypoint_scores_2d[settings.ANKLE_LEFT_INDEX]),
                settings.H36M_LEFT_FOOT_INDEX,
            ),
            (
                "right_ankle",
                keypoints_2d[settings.ANKLE_RIGHT_INDEX],
                float(keypoint_scores_2d[settings.ANKLE_RIGHT_INDEX]),
                settings.H36M_RIGHT_FOOT_INDEX,
            ),
        ],
    ]

    for candidates in candidate_groups:
        reliable_candidates = [
            candidate
            for candidate in candidates
            if candidate[2] >= settings.KEYPOINT_SCORE_THRESHOLD
        ]
        if not reliable_candidates:
            continue
        name, point, score, anchor_3d_index = max(
            reliable_candidates,
            key=lambda candidate: candidate[2],
        )
        return name, point, float(score), anchor_3d_index
    return None


def _should_keep_player(player: PlayerProjection) -> bool:
    """Discard detections whose projected body mostly lies outside the pitch."""
    projected_points = list(player.projected_keypoints.values())
    if not projected_points:
        return _pitch_point_is_inside(player.anchor_pitch_xy)

    inside_count = sum(1 for point in projected_points if _pitch_point_is_inside(point))
    outside_count = len(projected_points) - inside_count
    return inside_count >= outside_count


def _pitch_point_is_inside(point_xy: np.ndarray) -> bool:
    x_value = float(point_xy[0])
    y_value = float(point_xy[1])
    return 0.0 <= x_value <= settings.FIELD_LENGTH and 0.0 <= y_value <= settings.FIELD_WIDTH
