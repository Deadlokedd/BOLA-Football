"""Service that turns pose outputs into projected player data."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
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
from .pose_estimator import PoseEstimator

log = logging.getLogger(__name__)


class OffsidePipeline:
    """Orchestrate pose inference and geometric projection."""

    def __init__(self, estimator: PoseEstimator | None = None) -> None:
        self._estimator = estimator or PoseEstimator()
        self._calibration: CameraCalibration | None = None
        self.timings: dict[str, float] = {}

    def set_calibration(self, calibration: CameraCalibration) -> None:
        """Set the calibration bundle used during projection."""
        self._calibration = calibration

    def process_clip(
        self,
        clip_path: str | Path,
        frame_index: int,
    ) -> FrameProcessingResult:
        """Process the extracted clip and return projected players for the target frame."""
        calibration = self._require_calibration()
        capture = cv2.VideoCapture(str(clip_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open clip {clip_path}")

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        log.info("Processing extracted clip: %d frame(s) at %.1f fps", total_frames, fps)

        frame_image: np.ndarray | None = None
        target_pose_result: dict | None = None
        pose_times: list[float] = []

        for current_index in range(total_frames):
            ok, frame = capture.read()
            if not ok:
                log.warning("Frame read failed at index %d", current_index)
                break

            start = time.perf_counter()
            pose_result = self._estimator.process_frame(frame)
            elapsed = time.perf_counter() - start
            pose_times.append(elapsed)

            if current_index == frame_index:
                frame_image = frame.copy()
                target_pose_result = pose_result

        capture.release()

        if frame_image is None:
            raise RuntimeError(f"Target frame {frame_index} was not reached in the clip.")
        if target_pose_result is None:
            raise RuntimeError(
                f"No usable pose output was produced for target frame {frame_index}."
            )

        projection_start = time.perf_counter()
        players = self._project_players(target_pose_result, calibration)
        projection_time = time.perf_counter() - projection_start

        total_pose_time = sum(pose_times)
        avg_pose_time = total_pose_time / len(pose_times) if pose_times else 0.0
        self.timings = {
            "n_frames": float(len(pose_times)),
            "pose_total_s": total_pose_time,
            "pose_avg_s": avg_pose_time,
            "projection_s": projection_time,
        }

        log.info(
            "Processed %d frame(s) | avg %.3fs/frame | total %.3fs | projection %.3fs",
            len(pose_times),
            avg_pose_time,
            total_pose_time,
            projection_time,
        )

        return FrameProcessingResult(
            frame=frame_image,
            players=players,
            timings=self.timings.copy(),
        )

    def _project_players(
        self,
        pose_result: dict,
        calibration: CameraCalibration,
    ) -> list[PlayerProjection]:
        """Project 3D pose outputs onto the pitch."""
        keypoints_2d_all = pose_result.get("keypoints_2d")
        keypoints_2d_h36m_all = pose_result.get("keypoints_2d_h36m")
        keypoints_3d_all = pose_result.get("keypoints_3d")
        keypoint_scores_2d = pose_result.get("keypoint_scores_2d")
        keypoint_scores_2d_h36m = pose_result.get("keypoint_scores_2d_h36m")
        bboxes = pose_result.get("bboxes")
        bbox_scores = pose_result.get("bbox_scores")

        required = (
            keypoints_2d_all,
            keypoints_2d_h36m_all,
            keypoints_3d_all,
            keypoint_scores_2d,
            keypoint_scores_2d_h36m,
            bboxes,
            bbox_scores,
        )
        if any(item is None for item in required):
            raise RuntimeError("Pose estimator returned incomplete 2D/3D metadata.")

        n_players = min(
            keypoints_2d_all.shape[0],
            keypoints_2d_h36m_all.shape[0],
            keypoints_3d_all.shape[0],
            keypoint_scores_2d.shape[0],
            keypoint_scores_2d_h36m.shape[0],
            bboxes.shape[0],
            bbox_scores.shape[0],
        )

        players: list[PlayerProjection] = []
        for player_index in range(n_players):
            keypoints_2d = keypoints_2d_all[player_index]
            keypoints_2d_h36m = keypoints_2d_h36m_all[player_index]
            keypoints_3d = keypoints_3d_all[player_index]
            body17_2d = keypoints_2d[:17]

            anchor_name, anchor_pixel, anchor_score, anchor_3d_index = _select_anchor_point(
                keypoints_2d,
                keypoint_scores_2d[player_index],
            )
            anchor_pitch_xy = transform_point(calibration.homography, anchor_pixel)
            anchor_3d_point = keypoints_3d[anchor_3d_index]
            base_x, _, base_z = anchor_3d_point

            projected_keypoints: dict[str, np.ndarray] = {}
            keypoint_debug: dict[str, ProjectedKeypointDebug] = {}
            for (
                keypoint_name,
                source_2d,
                keypoint_index_2d,
                keypoint_index_3d,
            ) in settings.OFFSIDE_RELEVANT_KEYPOINTS:
                if source_2d == "wholebody":
                    keypoint_score = float(keypoint_scores_2d[player_index, keypoint_index_2d])
                    image_point_xy = keypoints_2d[keypoint_index_2d]
                else:
                    keypoint_score = float(
                        keypoint_scores_2d_h36m[player_index, keypoint_index_2d]
                    )
                    image_point_xy = keypoints_2d_h36m[keypoint_index_2d]
                keypoint_3d = keypoints_3d[keypoint_index_3d]
                apparent_ground_point = transform_point(
                    calibration.homography,
                    image_point_xy,
                )
                planar_distance = np.hypot(
                    float(keypoint_3d[0] - base_x),
                    float(keypoint_3d[2] - base_z),
                )
                if keypoint_score < settings.KEYPOINT_SCORE_THRESHOLD:
                    keypoint_debug[keypoint_name] = ProjectedKeypointDebug(
                        name=keypoint_name,
                        score_2d=keypoint_score,
                        image_point_xy=image_point_xy.astype(np.float32),
                        apparent_pitch_xy=apparent_ground_point.astype(np.float32),
                        projected_pitch_xy=None,
                        keypoint_3d=keypoint_3d.astype(np.float32),
                        planar_distance_m=float(planar_distance),
                        used=False,
                        skip_reason="score_below_threshold",
                    )
                    continue

                projected_ground_point = project_ground_point(
                    calibration.camera_center,
                    anchor_pitch_xy,
                    apparent_ground_point,
                    planar_distance,
                )
                projected_keypoints[keypoint_name] = projected_ground_point
                keypoint_debug[keypoint_name] = ProjectedKeypointDebug(
                    name=keypoint_name,
                    score_2d=keypoint_score,
                    image_point_xy=image_point_xy.astype(np.float32),
                    apparent_pitch_xy=apparent_ground_point.astype(np.float32),
                    projected_pitch_xy=projected_ground_point.astype(np.float32),
                    keypoint_3d=keypoint_3d.astype(np.float32),
                    planar_distance_m=float(planar_distance),
                    used=True,
                )

            if not projected_keypoints:
                projected_keypoints[anchor_name] = anchor_pitch_xy.astype(np.float32)

            projection_debug = PlayerProjectionDebug(
                anchor_name=anchor_name,
                anchor_pixel_xy=anchor_pixel.astype(np.float32),
                anchor_score=float(anchor_score),
                anchor_pitch_xy=anchor_pitch_xy.astype(np.float32),
                anchor_3d_index=anchor_3d_index,
                anchor_3d_point=anchor_3d_point.astype(np.float32),
                camera_center=calibration.camera_center.astype(np.float32),
                keypoints=keypoint_debug,
            )

            players.append(
                PlayerProjection(
                    index=player_index,
                    keypoints_2d=keypoints_2d,
                    keypoints_body17=body17_2d,
                    keypoint_scores_body17=keypoint_scores_2d[player_index, :17],
                    keypoints_3d=keypoints_3d,
                    foot_pixels={
                        "left_heel": keypoints_2d[settings.HEEL_LEFT_INDEX_WB],
                        "right_heel": keypoints_2d[settings.HEEL_RIGHT_INDEX_WB],
                    },
                    anchor_name=anchor_name,
                    anchor_pitch_xy=anchor_pitch_xy,
                    projected_keypoints=projected_keypoints,
                    bbox=bboxes[player_index],
                    bbox_score=float(np.asarray(bbox_scores[player_index]).squeeze()),
                    projection_debug=projection_debug,
                )
            )

        return players

    def _require_calibration(self) -> CameraCalibration:
        if self._calibration is None:
            raise RuntimeError("Calibration must be set before processing the clip.")
        return self._calibration


def _select_anchor_point(
    keypoints_2d: np.ndarray,
    keypoint_scores_2d: np.ndarray,
) -> tuple[str, np.ndarray, float, int]:
    """Select the best ground anchor available for a player."""
    heel_candidates = [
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
    ]

    reliable_heels = [
        candidate
        for candidate in heel_candidates
        if candidate[2] >= settings.KEYPOINT_SCORE_THRESHOLD
    ]
    if reliable_heels:
        name, point, _score, anchor_3d_index = max(
            reliable_heels,
            key=lambda candidate: candidate[2],
        )
        return name, point, float(_score), anchor_3d_index

    ankle_candidates = [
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
    ]
    name, point, _score, anchor_3d_index = max(
        ankle_candidates,
        key=lambda candidate: candidate[2],
    )
    return name, point, float(_score), anchor_3d_index
