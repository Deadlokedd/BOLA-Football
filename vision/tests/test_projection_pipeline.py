"""Regression tests for pose-to-pitch projection helpers."""

from __future__ import annotations

import unittest

import numpy as np

from src.domain import settings
from src.domain.models import CameraCalibration
from src.services.offside_pipeline import OffsidePipeline
from src.services.pose_estimator import PoseEstimator


class PoseEstimatorMappingTests(unittest.TestCase):
    def test_wholebody_scores_are_translated_to_h36m_layout(self) -> None:
        scores = np.zeros((1, 133), dtype=np.float32)
        scores[0, 0] = 0.4   # nose -> neck_base
        scores[0, 1] = 0.8   # left eye
        scores[0, 2] = 0.6   # right eye
        scores[0, 5] = 0.3   # left shoulder
        scores[0, 6] = 0.5   # right shoulder
        scores[0, 11] = 0.7  # left hip
        scores[0, 12] = 0.9  # right hip
        scores[0, 13] = 0.2  # left knee
        scores[0, 14] = 0.4  # right knee
        scores[0, 15] = 0.55  # left ankle
        scores[0, 16] = 0.65  # right ankle

        converted = PoseEstimator._wholebody133_scores_to_h36m17(scores)

        self.assertAlmostEqual(float(converted[0, settings.H36M_ROOT_INDEX]), 0.8)
        self.assertAlmostEqual(float(converted[0, settings.H36M_THORAX_INDEX]), 0.4)
        self.assertAlmostEqual(float(converted[0, settings.H36M_SPINE_INDEX]), 0.6)
        self.assertAlmostEqual(float(converted[0, settings.H36M_NECK_BASE_INDEX]), 0.4)
        self.assertAlmostEqual(float(converted[0, settings.H36M_HEAD_INDEX]), 0.7)
        self.assertAlmostEqual(float(converted[0, settings.H36M_LEFT_FOOT_INDEX]), 0.55)
        self.assertAlmostEqual(float(converted[0, settings.H36M_RIGHT_FOOT_INDEX]), 0.65)


class ProjectionPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = OffsidePipeline(estimator=object())
        self.calibration = CameraCalibration(
            homography=np.eye(3, dtype=np.float32),
            camera_center=np.zeros(2, dtype=np.float32),
        )

    def test_projection_discards_low_confidence_keypoints(self) -> None:
        pose_result = self._pose_result()
        pose_result["keypoint_scores_2d_h36m"][0, settings.H36M_HEAD_INDEX] = 0.95
        pose_result["keypoints_2d_h36m"][0, settings.H36M_HEAD_INDEX] = np.array(
            [7.0, 0.0],
            dtype=np.float32,
        )
        pose_result["keypoints_3d"][0, settings.H36M_HEAD_INDEX] = np.array(
            [2.0, 0.0, 0.0],
            dtype=np.float32,
        )

        players = self.pipeline._project_players(pose_result, self.calibration)

        self.assertEqual(len(players), 1)
        self.assertEqual(set(players[0].projected_keypoints), {"head"})
        self.assertIsNotNone(players[0].projection_debug)
        assert players[0].projection_debug is not None
        self.assertTrue(players[0].projection_debug.keypoints["head"].used)
        self.assertEqual(
            players[0].projection_debug.keypoints["left_shoulder"].skip_reason,
            "score_below_threshold",
        )

    def test_projection_falls_back_to_anchor_when_no_keypoint_is_reliable(self) -> None:
        pose_result = self._pose_result()

        players = self.pipeline._project_players(pose_result, self.calibration)

        self.assertEqual(len(players), 1)
        self.assertEqual(players[0].anchor_name, "left_ankle")
        self.assertEqual(set(players[0].projected_keypoints), {"left_ankle"})
        np.testing.assert_allclose(
            players[0].projected_keypoints["left_ankle"],
            players[0].anchor_pitch_xy,
        )
        self.assertAlmostEqual(players[0].projection_debug.anchor_score, 0.0)
        self.assertEqual(players[0].projection_debug.anchor_name, "left_ankle")

    @staticmethod
    def _pose_result() -> dict[str, np.ndarray]:
        keypoints_2d = np.zeros((1, 133, 2), dtype=np.float32)
        keypoints_2d[0, settings.HEEL_LEFT_INDEX_WB] = np.array([5.0, 0.0], dtype=np.float32)
        keypoints_2d[0, settings.HEEL_RIGHT_INDEX_WB] = np.array([6.0, 0.0], dtype=np.float32)
        keypoints_2d[0, settings.ANKLE_LEFT_INDEX] = np.array([5.0, 0.0], dtype=np.float32)
        keypoints_2d[0, settings.ANKLE_RIGHT_INDEX] = np.array([6.0, 0.0], dtype=np.float32)

        keypoint_scores_2d = np.zeros((1, 133), dtype=np.float32)

        return {
            "keypoints_2d": keypoints_2d,
            "keypoints_2d_h36m": np.zeros((1, 17, 2), dtype=np.float32),
            "keypoints_3d": np.zeros((1, 17, 3), dtype=np.float32),
            "keypoint_scores_2d": keypoint_scores_2d,
            "keypoint_scores_2d_h36m": np.zeros((1, 17), dtype=np.float32),
            "bboxes": np.zeros((1, 4), dtype=np.float32),
            "bbox_scores": np.ones((1,), dtype=np.float32),
        }
