"""Focused tests for projection retention and raw-camera calibration mode."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vision.src.app.session import WorkflowSession
from vision.src.domain import settings
from vision.src.domain.calibration import build_default_camera_matrix
from vision.src.domain.models import CameraCalibration, FrameProcessingResult, PlayerProjection
from vision.src.domain.projection import project_ground_point
from vision.src.io.video import FrameWindow
from vision.src.services.offside_pipeline import OffsidePipeline
from vision.src.services.team_color_classifier import UniformColorSample, UniformClusterResult


class ProjectionAndCalibrationModeTest(unittest.TestCase):
    def test_compute_outputs_adds_team_cluster_map_debug_artifact(self) -> None:
        def _player(
            index: int,
            bbox: tuple[float, float, float, float],
            projected_x: float,
        ) -> PlayerProjection:
            return PlayerProjection(
                index=index,
                keypoints_body17=np.zeros((17, 2), dtype=np.float32),
                anchor_name="left_heel",
                anchor_pitch_xy=np.zeros(2, dtype=np.float32),
                projected_keypoints={
                    "left_heel": np.array((projected_x, 10.0), dtype=np.float32),
                },
                bbox=np.array(bbox, dtype=np.float32),
                bbox_score=0.95,
            )

        def _sample(
            player_index: int,
            color_ab: tuple[float, float],
            cluster_id: int,
            mean_rgb: tuple[int, int, int],
        ) -> UniformColorSample:
            return UniformColorSample(
                player_index=player_index,
                box=(0, 0, 10, 20),
                crop_box=(0, 0, 10, 20),
                body_box=(2, 2, 8, 12),
                body_rect_sr=(2, 2, 8, 12),
                color_ab=np.array(color_ab, dtype=np.float32),
                feature=np.zeros(6, dtype=np.float32),
                mean_rgb=mean_rgb,
                sr_used="none",
                foreground_method="rect",
                body_method="rect",
                color_mode="all",
                cluster_id=cluster_id,
            )

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        players = [
            _player(0, (10, 20, 30, 90), projected_x=30.0),
            _player(1, (40, 20, 60, 90), projected_x=20.0),
            _player(2, (70, 20, 90, 90), projected_x=10.0),
        ]
        cluster_result = UniformClusterResult(
            samples=[
                _sample(0, (152.0, 86.0), 0, (220, 40, 40)),
                _sample(1, (91.0, 174.0), 1, (40, 40, 220)),
                _sample(2, (96.0, 179.0), 1, (30, 60, 210)),
            ],
            invalid_player_indices=[],
            cluster_by_player={0: 0, 1: 1, 2: 1},
            centers=np.array([[152.0, 86.0], [93.5, 176.5]], dtype=np.float32),
        )

        session = WorkflowSession(
            video_file="dummy.mp4",
            target_sec=0.0,
            source_video="live:test",
        )
        session.calibration = CameraCalibration(
            homography=np.eye(3, dtype=np.float32),
            camera_center=np.array((0.0, 0.0), dtype=np.float32),
            camera_center_3d=np.array((0.0, 0.0, 10.0), dtype=np.float64),
            pitch_pairs=[],
        )
        session.frame_result = FrameProcessingResult(frame=frame, players=players)
        session.labels = [
            settings.ATTACKING_TEAM_LABEL,
            settings.DEFENDING_TEAM_LABEL,
            settings.DEFENDING_TEAM_LABEL,
        ]
        session.attack_direction = 1
        session.cluster_result = cluster_result
        session.attacking_cluster_id = 0
        session.special_roles = {}
        session.ensure_processed = lambda: session.frame_result  # type: ignore[method-assign]

        with patch(
            "vision.src.app.session.draw_frame",
            return_value=frame.copy(),
        ), patch(
            "vision.src.app.session.draw_birds_eye",
            return_value=frame.copy(),
        ), patch(
            "vision.src.app.session.render_projection_debug_artifacts",
            return_value={},
        ):
            session.compute_outputs()

        self.assertIn("teams_cluster_map.jpg", session.debug_images)
        self.assertEqual(
            session.debug_images["teams_cluster_map.jpg"].ndim,
            3,
        )
        self.assertIsNotNone(session.team_profile)

    def test_project_ground_point_pulls_apparent_point_back_by_height_ratio(self) -> None:
        # Keypoint at half the camera height: ground footprint sits halfway between
        # camera footprint and the homography-based apparent point.
        projected = project_ground_point(
            camera_center_xy=np.array((0.0, 0.0), dtype=np.float64),
            camera_height_m=10.0,
            apparent_ground_point=np.array((10.0, 0.0), dtype=np.float64),
            keypoint_height_m=5.0,
        )

        self.assertTrue(np.allclose(projected, np.array((5.0, 0.0), dtype=np.float32)))

    def test_project_ground_point_falls_back_for_ground_level_keypoints(self) -> None:
        # A keypoint already on the ground keeps the homography projection.
        apparent = np.array((4.0, 7.0), dtype=np.float64)
        projected = project_ground_point(
            camera_center_xy=np.array((0.0, 0.0), dtype=np.float64),
            camera_height_m=10.0,
            apparent_ground_point=apparent,
            keypoint_height_m=0.0,
        )

        self.assertTrue(np.allclose(projected, apparent.astype(np.float32)))

    def test_project_players_keeps_relevant_non_ankle_keypoints(self) -> None:
        calibration = CameraCalibration(
            homography=np.eye(3, dtype=np.float32),
            camera_center=np.array((0.0, 0.0), dtype=np.float32),
            camera_center_3d=np.array((0.0, 0.0, 10.0), dtype=np.float64),
            pitch_pairs=[],
        )
        keypoints_2d = np.zeros((1, 133, 2), dtype=np.float32)
        keypoint_scores_2d = np.zeros((1, 133), dtype=np.float32)
        keypoints_2d_h36m = np.zeros((1, 17, 2), dtype=np.float32)
        keypoint_scores_2d_h36m = np.zeros((1, 17), dtype=np.float32)
        keypoints_3d = np.zeros((1, 17, 3), dtype=np.float32)

        keypoints_2d[0, settings.HEEL_LEFT_INDEX_WB] = np.array((1.0, 0.0), dtype=np.float32)
        keypoint_scores_2d[0, settings.HEEL_LEFT_INDEX_WB] = 1.0
        keypoints_2d_h36m[0, settings.H36M_HEAD_INDEX] = np.array((1.0, 1.0), dtype=np.float32)
        keypoint_scores_2d_h36m[0, settings.H36M_HEAD_INDEX] = 1.0
        keypoints_3d[0, settings.H36M_HEAD_INDEX] = np.array((0.4, 0.0, 0.0), dtype=np.float32)

        pose_result = {
            "keypoints_2d": keypoints_2d,
            "keypoint_scores_2d": keypoint_scores_2d,
            "keypoints_2d_h36m": keypoints_2d_h36m,
            "keypoint_scores_2d_h36m": keypoint_scores_2d_h36m,
            "keypoints_3d": keypoints_3d,
            "bboxes": np.array([(10.0, 20.0, 30.0, 60.0)], dtype=np.float32),
            "bbox_scores": np.array([0.95], dtype=np.float32),
        }

        pipeline = OffsidePipeline(estimator=object())
        players = pipeline._project_players(pose_result, calibration)

        self.assertEqual(len(players), 1)
        self.assertIn("head", players[0].projected_keypoints)
        self.assertTrue(players[0].projection_debug.keypoints["head"].used)

    def test_prepare_without_lens_correction_uses_legacy_default_camera_matrix(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_window = FrameWindow(
            frames=[frame],
            target_frame_index=0,
            source_fps=30.0,
            source_start_frame=0,
            source_target_frame=0,
        )

        with patch("vision.src.app.session.OffsidePipeline"), patch(
            "vision.src.app.session.load_camera_intrinsics",
        ) as load_intrinsics, patch(
            "vision.src.app.session.read_frame_window",
            return_value=frame_window,
        ), patch(
            "vision.src.app.session.read_frame_by_index",
            return_value=frame.copy(),
        ), patch(
            "vision.src.app.session.ProjectStorage.prepare_output_dirs",
        ), patch(
            "vision.src.app.session.ProjectStorage.video_path",
            return_value=Path("dummy.mp4"),
        ), patch(
            "vision.src.app.session.ProjectStorage.load_pitch_pairs",
            return_value=None,
        ):
            session = WorkflowSession(
                apply_lens_correction=False,
                source_video="dummy.mp4",
                target_sec=0.0,
            )
            session.prepare()

        expected_camera_matrix = build_default_camera_matrix(
            image_width=640,
            image_height=480,
        )
        self.assertIsNone(session.intrinsics)
        self.assertTrue(np.allclose(session.resolved_camera_matrix, expected_camera_matrix))
        self.assertTrue(
            np.array_equal(
                session.calibration_dist_coeffs,
                np.zeros((4, 1), dtype=np.float64),
            )
        )
        self.assertIsNone(session.cache_metadata["intrinsics_signature"])
        self.assertIsNone(session.cache_metadata["intrinsics_source"])
        load_intrinsics.assert_not_called()


if __name__ == "__main__":
    unittest.main()
