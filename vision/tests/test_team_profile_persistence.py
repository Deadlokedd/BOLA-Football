"""Tests for reusable team-profile persistence and automatic labelling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vision.src.domain import settings
from vision.src.domain.models import PlayerProjection, TeamColorProfile
from vision.src.io.storage import ProjectStorage
from vision.src.services.team_color_classifier import (
    UniformColorSample,
    build_labels_from_color_profile,
)


class TeamProfilePersistenceTest(unittest.TestCase):
    def test_project_storage_round_trips_calibration_artifacts_by_storage_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            preload_dir = Path(temp_dir)
            with patch("vision.src.io.storage.paths.PRELOAD_DIR", preload_dir):
                storage = ProjectStorage("dummy.mp4", 12.5, storage_key="rtsp:test")
                storage.save_calibration_artifacts(
                    {
                        "homography_plane.jpg": np.full(
                            (12, 12, 3),
                            40,
                            dtype=np.uint8,
                        ),
                        "teams_cluster.jpg": np.full(
                            (12, 12, 3),
                            180,
                            dtype=np.uint8,
                        ),
                    }
                )
                loaded = storage.load_calibration_artifacts()

        self.assertEqual(
            sorted(loaded.keys()),
            ["homography_plane.jpg", "teams_cluster.jpg"],
        )
        self.assertTrue(all(payload for payload in loaded.values()))

    def test_project_storage_round_trips_team_profile_by_storage_key(self) -> None:
        profile = TeamColorProfile(
            attack_direction=1,
            team_a_color_ab=np.array([12.0, 5.0], dtype=np.float32),
            team_b_color_ab=np.array([-8.0, 17.0], dtype=np.float32),
            team_a_radius=7.5,
            team_b_radius=8.25,
            team_a_mean_rgb=(220, 20, 20),
            team_b_mean_rgb=(20, 20, 220),
            referee_color_ab=np.array([1.0, 1.0], dtype=np.float32),
            referee_radius=4.5,
            goalkeeper_defender_color_ab=np.array([-10.0, 25.0], dtype=np.float32),
            goalkeeper_defender_radius=5.25,
            referee_mean_rgb=(250, 240, 30),
            goalkeeper_defender_mean_rgb=(40, 200, 40),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            preload_dir = Path(temp_dir)
            with patch("vision.src.io.storage.paths.PRELOAD_DIR", preload_dir):
                storage = ProjectStorage("dummy.mp4", 12.5, storage_key="rtsp:test")
                storage.save_team_profile(
                    profile,
                    frame_space="raw",
                    intrinsics_signature=None,
                    intrinsics_source=None,
                    source_id="rtsp:test",
                )
                loaded = storage.load_team_profile(
                    expected_frame_space="raw",
                    expected_intrinsics_signature=None,
                )
                self.assertIsNotNone(loaded)
                self.assertTrue(np.allclose(loaded.team_a_color_ab, profile.team_a_color_ab))
                self.assertTrue(np.allclose(loaded.team_b_color_ab, profile.team_b_color_ab))
                self.assertEqual(loaded.attack_direction, 1)
                self.assertAlmostEqual(float(loaded.team_a_radius), 7.5)
                self.assertAlmostEqual(float(loaded.team_b_radius), 8.25)
                self.assertAlmostEqual(float(loaded.referee_radius), 4.5)
                self.assertAlmostEqual(
                    float(loaded.goalkeeper_defender_radius),
                    5.25,
                )

                incompatible = storage.load_team_profile(
                    expected_frame_space="undistorted_optimal_alpha0",
                    expected_intrinsics_signature=None,
                )
                self.assertIsNone(incompatible)

    def test_project_storage_can_clear_reusable_calibration_by_storage_key(self) -> None:
        profile = TeamColorProfile(
            attack_direction=1,
            team_a_color_ab=np.array([12.0, 5.0], dtype=np.float32),
            team_b_color_ab=np.array([-8.0, 17.0], dtype=np.float32),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            preload_dir = Path(temp_dir)
            with patch("vision.src.io.storage.paths.PRELOAD_DIR", preload_dir):
                storage = ProjectStorage("dummy.mp4", 12.5, storage_key="rtsp:test")
                storage.save_pitch_pairs([])
                storage.save_team_profile(profile)
                storage.save_calibration_artifacts(
                    {
                        "homography_plane.jpg": np.full((4, 4, 3), 40, dtype=np.uint8),
                    }
                )

                storage.clear_reusable_calibration()

                self.assertFalse(storage.pitch_pairs_path.exists())
                self.assertFalse(storage.team_profile_path.exists())
                self.assertFalse(storage.calibration_artifacts_dir.exists())

    def test_team_profile_from_dict_accepts_legacy_payload_without_radii(self) -> None:
        legacy_payload = {
            "attack_direction": 1,
            "team_a_color_ab": [12.0, 5.0],
            "team_b_color_ab": [-8.0, 17.0],
            "team_a_mean_rgb": [220, 20, 20],
            "team_b_mean_rgb": [20, 20, 220],
            "referee_color_ab": [1.0, 1.0],
            "goalkeeper_defender_color_ab": [-10.0, 25.0],
        }

        profile = TeamColorProfile.from_dict(legacy_payload)

        self.assertIsNone(profile.team_a_radius)
        self.assertIsNone(profile.team_b_radius)
        self.assertIsNone(profile.referee_radius)
        self.assertIsNone(profile.goalkeeper_defender_radius)

    def test_build_labels_from_color_profile_prefers_special_roles_with_radii(self) -> None:
        players = [
            PlayerProjection(
                index=0,
                keypoints_body17=np.zeros((17, 2), dtype=np.float32),
                keypoint_scores_body17=np.zeros(17, dtype=np.float32),
                anchor_name="left_heel",
                anchor_pitch_xy=np.zeros(2, dtype=np.float32),
                projected_keypoints={"left_heel": np.zeros(2, dtype=np.float32)},
                bbox=np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32),
                bbox_score=1.0,
            ),
            PlayerProjection(
                index=1,
                keypoints_body17=np.zeros((17, 2), dtype=np.float32),
                keypoint_scores_body17=np.zeros(17, dtype=np.float32),
                anchor_name="left_heel",
                anchor_pitch_xy=np.zeros(2, dtype=np.float32),
                projected_keypoints={"left_heel": np.zeros(2, dtype=np.float32)},
                bbox=np.array([12.0, 0.0, 22.0, 10.0], dtype=np.float32),
                bbox_score=1.0,
            ),
            PlayerProjection(
                index=2,
                keypoints_body17=np.zeros((17, 2), dtype=np.float32),
                keypoint_scores_body17=np.zeros(17, dtype=np.float32),
                anchor_name="left_heel",
                anchor_pitch_xy=np.zeros(2, dtype=np.float32),
                projected_keypoints={"left_heel": np.zeros(2, dtype=np.float32)},
                bbox=np.array([24.0, 0.0, 34.0, 10.0], dtype=np.float32),
                bbox_score=1.0,
            ),
        ]
        profile = TeamColorProfile(
            attack_direction=1,
            team_a_color_ab=np.array([30.0, 30.0], dtype=np.float32),
            team_b_color_ab=np.array([-30.0, -30.0], dtype=np.float32),
            team_a_radius=8.0,
            team_b_radius=8.0,
            referee_color_ab=np.array([0.0, 0.0], dtype=np.float32),
            referee_radius=5.0,
            goalkeeper_defender_color_ab=np.array([-12.0, -12.0], dtype=np.float32),
            goalkeeper_defender_radius=4.5,
        )
        samples = {
            0: UniformColorSample(
                player_index=0,
                box=(0, 0, 1, 1),
                crop_box=(0, 0, 1, 1),
                body_box=(0, 0, 1, 1),
                body_rect_sr=(0, 0, 1, 1),
                color_ab=np.array([2.0, 1.5], dtype=np.float32),
                feature=np.zeros(6, dtype=np.float32),
                mean_rgb=(240, 230, 30),
                sr_used="none",
                foreground_method="rect",
                body_method="body",
                color_mode="all",
            ),
            1: UniformColorSample(
                player_index=1,
                box=(0, 0, 1, 1),
                crop_box=(0, 0, 1, 1),
                body_box=(0, 0, 1, 1),
                body_rect_sr=(0, 0, 1, 1),
                color_ab=np.array([-11.0, -10.5], dtype=np.float32),
                feature=np.zeros(6, dtype=np.float32),
                mean_rgb=(50, 180, 50),
                sr_used="none",
                foreground_method="rect",
                body_method="body",
                color_mode="all",
            ),
            2: UniformColorSample(
                player_index=2,
                box=(0, 0, 1, 1),
                crop_box=(0, 0, 1, 1),
                body_box=(0, 0, 1, 1),
                body_rect_sr=(0, 0, 1, 1),
                color_ab=np.array([28.0, 27.0], dtype=np.float32),
                feature=np.zeros(6, dtype=np.float32),
                mean_rgb=(220, 40, 40),
                sr_used="none",
                foreground_method="rect",
                body_method="body",
                color_mode="all",
            ),
        }

        def fake_extract_uniform_sample(_frame, player, *, sr_engine=None, sr_backend="lanczos"):
            del sr_engine, sr_backend
            return samples[player.index]

        with patch(
            "vision.src.services.team_color_classifier.load_superres_engine",
            return_value=(None, "lanczos"),
        ), patch(
            "vision.src.services.team_color_classifier.extract_uniform_sample",
            side_effect=fake_extract_uniform_sample,
        ):
            labels = build_labels_from_color_profile(
                np.zeros((20, 20, 3), dtype=np.uint8),
                players,
                profile,
            )

        self.assertEqual(labels[0], settings.REFEREE_LABEL)
        self.assertEqual(labels[1], settings.DEFENDING_TEAM_LABEL)
        self.assertEqual(labels[2], settings.ATTACKING_TEAM_LABEL)

    def test_build_labels_from_color_profile_falls_back_to_nearest_team_outside_radii(self) -> None:
        players = [
            PlayerProjection(
                index=0,
                keypoints_body17=np.zeros((17, 2), dtype=np.float32),
                keypoint_scores_body17=np.zeros(17, dtype=np.float32),
                anchor_name="left_heel",
                anchor_pitch_xy=np.zeros(2, dtype=np.float32),
                projected_keypoints={"left_heel": np.zeros(2, dtype=np.float32)},
                bbox=np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32),
                bbox_score=1.0,
            ),
        ]
        profile = TeamColorProfile(
            attack_direction=1,
            team_a_color_ab=np.array([30.0, 30.0], dtype=np.float32),
            team_b_color_ab=np.array([-30.0, -30.0], dtype=np.float32),
            team_a_radius=4.0,
            team_b_radius=4.0,
        )
        samples = {
            0: UniformColorSample(
                player_index=0,
                box=(0, 0, 1, 1),
                crop_box=(0, 0, 1, 1),
                body_box=(0, 0, 1, 1),
                body_rect_sr=(0, 0, 1, 1),
                color_ab=np.array([16.0, 16.0], dtype=np.float32),
                feature=np.zeros(6, dtype=np.float32),
                mean_rgb=(220, 40, 40),
                sr_used="none",
                foreground_method="rect",
                body_method="body",
                color_mode="all",
            ),
        }

        def fake_extract_uniform_sample(_frame, player, *, sr_engine=None, sr_backend="lanczos"):
            del sr_engine, sr_backend
            return samples[player.index]

        with patch(
            "vision.src.services.team_color_classifier.load_superres_engine",
            return_value=(None, "lanczos"),
        ), patch(
            "vision.src.services.team_color_classifier.extract_uniform_sample",
            side_effect=fake_extract_uniform_sample,
        ):
            labels = build_labels_from_color_profile(
                np.zeros((20, 20, 3), dtype=np.uint8),
                players,
                profile,
            )

        self.assertEqual(labels[0], settings.ATTACKING_TEAM_LABEL)

    def test_build_labels_from_legacy_color_profile_keeps_distance_logic(self) -> None:
        players = [
            PlayerProjection(
                index=0,
                keypoints_body17=np.zeros((17, 2), dtype=np.float32),
                keypoint_scores_body17=np.zeros(17, dtype=np.float32),
                anchor_name="left_heel",
                anchor_pitch_xy=np.zeros(2, dtype=np.float32),
                projected_keypoints={"left_heel": np.zeros(2, dtype=np.float32)},
                bbox=np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32),
                bbox_score=1.0,
            ),
        ]
        profile = TeamColorProfile(
            attack_direction=1,
            team_a_color_ab=np.array([30.0, 30.0], dtype=np.float32),
            team_b_color_ab=np.array([-30.0, -30.0], dtype=np.float32),
            referee_color_ab=np.array([0.0, 0.0], dtype=np.float32),
        )
        samples = {
            0: UniformColorSample(
                player_index=0,
                box=(0, 0, 1, 1),
                crop_box=(0, 0, 1, 1),
                body_box=(0, 0, 1, 1),
                body_rect_sr=(0, 0, 1, 1),
                color_ab=np.array([1.5, 1.0], dtype=np.float32),
                feature=np.zeros(6, dtype=np.float32),
                mean_rgb=(240, 230, 30),
                sr_used="none",
                foreground_method="rect",
                body_method="body",
                color_mode="all",
            ),
        }

        def fake_extract_uniform_sample(_frame, player, *, sr_engine=None, sr_backend="lanczos"):
            del sr_engine, sr_backend
            return samples[player.index]

        with patch(
            "vision.src.services.team_color_classifier.load_superres_engine",
            return_value=(None, "lanczos"),
        ), patch(
            "vision.src.services.team_color_classifier.extract_uniform_sample",
            side_effect=fake_extract_uniform_sample,
        ):
            labels = build_labels_from_color_profile(
                np.zeros((20, 20, 3), dtype=np.uint8),
                players,
                profile,
            )

        self.assertEqual(labels[0], settings.REFEREE_LABEL)


if __name__ == "__main__":
    unittest.main()
