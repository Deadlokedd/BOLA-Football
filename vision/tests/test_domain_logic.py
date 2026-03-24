"""Lightweight regression tests for pure domain logic."""

from __future__ import annotations

import unittest

import numpy as np

from src.domain.models import PitchPair, PlayerProjection, pitch_pairs_to_arrays
from src.domain.offside import (
    compute_offside_decision,
    infer_attack_direction_from_pitch_pairs,
)
from src.domain.projection import project_ground_point


def _player(index: int, projected_x: float) -> PlayerProjection:
    return PlayerProjection(
        index=index,
        keypoints_2d=np.zeros((133, 2), dtype=np.float32),
        keypoints_body17=np.zeros((17, 2), dtype=np.float32),
        keypoints_3d=np.zeros((17, 3), dtype=np.float32),
        foot_pixels={},
        anchor_name="left_heel",
        anchor_pitch_xy=np.zeros(2, dtype=np.float32),
        projected_keypoints={
            "nose": np.array([projected_x, 10.0], dtype=np.float32),
            "left_ankle": np.array([projected_x - 1.0, 11.0], dtype=np.float32),
        },
        bbox=np.zeros(4, dtype=np.float32),
        bbox_score=1.0,
    )


class OffsideLogicTests(unittest.TestCase):
    def test_penultimate_defender_sets_the_line(self) -> None:
        players = [
            _player(0, 60.0),
            _player(1, 55.0),
            _player(2, 55.0),
        ]
        labels = ["team_b", "team_b", "team_a"]

        decision = compute_offside_decision(players, labels)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.last_defender_index, 1)
        self.assertAlmostEqual(decision.offside_x, 55.0)
        self.assertFalse(decision.attackers[2].is_offside)

    def test_attackers_beyond_the_line_are_flagged(self) -> None:
        players = [
            _player(0, 50.0),
            _player(1, 48.0),
            _player(2, 52.5),
        ]
        labels = ["team_b", "team_b", "team_a"]

        decision = compute_offside_decision(players, labels)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertTrue(decision.attackers[2].is_offside)

    def test_leftward_attack_uses_smallest_x_as_the_leading_point(self) -> None:
        players = [
            _player(0, 40.0),
            _player(1, 45.0),
            _player(2, 39.5),
        ]
        labels = ["team_b", "team_b", "team_a"]

        decision = compute_offside_decision(players, labels, attack_direction=-1)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.attack_direction, -1)
        self.assertEqual(decision.last_defender_index, 1)
        self.assertAlmostEqual(decision.offside_x, 44.0)
        self.assertTrue(decision.attackers[2].is_offside)

    def test_direction_is_inferred_from_the_calibration_side(self) -> None:
        left_pairs = [
            PitchPair(1, (100.0, 100.0), (5.5, 10.0)),
            PitchPair(2, (110.0, 120.0), (16.5, 30.0)),
            PitchPair(3, (130.0, 140.0), (11.0, 34.0)),
        ]
        right_pairs = [
            PitchPair(26, (100.0, 100.0), (105.0, 10.0)),
            PitchPair(23, (110.0, 120.0), (94.0, 34.0)),
            PitchPair(19, (130.0, 140.0), (88.5, 30.0)),
        ]

        self.assertEqual(infer_attack_direction_from_pitch_pairs(left_pairs), -1)
        self.assertEqual(infer_attack_direction_from_pitch_pairs(right_pairs), 1)

    def test_midfield_points_are_neutral_when_inferring_direction(self) -> None:
        mixed_pairs = [
            PitchPair(15, (866.0, 287.0), (52.5, 24.85)),
            PitchPair(16, (886.0, 234.0), (52.5, 34.0)),
            PitchPair(17, (902.0, 199.0), (52.5, 43.15)),
            PitchPair(18, (920.0, 151.0), (52.5, 68.0)),
            PitchPair(12, (52.0, 182.0), (16.5, 41.31)),
            PitchPair(13, (210.0, 155.0), (16.5, 54.16)),
        ]

        self.assertEqual(infer_attack_direction_from_pitch_pairs(mixed_pairs), -1)


class ProjectionTests(unittest.TestCase):
    def test_projection_prefers_the_intersection_inside_the_visible_segment(self) -> None:
        camera_center = np.array([0.0, 0.0], dtype=np.float32)
        anchor_pitch_xy = np.array([5.0, 0.0], dtype=np.float32)
        apparent_ground_point = np.array([10.0, 0.0], dtype=np.float32)

        projected = project_ground_point(
            camera_center=camera_center,
            anchor_pitch_xy=anchor_pitch_xy,
            apparent_ground_point=apparent_ground_point,
            planar_distance=2.0,
        )

        np.testing.assert_allclose(projected, np.array([7.0, 0.0], dtype=np.float32))


class PitchPairTests(unittest.TestCase):
    def test_pitch_pair_accepts_legacy_json_shape(self) -> None:
        pair = PitchPair.from_dict(
            {
                "id": 19,
                "img_pt": [1017, 707],
                "pitch_pt": [88.5, 13.84],
            }
        )

        image_points, pitch_points = pitch_pairs_to_arrays([pair])

        self.assertEqual(pair.point_id, 19)
        self.assertEqual(pair.to_dict()["point_id"], 19)
        np.testing.assert_allclose(image_points[0], np.array([1017.0, 707.0]))
        np.testing.assert_allclose(pitch_points[0], np.array([88.5, 13.84]))
