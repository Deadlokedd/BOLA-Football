"""Tests for automatic uniform color classification."""

from __future__ import annotations

import unittest

import numpy as np

from vision.src.domain import settings
from vision.src.domain.models import PlayerProjection
from vision.src.services.team_color_classifier import (
    UniformColorSample,
    UniformClusterResult,
    body_rect_for_crop,
    build_labels_from_clusters,
    build_team_color_profile,
    clip_box,
    cluster_samples,
    extract_uniform_crop_boxes,
    expand_box,
    extract_uniform_body_boxes,
    extract_body_mask,
    rect_to_mask,
)


def _player(
    index: int,
    bbox: tuple[float, float, float, float] = (10, 10, 20, 40),
) -> PlayerProjection:
    return PlayerProjection(
        index=index,
        keypoints_body17=np.zeros((17, 2), dtype=np.float32),
        anchor_name="left_heel",
        anchor_pitch_xy=np.zeros(2, dtype=np.float32),
        projected_keypoints={"left_heel": np.zeros(2, dtype=np.float32)},
        bbox=np.array(bbox, dtype=np.float32),
        bbox_score=0.9,
    )


def _sample(player_index: int, color_ab: tuple[float, float]) -> UniformColorSample:
    return UniformColorSample(
        player_index=player_index,
        box=(0, 0, 10, 20),
        crop_box=(0, 0, 10, 20),
        body_box=(2, 2, 8, 12),
        body_rect_sr=(2, 2, 8, 12),
        color_ab=np.array(color_ab, dtype=np.float32),
        feature=np.zeros(6, dtype=np.float32),
        mean_rgb=(0, 0, 0),
        sr_used="none",
        foreground_method="rect",
        body_method="rect",
        color_mode="all",
    )


class TeamColorClassifierTest(unittest.TestCase):
    def test_clip_and_expand_box(self) -> None:
        self.assertEqual(clip_box((-5, 2, 120, 101), 100, 100), (0, 2, 100, 100))
        self.assertEqual(
            expand_box((40, 40, 50, 50), 100, 100, margin=0.0, min_side=44),
            (23, 23, 67, 67),
        )

    def test_body_rect_uses_torso_and_shorts_roi(self) -> None:
        self.assertEqual(body_rect_for_crop((100, 50)), (10, 8, 40, 64))

    def test_body_mask_falls_back_to_rect_when_grabcut_is_too_small(self) -> None:
        crop = np.zeros((60, 40, 3), dtype=np.uint8)
        foreground = np.zeros((60, 40), dtype=np.uint8)
        body_rect, _clean_foreground, body_mask, method = extract_body_mask(
            crop,
            foreground,
        )

        self.assertEqual(method, "rect")
        np.testing.assert_array_equal(body_mask, rect_to_mask(crop.shape[:2], body_rect))

    def test_extract_uniform_crop_boxes_returns_full_and_body_crops(self) -> None:
        frame = np.full((120, 120, 3), (255, 0, 0), dtype=np.uint8)
        players = [_player(0, (40, 30, 70, 100))]

        crop_boxes = extract_uniform_crop_boxes(frame, players)
        body_boxes = extract_uniform_body_boxes(frame, players)

        self.assertEqual(set(crop_boxes), {0})
        self.assertEqual(set(body_boxes), {0})
        self.assertEqual(body_boxes[0], crop_boxes[0].body_box)
        self.assertNotEqual(crop_boxes[0].body_box, crop_boxes[0].crop_box)

    def test_clusters_two_clear_uniform_colors(self) -> None:
        samples = [
            _sample(0, (155.0, 80.0)),
            _sample(1, (156.0, 82.0)),
            _sample(2, (90.0, 175.0)),
            _sample(3, (92.0, 177.0)),
        ]

        cluster_by_player, centers = cluster_samples(samples)

        self.assertEqual(centers.shape, (2, 2))
        self.assertEqual(cluster_by_player[0], cluster_by_player[1])
        self.assertEqual(cluster_by_player[2], cluster_by_player[3])
        self.assertNotEqual(cluster_by_player[0], cluster_by_player[2])

    def test_labels_map_attacker_defender_goalkeeper_and_referee(self) -> None:
        players = [_player(index) for index in range(5)]
        labels = build_labels_from_clusters(
            players,
            {0: 0, 1: 1, 2: 1},
            attacking_cluster_id=1,
            goalkeeper_index=3,
            referee_index=4,
        )

        self.assertEqual(labels[0], settings.DEFENDING_TEAM_LABEL)
        self.assertEqual(labels[1], settings.ATTACKING_TEAM_LABEL)
        self.assertEqual(labels[2], settings.ATTACKING_TEAM_LABEL)
        self.assertEqual(labels[3], settings.DEFENDING_TEAM_LABEL)
        self.assertEqual(labels[4], settings.REFEREE_LABEL)

    def test_build_team_color_profile_generates_team_and_special_radii(self) -> None:
        players = [_player(index) for index in range(6)]
        cluster_result = UniformClusterResult(
            samples=[
                _sample(0, (150.0, 80.0)),
                _sample(1, (154.0, 82.0)),
                _sample(2, (92.0, 176.0)),
                _sample(3, (95.0, 179.0)),
            ],
            invalid_player_indices=[],
            cluster_by_player={0: 0, 1: 0, 2: 1, 3: 1},
            centers=np.array([[152.0, 81.0], [93.5, 177.5]], dtype=np.float32),
        )
        referee_sample = _sample(4, (120.0, 140.0))
        goalkeeper_sample = _sample(5, (108.0, 190.0))

        def fake_extract_role_sample(_frame, _players, player_index):
            if player_index == 4:
                return referee_sample
            if player_index == 5:
                return goalkeeper_sample
            return None

        with unittest.mock.patch(
            "vision.src.services.team_color_classifier._extract_role_sample",
            side_effect=fake_extract_role_sample,
        ):
            profile = build_team_color_profile(
                np.zeros((100, 100, 3), dtype=np.uint8),
                players,
                cluster_result,
                attacking_cluster_id=0,
                attack_direction=1,
                special_roles={"referee": 4, "goalkeeper": 5},
            )

        self.assertIsNotNone(profile.team_a_radius)
        self.assertIsNotNone(profile.team_b_radius)
        self.assertGreater(float(profile.team_a_radius), 0.0)
        self.assertGreater(float(profile.team_b_radius), 0.0)
        self.assertIsNotNone(profile.referee_radius)
        self.assertIsNotNone(profile.goalkeeper_defender_radius)
        self.assertGreaterEqual(
            float(profile.referee_radius),
            settings.UNIFORM_ROLE_RADIUS_MIN,
        )
        self.assertLessEqual(
            float(profile.referee_radius),
            settings.UNIFORM_ROLE_RADIUS_MAX,
        )


if __name__ == "__main__":
    unittest.main()
