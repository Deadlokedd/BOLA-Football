"""Tests for teams_cluster debug rendering."""

from __future__ import annotations

import unittest

import numpy as np

from vision.src.domain import settings
from vision.src.domain.models import AttackerState, OffsideDecision, PitchPair, PlayerProjection
from vision.src.rendering.debug_visualization import (
    _draw_projected_point_run,
    _projected_points_are_continuous,
    _role_icon_for_label,
    draw_homography_plane_debug,
    draw_projection_debug_pitch,
    draw_projection_debug_frame,
)
from vision.src.rendering.team_cluster_map import draw_team_cluster_debug_map
from vision.src.rendering.visualization import (
    _draw_state_tag,
    _pitch_to_canvas,
    _player_ground_ring_on_frame,
    draw_birds_eye,
    draw_frame,
)
from vision.src.services.team_color_classifier import (
    TeamClusterDebugPoint,
    TeamClusterDebugSnapshot,
)
from vision.src.ui.style import COLOR_BLUE, PALETTE


def _player(
    index: int,
    bbox: tuple[float, float, float, float],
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


def _player_with_ankles(
    index: int,
    bbox: tuple[float, float, float, float],
    left_ankle: tuple[float, float],
    right_ankle: tuple[float, float],
) -> PlayerProjection:
    keypoints = np.zeros((17, 2), dtype=np.float32)
    keypoints[settings.ANKLE_LEFT_INDEX] = np.array(left_ankle, dtype=np.float32)
    keypoints[settings.ANKLE_RIGHT_INDEX] = np.array(right_ankle, dtype=np.float32)
    scores = np.ones(17, dtype=np.float32)
    return PlayerProjection(
        index=index,
        keypoints_body17=keypoints,
        anchor_name="left_heel",
        anchor_pitch_xy=np.zeros(2, dtype=np.float32),
        projected_keypoints={"left_heel": np.zeros(2, dtype=np.float32)},
        bbox=np.array(bbox, dtype=np.float32),
        bbox_score=0.9,
        keypoint_scores_body17=scores,
    )


class DebugVisualizationTest(unittest.TestCase):
    def test_team_cluster_map_renders_points_centers_and_radii(self) -> None:
        snapshot_without_radii = TeamClusterDebugSnapshot(
            points=[
                TeamClusterDebugPoint(
                    player_index=3,
                    color_ab=np.array((150.0, 95.0), dtype=np.float32),
                    mean_rgb=(210, 40, 40),
                    label=settings.ATTACKING_TEAM_LABEL,
                    cluster_id=0,
                    team_a_distance=4.0,
                    team_b_distance=68.0,
                ),
                TeamClusterDebugPoint(
                    player_index=8,
                    color_ab=np.array((82.0, 180.0), dtype=np.float32),
                    mean_rgb=(40, 60, 210),
                    label=settings.DEFENDING_TEAM_LABEL,
                    cluster_id=1,
                    team_a_distance=79.0,
                    team_b_distance=5.0,
                ),
            ],
            invalid_player_indices=[11],
            excluded_player_indices=[12],
            team_a_center=np.array((148.0, 92.0), dtype=np.float32),
            team_b_center=np.array((84.0, 178.0), dtype=np.float32),
            team_a_radius=None,
            team_b_radius=None,
        )
        snapshot_with_radii = TeamClusterDebugSnapshot(
            points=snapshot_without_radii.points,
            invalid_player_indices=snapshot_without_radii.invalid_player_indices,
            excluded_player_indices=snapshot_without_radii.excluded_player_indices,
            team_a_center=snapshot_without_radii.team_a_center,
            team_b_center=snapshot_without_radii.team_b_center,
            team_a_radius=22.0,
            team_b_radius=18.0,
        )

        canvas_without_radii = draw_team_cluster_debug_map(snapshot_without_radii)
        canvas_with_radii = draw_team_cluster_debug_map(snapshot_with_radii)

        self.assertEqual(canvas_with_radii.ndim, 3)
        self.assertGreater(canvas_with_radii.shape[0], 0)
        self.assertGreater(canvas_with_radii.shape[1], 0)
        self.assertTrue(np.any(canvas_with_radii != canvas_without_radii))
        self.assertGreater(
            int(np.count_nonzero(np.all(canvas_with_radii == PALETTE.accent_red, axis=2))),
            int(np.count_nonzero(np.all(canvas_without_radii == PALETTE.accent_red, axis=2))),
        )

    def test_role_icons_only_apply_to_attacker_and_defender(self) -> None:
        self.assertEqual(_role_icon_for_label(settings.ATTACKING_TEAM_LABEL), "attacker")
        self.assertEqual(_role_icon_for_label(settings.DEFENDING_TEAM_LABEL), "defender")
        self.assertIsNone(_role_icon_for_label(settings.REFEREE_LABEL))
        self.assertIsNone(_role_icon_for_label(settings.OTHER_LABEL))

    def test_team_clusters_frame_draws_legend_bbox_and_role_badge(self) -> None:
        image = np.zeros((200, 220, 3), dtype=np.uint8)
        player = _player(0, (40, 50, 110, 140))

        canvas = draw_projection_debug_frame(
            image,
            [player],
            labels=[settings.ATTACKING_TEAM_LABEL],
        )

        self.assertEqual(int(canvas[18:42, 18:190].sum()), 0)
        self.assertEqual(int(canvas[18:42, 42:120].sum()), 0)
        self.assertGreater(int(canvas[50, 40:111].sum()), 0)
        self.assertEqual(int(canvas[122:134, 74:90].sum()), 0)
        self.assertGreater(int(canvas[144:164, 92:112].sum()), 0)

    def test_draw_frame_hides_offside_line_behind_player_bbox(self) -> None:
        image = np.zeros((90, 120, 3), dtype=np.uint8)
        homography = np.eye(3, dtype=np.float32)
        player = _player_with_ankles(0, (37, 15, 43, 50), (38.0, 48.0), (42.0, 48.0))
        player.projected_keypoints = {"left_heel": np.array((10.0, 10.0), dtype=np.float32)}

        canvas = draw_frame(
            image,
            [player],
            homography,
            labels=[settings.DEFENDING_TEAM_LABEL],
            offside_decision=OffsideDecision(
                offside_x=40.0,
                last_defender_index=0,
                attackers={},
            ),
        )

        self.assertGreater(int(canvas[5, 40].sum()), 0)
        self.assertEqual(int(canvas[30, 40].sum()), 0)

    def test_draw_frame_offside_line_is_visible_on_adjacent_columns(self) -> None:
        image = np.zeros((90, 120, 3), dtype=np.uint8)
        homography = np.eye(3, dtype=np.float32)

        canvas = draw_frame(
            image,
            [],
            homography,
            labels=[],
            offside_decision=OffsideDecision(
                offside_x=40.0,
                last_defender_index=0,
                attackers={},
            ),
        )

        self.assertGreater(int(canvas[5, 39].sum()), 0)
        self.assertGreater(int(canvas[5, 40].sum()), 0)
        self.assertGreater(int(canvas[5, 41].sum()), 0)

    def test_homography_plane_hides_projected_lines_behind_player_bbox(self) -> None:
        image = np.zeros((90, 120, 3), dtype=np.uint8)
        homography = np.eye(3, dtype=np.float32)
        center_x = int(round(settings.field_center_x()))
        player = _player(0, (center_x - 3, 18, center_x + 3, 48))

        canvas = draw_homography_plane_debug(
            image,
            homography,
            players=[player],
        )

        self.assertGreater(int(canvas[8, center_x].sum()), 0)
        self.assertEqual(int(canvas[30, center_x].sum()), 0)

    def test_homography_plane_omits_green_clicks_and_red_crosses(self) -> None:
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        homography = np.eye(3, dtype=np.float32)
        pair = PitchPair(
            point_id=1,
            image_point=(30.0, 30.0),
            pitch_point=(30.0, 30.0),
        )

        canvas = draw_homography_plane_debug(
            image,
            homography,
            pitch_pairs=[pair],
        )

        pixel = tuple(int(value) for value in canvas[30, 30])
        self.assertLessEqual(max(pixel) - min(pixel), 3)

    def test_projected_point_run_discards_segments_that_never_cross_the_image(self) -> None:
        canvas = np.zeros((100, 100, 3), dtype=np.uint8)

        _draw_projected_point_run(
            canvas,
            [(-50, -10), (150, -20)],
            (0, 255, 255),
            2,
        )

        self.assertEqual(int(canvas.sum()), 0)

    def test_projected_points_are_not_continuous_across_projective_horizon(self) -> None:
        self.assertFalse(
            _projected_points_are_continuous(
                np.array((-332369.75, 37760.0), dtype=np.float64),
                -0.0015,
                np.array((178088.4, -20171.9), dtype=np.float64),
                0.0028,
                (720, 1280),
            )
        )

    def test_projected_points_remain_continuous_for_large_same_side_perspective_steps(self) -> None:
        self.assertTrue(
            _projected_points_are_continuous(
                np.array((-86114.2, 9812.5), dtype=np.float64),
                -0.0060,
                np.array((-332369.75, 37760.0), dtype=np.float64),
                -0.0015,
                (720, 1280),
            )
        )

    def test_projection_debug_pitch_renders_without_runtime_error(self) -> None:
        player = _player(0, (40, 50, 110, 140))
        canvas = draw_projection_debug_pitch([player], labels=[settings.ATTACKING_TEAM_LABEL])

        self.assertEqual(canvas.ndim, 3)
        self.assertGreater(canvas.shape[0], 0)
        self.assertGreater(canvas.shape[1], 0)

    def test_ground_ring_uses_ankle_midpoint_as_center_reference(self) -> None:
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        player = _player_with_ankles(0, (70, 60, 130, 150), (82.0, 140.0), (118.0, 140.0))

        ring = _player_ground_ring_on_frame(
            np.eye(3, dtype=np.float32),
            np.eye(3, dtype=np.float32),
            player,
            image,
        )

        assert ring is not None
        xs = ring[:, 0, 0]
        ys = ring[:, 0, 1]
        self.assertAlmostEqual(float(xs.mean()), 100.0, delta=1.5)
        self.assertAlmostEqual(float(ys.mean()), 140.0, delta=1.5)
        self.assertAlmostEqual(float(xs.max() - xs.min()), 60.0, delta=3.0)

    def test_frame_advanced_point_uses_team_color_even_for_key_defender(self) -> None:
        image = np.zeros((120, 120, 3), dtype=np.uint8)
        homography = np.eye(3, dtype=np.float32)
        player = _player_with_ankles(0, (37, 15, 43, 50), (38.0, 48.0), (42.0, 48.0))
        player.projected_keypoints = {"left_heel": np.array((40.0, 40.0), dtype=np.float32)}

        canvas = draw_frame(
            image,
            [player],
            homography,
            labels=[settings.DEFENDING_TEAM_LABEL],
            offside_decision=OffsideDecision(
                offside_x=70.0,
                last_defender_index=0,
                attackers={},
            ),
        )

        self.assertEqual(tuple(int(value) for value in canvas[40, 40]), COLOR_BLUE)
        self.assertEqual(tuple(int(value) for value in canvas[35, 40]), (255, 255, 255))

    def test_large_state_tag_variant_paints_more_pixels(self) -> None:
        standard = np.full((120, 160, 3), 255, dtype=np.uint8)
        large = np.full((120, 160, 3), 255, dtype=np.uint8)

        _draw_state_tag(standard, (40, 80), True, onside_color=(20, 150, 20))
        _draw_state_tag(large, (40, 80), True, onside_color=(20, 150, 20), emphasis="large")

        standard_nonwhite = int(np.count_nonzero(np.any(standard != 255, axis=2)))
        large_nonwhite = int(np.count_nonzero(np.any(large != 255, axis=2)))
        self.assertGreater(large_nonwhite, standard_nonwhite)

    def test_draw_birds_eye_emphasizes_offside_line_and_player_markers(self) -> None:
        defender = _player(0, (20, 30, 70, 160))
        defender.projected_keypoints = {"left_heel": np.array((22.0, 20.0), dtype=np.float32)}
        attacker = _player(1, (120, 35, 180, 170))
        attacker.projected_keypoints = {"left_heel": np.array((30.0, 20.0), dtype=np.float32)}

        canvas = draw_birds_eye(
            [defender, attacker],
            labels=[settings.DEFENDING_TEAM_LABEL, settings.ATTACKING_TEAM_LABEL],
            offside_decision=OffsideDecision(
                offside_x=40.0,
                last_defender_index=0,
                attackers={1: AttackerState(is_offside=True)},
            ),
        )

        line_col, _ = _pitch_to_canvas(
            np.array((40.0, 0.0), dtype=np.float32),
            10.0,
            40,
            canvas.shape[0],
        )
        self.assertGreater(int(canvas[55, line_col - 2].sum()), 0)
        self.assertGreater(int(canvas[55, line_col + 2].sum()), 0)

        attacker_col, attacker_row = _pitch_to_canvas(
            np.array((30.0, 20.0), dtype=np.float32),
            10.0,
            40,
            canvas.shape[0],
        )
        self.assertNotEqual(
            tuple(int(value) for value in canvas[attacker_row, attacker_col + 7]),
            (255, 255, 255),
        )


if __name__ == "__main__":
    unittest.main()
