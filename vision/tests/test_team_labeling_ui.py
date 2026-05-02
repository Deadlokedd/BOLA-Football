"""Tests for team labelling UI color mapping."""

from __future__ import annotations

import unittest

from vision.src.ui.team_labeling import _cluster_color


class TeamLabelingUiTest(unittest.TestCase):
    def test_cluster_colors_match_final_team_debug_colors(self) -> None:
        self.assertEqual(_cluster_color(1, attacking_cluster_id=1), (0, 0, 255))
        self.assertEqual(_cluster_color(0, attacking_cluster_id=1), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
