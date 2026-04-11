"""Tests for team labelling UI color mapping."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ui.team_labeling import _cluster_color


class TeamLabelingUiTest(unittest.TestCase):
    def test_cluster_colors_match_final_team_debug_colors(self) -> None:
        self.assertEqual(_cluster_color(1, attacking_cluster_id=1), (0, 0, 255))
        self.assertEqual(_cluster_color(0, attacking_cluster_id=1), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
