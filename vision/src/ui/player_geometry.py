"""Shared player hit-testing helpers for Qt and OpenCV UIs."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..domain.models import PlayerProjection


def bbox_to_ints(bbox: np.ndarray | Sequence[float]) -> tuple[int, int, int, int]:
    """Round a player bounding box to integer pixel coordinates."""
    return (
        int(round(float(bbox[0]))),
        int(round(float(bbox[1]))),
        int(round(float(bbox[2]))),
        int(round(float(bbox[3]))),
    )


def find_player_at_point(
    players: Sequence[PlayerProjection],
    x_value: float,
    y_value: float,
) -> int | None:
    """Return the smallest player bbox containing the given point."""
    candidates: list[tuple[float, int]] = []
    for player in players:
        x0, y0, x1, y1 = bbox_to_ints(player.bbox)
        if x0 <= x_value <= x1 and y0 <= y_value <= y1:
            area = float(max(1, x1 - x0) * max(1, y1 - y0))
            candidates.append((area, player.index))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]
