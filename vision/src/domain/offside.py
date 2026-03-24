"""Offside decision logic based on projected player positions."""

from __future__ import annotations

import logging
from statistics import mean
from typing import Sequence

from . import settings
from .models import AttackerState, OffsideDecision, PitchPair, PlayerProjection

log = logging.getLogger(__name__)


def compute_offside_decision(
    players: Sequence[PlayerProjection],
    labels: Sequence[str | None],
    attacking_team: str = settings.ATTACKING_TEAM_LABEL,
    defending_team: str = settings.DEFENDING_TEAM_LABEL,
    attack_direction: int = 1,
) -> OffsideDecision | None:
    """Compute the offside line for the current frame."""
    if len(labels) != len(players):
        log.warning(
            "Label count (%d) does not match player count (%d). Missing labels will be ignored.",
            len(labels),
            len(players),
        )

    defenders = [
        (player.index, player.leading_projected_x(attack_direction))
        for player in players
        if _label_at(labels, player.index) == defending_team
    ]
    defenders.sort(
        key=lambda item: _signed_progress(item[1], attack_direction),
        reverse=True,
    )

    if len(defenders) < 2:
        return None

    last_defender_index, offside_x = defenders[1]

    attackers: dict[int, AttackerState] = {}
    for player in players:
        if _label_at(labels, player.index) != attacking_team:
            continue
        leading_x = player.leading_projected_x(attack_direction)
        attackers[player.index] = AttackerState(
            is_offside=(
                _signed_progress(leading_x, attack_direction)
                > _signed_progress(offside_x, attack_direction)
            ),
            leading_x=leading_x,
            keypoint_name=player.leading_projected_keypoint_name(attack_direction),
        )

    return OffsideDecision(
        offside_x=offside_x,
        last_defender_index=last_defender_index,
        attackers=attackers,
        attack_direction=attack_direction,
    )


def infer_attack_direction_from_pitch_pairs(
    pitch_pairs: Sequence[PitchPair],
) -> int:
    """Infer whether play advances towards the left or the right goal.

    Midfield points are treated as neutral because they do not tell us which
    half contains the action. We first compare how many informative points fall
    on each side, and only break ties with their average X coordinate.
    """
    if not pitch_pairs:
        return 1

    half_x = settings.FIELD_LENGTH / 2.0
    tolerance = 1e-6
    informative_xs = [
        float(pair.pitch_point[0])
        for pair in pitch_pairs
        if abs(float(pair.pitch_point[0]) - half_x) > tolerance
    ]
    if not informative_xs:
        return 1

    left_count = sum(x_value < half_x for x_value in informative_xs)
    right_count = sum(x_value > half_x for x_value in informative_xs)
    if left_count != right_count:
        return -1 if left_count > right_count else 1

    mean_x = float(mean(informative_xs))
    return -1 if mean_x < half_x else 1


def _signed_progress(x_value: float, attack_direction: int) -> float:
    return float(attack_direction) * float(x_value)


def _label_at(labels: Sequence[str | None], index: int) -> str | None:
    """Return a label safely even when cached labels are stale."""
    if index < 0 or index >= len(labels):
        return None
    return labels[index]
