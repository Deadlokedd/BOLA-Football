# src/offside.py
"""Lógica de detección de fuera de juego."""

import numpy as np


def compute_offside_line(results: list[dict], labels: list[str]) -> dict | None:
    """Calcula la línea de fuera de juego basada en el penúltimo defensor.

    El equipo defensor (team_b) ataca hacia X=0, por lo que defiende
    hacia X=105. La línea de offside es el X mínimo entre los dos
    defensores más adelantados (mayor X).

    Args:
        results: Lista de dicts con 'projected_kpts' y 'heel_pitch_xy'.
        labels:  Lista de etiquetas por jugador ('team_a','team_b',...).

    Returns:
        Dict con:
            offside_x:       coordenada X de la línea en metros
            last_defender:   índice del jugador que marca la línea
            attackers_state: dict {idx: {'in_offside': bool, 'max_x': float}}
        O None si no hay suficientes defensores.
    """
    # --- Defensores: equipo B, ordenados por X descendente (más adelantados primero) ---
    defenders = [
        (i, _max_x(results[i]))
        for i, l in enumerate(labels)
        if l == 'team_b'
    ]
    defenders.sort(key=lambda t: t[1], reverse=True)

    if len(defenders) < 2:
        return None

    # Penúltimo defensor (segundo más adelantado)
    last_defender_idx, offside_x = defenders[1]

    # El portero (más adelantado, defenders[0]) no cuenta para la línea
    # pero sí si está más atrás que el penúltimo — clamp al portero si aplica
    goalkeeper_x = defenders[0][1]
    offside_x = min(offside_x, goalkeeper_x)

    # --- Atacantes: equipo A ---
    attackers_state = {}
    for i, l in enumerate(labels):
        if l != 'team_a':
            continue
        max_x = _max_x(results[i])
        attackers_state[i] = {
            'in_offside': max_x > offside_x,
            'max_x':      max_x,
            'kpt_name':   _max_x_kpt_name(results[i]),
        }

    return {
        'offside_x':       offside_x,
        'last_defender':   last_defender_idx,
        'attackers_state': attackers_state,
    }


def _max_x(result: dict) -> float:
    """X máximo entre todos los keypoints proyectados de un jugador."""
    xs = [xy[0] for xy in result['projected_kpts'].values()]
    return max(xs) if xs else 0.0


def _max_x_kpt_name(result: dict) -> str:
    """Nombre del keypoint con X máximo."""
    return max(result['projected_kpts'], key=lambda k: result['projected_kpts'][k][0])