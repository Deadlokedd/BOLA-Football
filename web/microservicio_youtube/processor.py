from __future__ import annotations

import cv2
import numpy as np


def process_frame(
    frame: np.ndarray,
    frame_id: int | None = None,
    captured_at: float | None = None,
) -> np.ndarray:
    """Procesado de ejemplo no bloqueante respecto al stream principal.

    Sustituye esta función por vuestro pipeline real. El microservicio solo
    invoca esta función cuando termina el procesado anterior, tomando siempre el
    frame mas reciente disponible del flujo original.
    """
    resized = cv2.resize(
        frame,
        (max(1, frame.shape[1] // 2), max(1, frame.shape[0] // 2)),
    )
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
