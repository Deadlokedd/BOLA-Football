from __future__ import annotations

import time

import cv2
import numpy as np


def process_frame(
    frame: np.ndarray,
    frame_id: int | None = None,
    captured_at: float | None = None,
) -> np.ndarray:
    """Procesador de ejemplo.

    Sustituye esta función por vuestro pipeline real. El microservicio ya se
    encarga de no invocarla para cada frame: cuando termina, volverá a coger el
    frame más reciente disponible del stream original.
    """
    resized = cv2.resize(
        frame,
        (max(1, frame.shape[1] // 2), max(1, frame.shape[0] // 2)),
    )
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    overlay = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    cv2.putText(
        overlay,
        f"Frame {frame_id if frame_id is not None else '-'}",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        time.strftime("%H:%M:%S", time.localtime(captured_at or time.time())),
        (16, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return overlay
