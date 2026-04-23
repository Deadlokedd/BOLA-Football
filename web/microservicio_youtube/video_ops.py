from __future__ import annotations

import cv2
import numpy as np


def build_preview_placeholder() -> np.ndarray:
    canvas = np.full((720, 1280, 3), (8, 16, 12), dtype=np.uint8)
    cv2.putText(
        canvas,
        "Sin senal en vivo",
        (90, 320),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (240, 240, 240),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Esperando frames de la fuente de video",
        (90, 378),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.88,
        (205, 220, 205),
        2,
        cv2.LINE_AA,
    )
    return canvas


def encode_preview_frame(
    frame: np.ndarray,
    *,
    max_width: int,
    jpeg_quality: int,
) -> bytes | None:
    image = frame
    height, width = image.shape[:2]
    if width > max_width:
        target_height = max(1, int((max_width / width) * height))
        image = cv2.resize(
            image,
            (max_width, target_height),
            interpolation=cv2.INTER_AREA,
        )
    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
    )
    if not success:
        return None
    return encoded.tobytes()


def normalize_frame(frame: np.ndarray | None) -> np.ndarray | None:
    if frame is None or not isinstance(frame, np.ndarray):
        return None
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3:
        return None
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if frame.shape[2] == 3:
        return frame
    return None


def compose_with_overlay(
    base_frame: np.ndarray,
    overlay_frame: np.ndarray,
    *,
    overlay_scale: float,
    overlay_margin_px: int,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    output = base_frame.copy()
    overlay = normalize_frame(overlay_frame)
    if overlay is None:
        return output, None

    base_h, base_w = output.shape[:2]
    margin = max(overlay_margin_px, 0)
    max_w = max(1, base_w - margin * 2)
    max_h = max(1, int(base_h * 0.30))
    desired_w = max(1, int(base_w * overlay_scale))

    scale = min(
        desired_w / max(overlay.shape[1], 1),
        max_w / max(overlay.shape[1], 1),
        max_h / max(overlay.shape[0], 1),
    )
    scale = max(scale, 0.01)

    target_w = max(1, int(overlay.shape[1] * scale))
    target_h = max(1, int(overlay.shape[0] * scale))
    overlay_resized = cv2.resize(overlay, (target_w, target_h))

    x0 = max(base_w - target_w - margin, 0)
    y0 = max(min(margin, base_h - target_h), 0)
    x1 = min(x0 + target_w, base_w)
    y1 = min(y0 + target_h, base_h)
    overlay_crop = overlay_resized[: y1 - y0, : x1 - x0]
    output[y0:y1, x0:x1] = overlay_crop
    return output, (x0, y0, x1, y1)


def draw_debug_labels(
    frame: np.ndarray,
    *,
    source_seq: int | None,
    processed_seq: int | None,
    overlay_rect: tuple[int, int, int, int] | None,
) -> np.ndarray:
    output = frame.copy()
    draw_debug_badge(
        output,
        text=f"Frame: {source_seq if source_seq is not None else '--'}",
        origin=(20, 20),
    )
    if overlay_rect is not None:
        x0, y0, _, _ = overlay_rect
        badge_x = max(x0 - 220, 20)
        draw_debug_badge(
            output,
            text=f"Mapa: {processed_seq if processed_seq is not None else '--'}",
            origin=(badge_x, max(y0 + 8, 20)),
        )
    return output


def draw_debug_badge(
    frame: np.ndarray,
    *,
    text: str,
    origin: tuple[int, int],
) -> None:
    x0, y0 = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.82
    thickness = 2
    padding_x = 14
    padding_y = 10
    (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)
    box_w = text_w + padding_x * 2
    box_h = text_h + padding_y * 2
    x1 = min(x0 + box_w, frame.shape[1])
    y1 = min(y0 + box_h, frame.shape[0])
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (18, 24, 18), -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0.0, dst=frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (230, 238, 230), 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        text,
        (x0 + padding_x, y0 + padding_y + text_h),
        font,
        scale,
        (245, 245, 245),
        thickness,
        cv2.LINE_AA,
    )
