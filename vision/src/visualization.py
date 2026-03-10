"""Phase 6: Visualization — annotated original image and bird's-eye pitch view."""

import cv2
import numpy as np

from . import config

# ---------------------------------------------------------------------------
# Player colour palette (BGR)
# ---------------------------------------------------------------------------
_PLAYER_COLORS = [
    (0,   0,   255),   # red
    (255,  0,   0),    # blue
    (0,   200,  0),    # green
    (0,   165, 255),   # orange
    (255,  0,  255),   # magenta
    (0,   255, 255),   # yellow
    (128,  0,  128),   # purple
    (0,   128, 255),   # dark orange
    (203, 192, 255),   # pink
    (0,   255, 128),   # spring green
]

def _pitch_to_px(pitch_xy, scale, margin, canvas_h):
    """Convert (X, Y) pitch metres to canvas pixel (col, row).

    Pitch convention: X along touchline (left→right), Y along goal line
    (bottom→top).  Canvas convention: (0,0) at top-left.
    """
    col = int(round(pitch_xy[0] * scale + margin))
    row = int(round(canvas_h - margin - pitch_xy[1] * scale))
    return col, row


def draw_keypoints_on_image(img, all_players_projected, H):
    """Draw projected pitch keypoints back onto the original image via H⁻¹.

    Args:
        img: Original BGR image.
        all_players_projected: List of dicts (one per player), mapping
            keypoint name → pitch coords in metres.
        H: 3×3 homography matrix.

    Returns:
        Annotated copy of the image.
    """
    H_inv = np.linalg.inv(H)
    canvas = img.copy()

    for player_idx, projected in enumerate(all_players_projected):
        color = _PLAYER_COLORS[player_idx % len(_PLAYER_COLORS)]

        pixels: dict[str, tuple[int, int]] = {}
        for name, pitch_xy in projected.items():
            p = np.array([pitch_xy[0], pitch_xy[1], 1.0], dtype=np.float64)
            px = H_inv @ p
            if abs(px[2]) < 1e-9:
                continue
            px /= px[2]
            u, v = int(round(px[0])), int(round(px[1]))
            pixels[name] = (u, v)

        # Draw circles
        for u, v in pixels.values():
            cv2.circle(canvas, (u, v), 5, color, -1)
            cv2.circle(canvas, (u, v), 5, (0, 0, 0), 1)

        # Draw label
        ankle_px = pixels.get("left_ankle")
        if ankle_px:
            label = f"P{player_idx}"
            cv2.putText(
                canvas, label,
                (ankle_px[0] + 6, ankle_px[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                color, 2, cv2.LINE_AA,
            )

    return canvas


def _draw_pitch_lines(canvas, scale, margin, canvas_h):
    """Draw regulation field markings."""
    L = config.FIELD_LENGTH
    W = config.FIELD_WIDTH
    PA_L = config.PENALTY_AREA_LENGTH
    PA_W = config.PENALTY_AREA_WIDTH
    GA_L = config.GOAL_AREA_LENGTH
    GA_W = config.GOAL_AREA_WIDTH
    CR = config.CENTER_CIRCLE_RADIUS
    PS = config.PENALTY_SPOT_DIST
    black = (0, 0, 0)
    lw = 2

    def m(x, y):
        return _pitch_to_px(np.array([x, y]), scale, margin, canvas_h)

    # Outer boundary
    cv2.rectangle(canvas, m(0, 0), m(L, W), black, lw)
    # Halfway line
    cv2.line(canvas, m(L / 2, 0), m(L / 2, W), black, lw)
    # Center circle
    cx, cy = m(L / 2, W / 2)
    cv2.circle(canvas, (cx, cy), int(round(CR * scale)), black, lw)
    cv2.circle(canvas, (cx, cy), 4, black, -1)

    # Penalty areas
    for x0, x1 in [(0, PA_L), (L - PA_L, L)]:
        pa_y0 = (W - PA_W) / 2
        cv2.rectangle(canvas, m(x0, pa_y0), m(x1, pa_y0 + PA_W), black, lw)
    for x0, x1 in [(0, GA_L), (L - GA_L, L)]:
        ga_y0 = (W - GA_W) / 2
        cv2.rectangle(canvas, m(x0, ga_y0), m(x1, ga_y0 + GA_W), black, lw)

    # Penalty spots + arcs
    left_spot = m(PS, W / 2)
    right_spot = m(L - PS, W / 2)
    r_px = int(round(CR * scale))
    cv2.circle(canvas, left_spot, 4, black, -1)
    cv2.circle(canvas, right_spot, 4, black, -1)
    cv2.ellipse(canvas, left_spot, (r_px, r_px), 0, -53, 53, black, lw)
    cv2.ellipse(canvas, right_spot, (r_px, r_px), 0, 127, 233, black, lw)


def draw_birds_eye_view(
    all_players_projected,
    pitch_length = config.FIELD_LENGTH,
    pitch_width = config.FIELD_WIDTH,
    px_per_metre = 10.0,
    margin = 40,
):
    """Render a top-down pitch diagram with all players' projected keypoints.

    Args:
        all_players_projected: List of dicts, mapping keypoint name → pitch coords in metres.
        pitch_length: Pitch length in metres (X axis).
        pitch_width: Pitch width in metres (Y axis).
        px_per_metre: Pixels per metre.
        margin: Padding in pixels around the pitch.

    Returns:
        BGR image of the bird's-eye view.
    """
    canvas_w = int(round(pitch_length * px_per_metre)) + 2 * margin
    canvas_h = int(round(pitch_width * px_per_metre)) + 2 * margin

    canvas = np.full((canvas_h, canvas_w, 3), (255, 255, 255), dtype=np.uint8)
    _draw_pitch_lines(canvas, px_per_metre, margin, canvas_h)

    for player_idx, projected in enumerate(all_players_projected):
        color = _PLAYER_COLORS[player_idx % len(_PLAYER_COLORS)]

        px_dict: dict[str, tuple[int, int]] = {}
        for name, pitch_xy in projected.items():
            col, row = _pitch_to_px(pitch_xy, px_per_metre, margin, canvas_h)
            px_dict[name] = (col, row)

        for col, row in px_dict.values():
            cv2.circle(canvas, (col, row), 4, color, -1)
            cv2.circle(canvas, (col, row), 4, (0, 0, 0), 1)

        # Player label
        ankle = px_dict.get("left_ankle")
        if ankle:
            cv2.putText(
                canvas, f"P{player_idx}",
                (ankle[0] + 5, ankle[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                color, 1, cv2.LINE_AA,
            )

    return canvas
