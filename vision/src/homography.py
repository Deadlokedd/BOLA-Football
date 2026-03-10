"""Phase 2: Manual homography calibration via user-selected points."""

import cv2
import numpy as np

from . import config

def calibrate_from_clicks(img, pitch_points=None):
    """Open an interactive OpenCV window for the user to click 4 reference points.

    Args:
    img: BGR image of the pitch.
    pitch_points: Known real-world (X, Y) coordinates in metres for each
    of the 4 clicked points.

    Returns:
    (H matrix, src points, dst points).

    """ 
    if pitch_points is None:
        pitch_points = config.HOMOGRAPHY_PITCH_POINTS

    num_points = len(pitch_points)
    clicked_points = []
    display = img.copy()
    window_name = f"Click {num_points} pitch reference points"

    def _mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < num_points:
            clicked_points.append((x, y))
            idx = len(clicked_points)
            print(f"  Point {idx}/{num_points} selected: ({x}, {y})")
            
            cv2.circle(display, (x, y), 3, (0, 255, 0), -1)
            cv2.putText(
                display, str(idx), (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            cv2.imshow(window_name, display)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, _mouse_callback)

    print(
        f"\n[Homography] Click {num_points} points on the image that correspond to:\n" +
        "\n".join(f"  {i + 1}. Pitch coord {p}" for i, p in enumerate(pitch_points))
    )

    cv2.imshow(window_name, display)

    while len(clicked_points) < num_points:
        cv2.waitKey(30)

    cv2.destroyWindow(window_name)

    src = np.array(clicked_points, dtype=np.float32)
    dst = np.array(pitch_points, dtype=np.float32)
    H, _ = cv2.findHomography(src, dst)
    
    print("[Homography] Matrix computed successfully.")
    return H, src, dst


def transform_point(H, pixel_uv):
    """Transform a single pixel coordinate to pitch coordinates using *H*.

    Args:
        H: 3×3 homography matrix.
        pixel_uv: (u, v) in pixels.
    
    Returns:
        np.ndarray: (X, Y) on the pitch in metres.
    """
    p = np.array([[pixel_uv]], dtype=np.float32)
    return cv2.perspectiveTransform(p, H)[0, 0]
