import cv2
import numpy as np
from ..config import HOMOGRAPHY_PITCH_POINTS


# Extra canvas padding so labels at the pitch border are never clipped
_PITCH_PAD = 30


def draw_reference_pitch(selections=None, current_click_id=None):
    """
    Draw the reference pitch diagram.

    Point colours mirror the left-panel state:
      Grey  → unselected
      Blue  → pending (ID being typed)
      Green → confirmed
    """
    scale = 8
    cw = int(105 * scale) + 2 * _PITCH_PAD
    ch = int(68  * scale) + 2 * _PITCH_PAD
    img = np.ones((ch, cw, 3), dtype=np.uint8) * 255
    line_color = (0, 0, 0)

    def to_cv(x, y):
        return (int(x * scale) + _PITCH_PAD,
                ch - _PITCH_PAD - int(y * scale))

    # Pitch lines
    cv2.rectangle(img, to_cv(0, 68), to_cv(105, 0), line_color, 2)
    cv2.line(img, to_cv(52.5, 68), to_cv(52.5, 0), line_color, 2)
    cv2.circle(img, to_cv(52.5, 34), int(9.15 * scale), line_color, 2)
    cv2.rectangle(img, to_cv(0, 54.16), to_cv(16.5, 13.84), line_color, 2)
    cv2.rectangle(img, to_cv(0, 43.16), to_cv(5.5, 24.84), line_color, 2)
    cv2.ellipse(img, to_cv(11, 34), (int(9.15*scale), int(9.15*scale)), 0, -53, 53, line_color, 2)
    cv2.rectangle(img, to_cv(105, 54.16), to_cv(88.5, 13.84), line_color, 2)
    cv2.rectangle(img, to_cv(105, 43.16), to_cv(99.5, 24.84), line_color, 2)
    cv2.ellipse(img, to_cv(94, 34), (int(9.15*scale), int(9.15*scale)), 0, 127, 233, line_color, 2)

    confirmed_ids = {s['id'] for s in selections} if selections else set()
    font   = cv2.FONT_HERSHEY_SIMPLEX
    fscale = 0.52
    fthick = 2

    for pid, (x, y) in HOMOGRAPHY_PITCH_POINTS.items():
        pt = to_cv(x, y)

        if pid in confirmed_ids:
            dot_color = (0, 180, 0)      # green
        elif pid == current_click_id:
            dot_color = (0, 0, 210)      # blue/red
        else:
            dot_color = (160, 160, 160)  # grey

        # Dot with white halo
        cv2.circle(img, pt, 8, (255, 255, 255), -1)
        cv2.circle(img, pt, 8, dot_color, 2)
        cv2.circle(img, pt, 4, dot_color, -1)

        # Label direction: push away from the pitch centre
        # so labels on close-together corner points never overlap.
        label = str(pid)
        (tw, th), bl = cv2.getTextSize(label, font, fscale, fthick)

        pitch_cx = cw / 2   # canvas centre x
        pitch_cy = ch / 2   # canvas centre y

        gap = 10  # pixels between dot edge and label

        # Horizontal side: left of centre → label goes left, else right
        if pt[0] < pitch_cx:
            tx = pt[0] - gap - tw
        else:
            tx = pt[0] + gap

        # Vertical side: above centre → label goes up, else down
        if pt[1] < pitch_cy:
            ty = pt[1] - gap
        else:
            ty = pt[1] + th + gap

        # Final clamp so label never exits the canvas
        tx = max(_PITCH_PAD // 2, min(tx, cw - tw - _PITCH_PAD // 2))
        ty = max(th + _PITCH_PAD // 2, min(ty, ch - bl - _PITCH_PAD // 2))

        pad = 3
        cv2.rectangle(img,
                      (tx - pad, ty - th - pad),
                      (tx + tw + pad, ty + bl + pad),
                      (255, 255, 255), -1)
        cv2.putText(img, label, (tx, ty), font, fscale,
                    dot_color, fthick, cv2.LINE_AA)

    return img


def pitch_calibration(img):
    window_name = "Calibration: Target (Left) | Reference Pitch (Right)"

    h_img, w_img = img.shape[:2]

    ref_img = draw_reference_pitch()
    h_ref, w_ref = ref_img.shape[:2]
    new_w_ref = int((h_img / h_ref) * w_ref)
    ref_img_resized = cv2.resize(ref_img, (new_w_ref, h_img))

    selections    = []
    current_click = None
    typed_id      = ""

    def _rebuild_ref():
        nonlocal ref_img_resized
        pending = int(typed_id) if typed_id.isdigit() and typed_id else None
        new_ref = draw_reference_pitch(selections=selections,
                                       current_click_id=pending)
        ref_img_resized = cv2.resize(new_ref, (new_w_ref, h_img))

    def _mouse_callback(event, x, y, flags, param):
        nonlocal current_click, typed_id
        if event == cv2.EVENT_LBUTTONDOWN and current_click is None:
            if x < w_img:
                current_click = (x, y)
                typed_id = ""
                _rebuild_ref()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, _mouse_callback)

    font = cv2.FONT_HERSHEY_SIMPLEX

    while True:
        display = img.copy()

        cv2.putText(display, "Click to select. 'u': undo. 'c': confirm and exit.",
                    (10, 30), font, 0.7, (0, 255, 255), 2)

        # Confirmed points
        for sel in selections:
            pt = sel['img_pt']
            cv2.circle(display, pt, 6, (0, 255, 0), -1)
            cv2.putText(display, f"ID:{sel['id']}", (pt[0]+10, pt[1]-10),
                        font, 0.6, (0, 255, 0), 2)

        # Pending point
        if current_click is not None:
            cv2.circle(display, current_click, 6, (0, 0, 255), -1)
            cv2.putText(display, f"Type ID + Enter: {typed_id}",
                        (current_click[0]+10, current_click[1]-10),
                        font, 0.7, (0, 0, 255), 2)

        combined_display = np.hstack((display, ref_img_resized))
        cv2.imshow(window_name, combined_display)
        key = cv2.waitKey(33) & 0xFF

        if key == 27:  # ESC
            print("Calibration aborted.")
            cv2.destroyAllWindows()
            return None, None, None

        elif key == ord('u'):
            if current_click is not None:
                current_click = None
                typed_id = ""
            elif selections:
                selections.pop()
            _rebuild_ref()

        elif key == ord('c'):
            if len(selections) >= 4:
                break
            else:
                print(f"Missing points. Selected: {len(selections)}. Minimum required: 4.")

        elif current_click is not None:
            if key < 128 and chr(key).isdigit():
                typed_id += chr(key)
            elif key in (8, 127):  # Backspace
                typed_id = typed_id[:-1]
            elif key in (13, 10):  # Enter
                if typed_id.isdigit():
                    pid = int(typed_id)
                    if pid not in HOMOGRAPHY_PITCH_POINTS:
                        print(f"ID {pid} does not exist in the map.")
                        typed_id = ""
                    elif any(s['id'] == pid for s in selections):
                        print(f"ID {pid} was already selected.")
                        typed_id = ""
                    else:
                        selections.append({
                            'id':       pid,
                            'img_pt':   current_click,
                            'pitch_pt': HOMOGRAPHY_PITCH_POINTS[pid],
                        })
                        current_click = None
                        typed_id = ""
                    _rebuild_ref()

    cv2.destroyAllWindows()

    src_pts = np.array([s['img_pt']   for s in selections], dtype=np.float32)
    dst_pts = np.array([s['pitch_pt'] for s in selections], dtype=np.float32)
    return src_pts, dst_pts, selections