import cv2
import numpy as np
import json
from pathlib import Path

def calculate_h_matrix(src_pts=None, dst_pts=None):
    return cv2.findHomography(src_pts, dst_pts)[0]

def transform_point(H, pixel_uv):
    p = np.array([[pixel_uv]], dtype=np.float32)
    return cv2.perspectiveTransform(p, H)[0, 0]