"""Model and visualization parameters for the vision module."""

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
MMPOSE_POSE2D_MODEL = "wholebody"       # COCO-WholeBody, 133 keypoints
MMPOSE_POSE3D_MODEL = "human3d"         # 2D-to-3D lifting, 17 keypoints
KPT_SCORE_THR = 0.3

# ---------------------------------------------------------------------------
# Video clip parameters
# ---------------------------------------------------------------------------
VIDEO_FILE = "match3.mp4"
TARGET_SEC     = 77.0   
VIDEO_FPS      = 30.0
TEMPORAL_WINDOW = 9     # Frames needed by MotionBERT/human3d


# ---------------------------------------------------------------------------
# Keypoint layout
# ---------------------------------------------------------------------------

ANKLE_LEFT_IDX = 15
ANKLE_RIGHT_IDX = 16

OFFSIDE_KP_INDICES = {
    "nose":            0,
    "left_shoulder":   5,
    "right_shoulder":  6,
    "left_hip":        11,
    "right_hip":       12,
    "left_knee":       13,
    "right_knee":      14,
    "left_ankle":      15,
    "right_ankle":     16,
}

# ---------------------------------------------------------------------------
# Football field and lines dimensions (metres) and homography points 
# ---------------------------------------------------------------------------
FIELD_LENGTH = 105.0   # touchline
FIELD_WIDTH = 68.0     # goal line

PENALTY_AREA_LENGTH = 16.5
PENALTY_AREA_WIDTH = 40.3
GOAL_AREA_LENGTH = 5.5
GOAL_AREA_WIDTH = 18.32
CENTER_CIRCLE_RADIUS = 9.15
PENALTY_SPOT_DIST = 11.0

# Enumeration based on extras/field.html
HOMOGRAPHY_PITCH_POINTS = {
    1: (0, 0),
    2: (0, 13.84),
    3: (0, 24.84),
    4: (0, 43.16),
    5: (0, 54.16),
    6: (0, 68),
    7: (5.5, 24.84),
    8: (5.5, 43.16),
    9: (11, 34),
    10: (16.5, 13.84),
    11: (16.5, 26.69),
    12: (16.5, 41.31),
    13: (16.5, 54.16),
    14: (52.5, 0),
    15: (52.5, 24.85),
    16: (52.5, 34),
    17: (52.5, 43.15),
    18: (52.5, 68),
    19: (88.5, 13.84),
    20: (88.5, 26.69),
    21: (88.5, 41.31),
    22: (88.5, 54.16),
    23: (94, 34),
    24: (99.5, 24.84),
    25: (99.5, 43.16),
    26: (105, 0),
    27: (105, 13.84),
    28: (105, 24.84),
    29: (105, 43.16),
    30: (105, 54.16),
    31: (105, 68)
}
