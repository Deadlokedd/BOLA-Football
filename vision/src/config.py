"""Model and visualization parameters for the vision module."""

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
MMPOSE_POSE2D_MODEL = "wholebody"       # COCO-WholeBody, 133 keypoints
MMPOSE_POSE3D_MODEL = "human3d"         # 2D-to-3D lifting, 17 keypoints
MMPOSE_CONF = 0.10

# ---------------------------------------------------------------------------
# Video clip parameters
# ---------------------------------------------------------------------------
VIDEO_FILE = "match3.mp4"
CLIP_START_SEC = 76.0   
CLIP_END_SEC   = 79.0    
TARGET_SEC     = 77.0    # 00:01:17
VIDEO_FPS      = 30.0

# ---------------------------------------------------------------------------
# Keypoint layout — COCO-WholeBody (133 keypoints)
# ---------------------------------------------------------------------------
BODY_KP_COUNT = 17  # Indices 0-16 correspond to the standard COCO-17 body keypoints

# Foot keypoint indices within the 133-keypoint layout
FOOT_KP_INDICES = {
    "left_big_toe":   17,
    "left_small_toe": 18,
    "left_heel":      19,
    "right_big_toe":  20,
    "right_small_toe": 21,
    "right_heel":     22,
}

# ---------------------------------------------------------------------------
# Keypoint layout — COCO-17 (used by the 3D model)
# ---------------------------------------------------------------------------
COCO17_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

ANKLE_LEFT_IDX = 15
ANKLE_RIGHT_IDX = 16

# Indices of keypoints relevant for offside analysis (within COCO-17)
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

HOMOGRAPHY_PITCH_POINTS = [
    (88.5, 54.16),  # Top left corner of the large area
    (88.5, 41.31),  # Top intersection of the arc with the large area
    (88.5, 26.69),  # Bottom intersection of the arc with the large area
    (94.0, 34.00),  # Penalty spot
    (99.5, 43.16),  # Top left corner of the small area
    (105, 68),      # Top right corner of the field
    (105, 54.16),   # Top right corner of the large area
    (105, 43.16)    # Top right corner of the small area
]

# ---------------------------------------------------------------------------
# 3D model scale factor  (model units → metres)
# 'human3d' already outputs in metres.
# ---------------------------------------------------------------------------
SCALE_3D_TO_METRES = 1.0
