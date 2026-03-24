"""Configuration constants for the offside detection domain."""

from __future__ import annotations

POSE2D_MODEL = "wholebody"
POSE3D_MODEL = "human3d"
KEYPOINT_SCORE_THRESHOLD = 0.3

# The default `human3d` alias in the installed MMPose package maps to a
# MotionBERT pose lifter trained on Human3.6M. In the official preprocessing
# pipeline, Human3.6M 3D coordinates are converted from millimetres to metres;
# the MotionBERT decoder returns root-relative coordinates in metres.
POSE3D_COORDINATE_UNIT = "root_relative_metres"

VIDEO_FILE = "match3.mp4"
TARGET_SEC = 77.0
VIDEO_FPS = 30.0
WINDOW_SIZE = 9

# COCO body17 indices inside the first 17 keypoints of wholebody-133.
EAR_LEFT_INDEX = 3
EAR_RIGHT_INDEX = 4
ANKLE_LEFT_INDEX = 15
ANKLE_RIGHT_INDEX = 16
BIG_TOE_LEFT_INDEX_WB = 17
SMALL_TOE_LEFT_INDEX_WB = 18
HEEL_LEFT_INDEX_WB = 19
BIG_TOE_RIGHT_INDEX_WB = 20
SMALL_TOE_RIGHT_INDEX_WB = 21
HEEL_RIGHT_INDEX_WB = 22

# H36M indices produced by the pose lifter after keypoint conversion.
H36M_ROOT_INDEX = 0
H36M_RIGHT_HIP_INDEX = 1
H36M_RIGHT_KNEE_INDEX = 2
H36M_RIGHT_FOOT_INDEX = 3
H36M_LEFT_HIP_INDEX = 4
H36M_LEFT_KNEE_INDEX = 5
H36M_LEFT_FOOT_INDEX = 6
H36M_SPINE_INDEX = 7
H36M_THORAX_INDEX = 8
H36M_NECK_BASE_INDEX = 9
H36M_HEAD_INDEX = 10
H36M_LEFT_SHOULDER_INDEX = 11
H36M_LEFT_ELBOW_INDEX = 12
H36M_LEFT_WRIST_INDEX = 13
H36M_RIGHT_SHOULDER_INDEX = 14
H36M_RIGHT_ELBOW_INDEX = 15
H36M_RIGHT_WRIST_INDEX = 16

# Each tuple stores:
# (name, source_2d, keypoint_index_2d, keypoint_index_3d)
# Foot-specific points come from wholebody-133 in 2D, while their 3D planar
# distance is approximated with the closest H36M foot joint because the pose
# lifter does not expose toe- or heel-specific 3D joints.
OFFSIDE_RELEVANT_KEYPOINTS = (
    ("left_heel", "wholebody", HEEL_LEFT_INDEX_WB, H36M_LEFT_FOOT_INDEX),
    ("left_big_toe", "wholebody", BIG_TOE_LEFT_INDEX_WB, H36M_LEFT_FOOT_INDEX),
    ("left_small_toe", "wholebody", SMALL_TOE_LEFT_INDEX_WB, H36M_LEFT_FOOT_INDEX),
    ("left_ankle", "wholebody", ANKLE_LEFT_INDEX, H36M_LEFT_FOOT_INDEX),
    ("right_heel", "wholebody", HEEL_RIGHT_INDEX_WB, H36M_RIGHT_FOOT_INDEX),
    ("right_big_toe", "wholebody", BIG_TOE_RIGHT_INDEX_WB, H36M_RIGHT_FOOT_INDEX),
    ("right_small_toe", "wholebody", SMALL_TOE_RIGHT_INDEX_WB, H36M_RIGHT_FOOT_INDEX),
    ("right_ankle", "wholebody", ANKLE_RIGHT_INDEX, H36M_RIGHT_FOOT_INDEX),
    ("left_knee", "h36m", H36M_LEFT_KNEE_INDEX, H36M_LEFT_KNEE_INDEX),
    ("right_knee", "h36m", H36M_RIGHT_KNEE_INDEX, H36M_RIGHT_KNEE_INDEX),
    ("left_hip", "h36m", H36M_LEFT_HIP_INDEX, H36M_LEFT_HIP_INDEX),
    ("right_hip", "h36m", H36M_RIGHT_HIP_INDEX, H36M_RIGHT_HIP_INDEX),
    ("left_shoulder", "h36m", H36M_LEFT_SHOULDER_INDEX, H36M_LEFT_SHOULDER_INDEX),
    ("right_shoulder", "h36m", H36M_RIGHT_SHOULDER_INDEX, H36M_RIGHT_SHOULDER_INDEX),
    ("left_ear", "wholebody", EAR_LEFT_INDEX, H36M_HEAD_INDEX),
    ("right_ear", "wholebody", EAR_RIGHT_INDEX, H36M_HEAD_INDEX),
    ("head", "h36m", H36M_HEAD_INDEX, H36M_HEAD_INDEX),
)

ATTACKING_TEAM_LABEL = "team_a"
DEFENDING_TEAM_LABEL = "team_b"
REFEREE_LABEL = "referee"
OTHER_LABEL = "other"
TEAM_LABELS = (
    ATTACKING_TEAM_LABEL,
    DEFENDING_TEAM_LABEL,
    REFEREE_LABEL,
    OTHER_LABEL,
)

FIELD_LENGTH = 105.0
FIELD_WIDTH = 68.0
PENALTY_AREA_LENGTH = 16.5
PENALTY_AREA_WIDTH = 40.3
GOAL_AREA_LENGTH = 5.5
GOAL_AREA_WIDTH = 18.32
CENTER_CIRCLE_RADIUS = 9.15
PENALTY_SPOT_DISTANCE = 11.0

PITCH_REFERENCE_POINTS = {
    1: (0.0, 0.0),
    2: (0.0, 13.84),
    3: (0.0, 24.84),
    4: (0.0, 43.16),
    5: (0.0, 54.16),
    6: (0.0, 68.0),
    7: (5.5, 24.84),
    8: (5.5, 43.16),
    9: (11.0, 34.0),
    10: (16.5, 13.84),
    11: (16.5, 26.69),
    12: (16.5, 41.31),
    13: (16.5, 54.16),
    14: (52.5, 0.0),
    15: (52.5, 24.85),
    16: (52.5, 34.0),
    17: (52.5, 43.15),
    18: (52.5, 68.0),
    19: (88.5, 13.84),
    20: (88.5, 26.69),
    21: (88.5, 41.31),
    22: (88.5, 54.16),
    23: (94.0, 34.0),
    24: (99.5, 24.84),
    25: (99.5, 43.16),
    26: (105.0, 0.0),
    27: (105.0, 13.84),
    28: (105.0, 24.84),
    29: (105.0, 43.16),
    30: (105.0, 54.16),
    31: (105.0, 68.0),
}
