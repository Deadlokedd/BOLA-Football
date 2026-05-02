"""Configuration constants for the offside detection domain."""

from __future__ import annotations

from math import acos, degrees, sqrt

POSE2D_MODEL = "wholebody"      # RTMPose-M WholeBody
POSE3D_MODEL = "human3d"        # MotionBERT
KEYPOINT_SCORE_THRESHOLD = 0.2

# Detector controls
DETECTOR_PRESET = "rtmdet_m"    # RTMDet-M
DETECTOR_MODEL = None
DETECTOR_WEIGHTS = None
DETECTOR_CATEGORY_IDS = (0,)
DETECTOR_SCORE_THRESHOLD = 0.15
DETECTOR_NMS_IOU_THRESHOLD = 0.3

VIDEO_FPS = 30.0

POSE_LIFT_WINDOW_SIZE = 9

PROJECTION_ZERO_DISTANCE_EPS_M = 0.05
PROJECTION_MAX_RADIAL_ERROR_M = 0.15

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

H36M_RIGHT_HIP_INDEX = 1
H36M_RIGHT_KNEE_INDEX = 2
H36M_RIGHT_FOOT_INDEX = 3
H36M_LEFT_HIP_INDEX = 4
H36M_LEFT_KNEE_INDEX = 5
H36M_LEFT_FOOT_INDEX = 6
H36M_HEAD_INDEX = 10
H36M_LEFT_SHOULDER_INDEX = 11
H36M_RIGHT_SHOULDER_INDEX = 14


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
TEAM_LABELING_MODE = "auto_color_uniform_v1"

# Uniform color classification controls
UNIFORM_BBOX_MARGIN = 0.18
UNIFORM_BBOX_MIN_SIDE = 44
UNIFORM_SR_MODE = "auto"  # auto | lanczos | dnn
UNIFORM_SR_SCALE = 2
UNIFORM_SR_MODEL_PATH = "FSRCNN_x2.pb"
UNIFORM_SR_MODEL_NAME = "fsrcnn"
UNIFORM_SR_TRIGGER_HEIGHT = 90
UNIFORM_GRABCUT_MARGIN_X_FRAC = 0.06
UNIFORM_GRABCUT_MARGIN_Y_FRAC = 0.04
UNIFORM_GRABCUT_ITERATIONS = 2
UNIFORM_BODY_X_FRAC = (0.20, 0.80)
UNIFORM_BODY_Y_FRAC = (0.08, 0.64)
UNIFORM_BODY_MIN_PIXELS = 140
UNIFORM_COLOR_MIN_PIXELS = 20
UNIFORM_CHROMA_MIN_SATURATION = 40.0
UNIFORM_CHROMA_MIN_VALUE = 35.0
UNIFORM_CHROMA_PERCENTILE = 55
UNIFORM_KMEANS_SEED = 42
UNIFORM_KMEANS_ATTEMPTS = 30
UNIFORM_KMEANS_MAX_ITER = 80
UNIFORM_KMEANS_EPS = 0.01
UNIFORM_TEAM_RADIUS_PERCENTILE = 95.0
UNIFORM_TEAM_RADIUS_MARGIN = 2.5
UNIFORM_TEAM_RADIUS_MIN = 6.0
UNIFORM_ROLE_RADIUS_FRACTION = 0.35
UNIFORM_ROLE_RADIUS_MIN = 3.0
UNIFORM_ROLE_RADIUS_MAX = 12.0
UNIFORM_ROLE_MATCH_MAX_DISTANCE = 22.0
UNIFORM_ROLE_MATCH_MARGIN = 2.5

# Variable by venue.
FIELD_LENGTH = 103.95        # FIFA nominal: 105.0
FIELD_WIDTH = 63.55          # FIFA nominal: 68.0

# Fixed law-of-the-game markings.
PENALTY_AREA_LENGTH = 16.5
PENALTY_AREA_WIDTH = 40.32
GOAL_AREA_LENGTH = 5.5
GOAL_AREA_WIDTH = 18.32
CENTER_CIRCLE_RADIUS = 9.15
PENALTY_SPOT_DISTANCE = 11.0


def _validate_field_geometry() -> None:
    """Fail fast when the configured pitch cannot contain fixed markings."""
    if FIELD_LENGTH <= 2.0 * PENALTY_AREA_LENGTH:
        raise ValueError("FIELD_LENGTH must be larger than two penalty areas.")
    if FIELD_LENGTH <= 2.0 * GOAL_AREA_LENGTH:
        raise ValueError("FIELD_LENGTH must be larger than two goal areas.")
    if FIELD_LENGTH <= 2.0 * PENALTY_SPOT_DISTANCE:
        raise ValueError("FIELD_LENGTH must be larger than two penalty-spot offsets.")
    if FIELD_WIDTH <= PENALTY_AREA_WIDTH:
        raise ValueError("FIELD_WIDTH must be larger than the penalty-area width.")
    if FIELD_WIDTH <= GOAL_AREA_WIDTH:
        raise ValueError("FIELD_WIDTH must be larger than the goal-area width.")
    if CENTER_CIRCLE_RADIUS <= 0.0:
        raise ValueError("CENTER_CIRCLE_RADIUS must be positive.")


def penalty_area_y0() -> float:
    """Bottom Y of the penalty area on a pitch with the current width."""
    return (FIELD_WIDTH - PENALTY_AREA_WIDTH) / 2.0


def goal_area_y0() -> float:
    """Bottom Y of the goal area on a pitch with the current width."""
    return (FIELD_WIDTH - GOAL_AREA_WIDTH) / 2.0


def field_center_x() -> float:
    """Pitch centre X coordinate."""
    return FIELD_LENGTH / 2.0


def field_center_y() -> float:
    """Pitch centre Y coordinate."""
    return FIELD_WIDTH / 2.0


def penalty_arc_intersection_offset_y() -> float:
    """Y offset from the penalty spot to the arc-box intersection."""
    dx = PENALTY_AREA_LENGTH - PENALTY_SPOT_DISTANCE
    squared = CENTER_CIRCLE_RADIUS**2 - dx**2
    if squared < 0.0:
        raise ValueError(
            "Fixed penalty-arc geometry is incompatible with current field markings."
        )
    return sqrt(squared)


def penalty_arc_half_angle_deg() -> float:
    """Half-angle of the penalty arc that remains outside the penalty box."""
    dx = PENALTY_AREA_LENGTH - PENALTY_SPOT_DISTANCE
    ratio = max(-1.0, min(1.0, dx / CENTER_CIRCLE_RADIUS))
    return degrees(acos(ratio))


def build_pitch_reference_points() -> dict[int, tuple[float, float]]:
    """Reference map shown in the homography UI.

    These points are a visual guide and a convenient default when creating new
    ``PitchPair`` selections. The stored ``PitchPair.pitch_point`` remains the
    authoritative coordinate used by downstream calibration.
    """
    _validate_field_geometry()

    penalty_y = penalty_area_y0()
    goal_y = goal_area_y0()
    center_x = field_center_x()
    center_y = field_center_y()
    arc_offset_y = penalty_arc_intersection_offset_y()

    return {
        1: (0.0, 0.0),
        2: (0.0, penalty_y),
        3: (0.0, goal_y),
        4: (0.0, goal_y + GOAL_AREA_WIDTH),
        5: (0.0, penalty_y + PENALTY_AREA_WIDTH),
        6: (0.0, FIELD_WIDTH),
        7: (GOAL_AREA_LENGTH, goal_y),
        8: (GOAL_AREA_LENGTH, goal_y + GOAL_AREA_WIDTH),
        9: (PENALTY_SPOT_DISTANCE, center_y),
        10: (PENALTY_AREA_LENGTH, penalty_y),
        11: (PENALTY_AREA_LENGTH, center_y - arc_offset_y),
        12: (PENALTY_AREA_LENGTH, center_y + arc_offset_y),
        13: (PENALTY_AREA_LENGTH, penalty_y + PENALTY_AREA_WIDTH),
        14: (center_x, 0.0),
        15: (center_x, center_y - CENTER_CIRCLE_RADIUS),
        16: (center_x, center_y),
        17: (center_x, center_y + CENTER_CIRCLE_RADIUS),
        18: (center_x, FIELD_WIDTH),
        19: (FIELD_LENGTH - PENALTY_AREA_LENGTH, penalty_y),
        20: (FIELD_LENGTH - PENALTY_AREA_LENGTH, center_y - arc_offset_y),
        21: (FIELD_LENGTH - PENALTY_AREA_LENGTH, center_y + arc_offset_y),
        22: (FIELD_LENGTH - PENALTY_AREA_LENGTH, penalty_y + PENALTY_AREA_WIDTH),
        23: (FIELD_LENGTH - PENALTY_SPOT_DISTANCE, center_y),
        24: (FIELD_LENGTH - GOAL_AREA_LENGTH, goal_y),
        25: (FIELD_LENGTH - GOAL_AREA_LENGTH, goal_y + GOAL_AREA_WIDTH),
        26: (FIELD_LENGTH, 0.0),
        27: (FIELD_LENGTH, penalty_y),
        28: (FIELD_LENGTH, goal_y),
        29: (FIELD_LENGTH, goal_y + GOAL_AREA_WIDTH),
        30: (FIELD_LENGTH, penalty_y + PENALTY_AREA_WIDTH),
        31: (FIELD_LENGTH, FIELD_WIDTH),
    }


PITCH_REFERENCE_POINTS = build_pitch_reference_points()
