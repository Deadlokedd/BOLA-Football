"""Domain logic and data structures for offside detection."""

from .models import (
    AttackerState,
    CameraCalibration,
    FrameProcessingResult,
    OffsideDecision,
    PitchPair,
    PlayerProjection,
    PlayerProjectionDebug,
    ProjectedKeypointDebug,
)

__all__ = [
    "AttackerState",
    "CameraCalibration",
    "FrameProcessingResult",
    "OffsideDecision",
    "PitchPair",
    "PlayerProjection",
    "PlayerProjectionDebug",
    "ProjectedKeypointDebug",
]
