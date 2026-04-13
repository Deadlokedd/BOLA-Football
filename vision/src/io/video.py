"""Video helpers used by the offside workflow."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(slots=True)
class FrameWindow:
    """Small in-memory frame window centred on the target instant."""

    frames: list[np.ndarray]
    target_frame_index: int
    source_fps: float
    source_start_frame: int
    source_target_frame: int


def read_frame_window(
    video_path: str | Path,
    target_sec: float,
    window_size: int,
    fps: float,
    frame_processor: Callable[[np.ndarray], np.ndarray] | None = None,
) -> FrameWindow:
    """Read the exact causal frame window required by pose lifting."""
    if window_size < 1:
        raise ValueError(f"window_size must be positive, got {window_size!r}.")

    source_fps, total_frames = _read_video_metadata(video_path, fallback_fps=fps)
    target_frame = int(round(float(target_sec) * source_fps))
    if total_frames > 0:
        target_frame = max(0, min(total_frames - 1, target_frame))

    past_context = window_size - 1
    start_frame = max(0, target_frame - past_context)
    num_frames = target_frame - start_frame + 1
    frame_index = target_frame - start_frame

    log.info(
        "Reading %d-frame pose-lift window around %.3fs directly from source (fps=%.3f, target index=%d)",
        num_frames,
        target_sec,
        source_fps,
        frame_index,
    )
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video {video_path}")

    frames: list[np.ndarray] = []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for offset in range(num_frames):
            ok, frame = capture.read()
            if not ok:
                missing_frame = start_frame + offset
                raise RuntimeError(
                    f"Could not read frame {missing_frame} from {video_path}"
                )
            if frame_processor is not None:
                frame = frame_processor(frame)
            frames.append(frame)
    finally:
        capture.release()

    return FrameWindow(
        frames=frames,
        target_frame_index=frame_index,
        source_fps=source_fps,
        source_start_frame=start_frame,
        source_target_frame=target_frame,
    )


def read_frame_by_index(
    video_path: str | Path,
    frame_index: int,
    frame_processor: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Read a single frame by 0-based index."""
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
    if frame_processor is not None:
        frame = frame_processor(frame)
    return frame


def _read_video_metadata(
    video_path: str | Path,
    fallback_fps: float,
) -> tuple[float, int]:
    """Read FPS and frame count from the source video."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    resolved_fps = fps if fps > 1e-6 else float(fallback_fps)
    if resolved_fps <= 1e-6:
        raise RuntimeError(f"Could not determine a valid FPS for {video_path}")
    return resolved_fps, total_frames
