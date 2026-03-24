"""Video helpers used by the offside workflow."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def extract_clip(
    video_path: str | Path,
    target_sec: float,
    num_frames: int,
    fps: float,
) -> tuple[Path, int]:
    """Extract the temporal window required by the 3D pose lifter."""
    temp_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    clip_path = Path(temp_file.name)
    temp_file.close()

    start_sec = max(0.0, target_sec - ((num_frames - 1) / fps))
    frame_index = num_frames - 1

    command = [
        "ffmpeg",
        "-y",
        "-ss",
        str(start_sec),
        "-i",
        str(video_path),
        "-frames:v",
        str(num_frames),
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "ultrafast",
        str(clip_path),
    ]

    log.info(
        "Extracting %d frame(s) ending at %.1fs",
        num_frames,
        target_sec,
    )
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip() or "no stderr output"
        raise RuntimeError(f"ffmpeg failed while extracting the clip: {stderr}")

    return clip_path, frame_index


def read_frame_by_index(video_path: str | Path, frame_index: int) -> np.ndarray:
    """Read a single frame by 0-based index."""
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
    return frame
