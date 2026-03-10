"""Utility functions for video processing."""

import subprocess
import tempfile
import cv2


def extract_clip(video_path, start, end):
    """Use ffmpeg to extract a clip

    Returns the path to a temporary clip file.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = tmp.name
    tmp.close()

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-to", str(end),
        "-i", video_path,
        "-c", "copy",
        tmp_path,
    ]
    print(f"[Clip] Extracting {start}s–{end}s → {tmp_path}")
    subprocess.run(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )
    return tmp_path


def read_frame_at(video_path, timestamp_sec):
    """Read a single frame at *timestamp_sec* from a video."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(
            f"Could not read frame at {timestamp_sec}s from {video_path}"
        )
    return frame
