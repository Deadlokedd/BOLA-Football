"""Utility functions for video processing."""
import subprocess
import tempfile
import cv2


def extract_clip(video_path, target_sec, num_frames, fps):
    """Use ffmpeg to extract exactly num_frames ending at target_sec.

    En modo causal el frame de interés es el último del clip.
    Los (num_frames - 1) frames anteriores proporcionan el contexto temporal.

    Returns:
        Tuple of (path to temporary clip file, index of the target frame).
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = tmp.name
    tmp.close()

    # Todos los frames antes del target + el target al final
    start_sec = max(0.0, target_sec - ((num_frames - 1) / fps))
    frame_idx = num_frames - 1  # el frame de interés es el último

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start_sec),
        "-i", video_path,
        "-frames:v", str(num_frames),
        "-r", str(fps),              # <-- forzar fps de salida
        "-c:v", "libx264", "-crf", "18", "-preset", "ultrafast",
        tmp_path,
    ]

    print(f"[Clip] Extracting {num_frames} frames ending at {target_sec}s → {tmp_path}")
    subprocess.run(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )
    return tmp_path, frame_idx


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


def read_frame_by_index(video_path: str, frame_idx: int) -> 'np.ndarray':
    """Read a single frame by 0-based index from a video."""
    import numpy as np
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(
            f"Could not read frame {frame_idx} from {video_path}"
        )
    return frame