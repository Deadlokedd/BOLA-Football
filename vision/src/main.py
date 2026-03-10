"""CLI script to run the offside detection pipeline on a video clip.

Workflow:
    1. Extract clip from source video (CLIP_START_SEC → CLIP_END_SEC).
    2. Run 3D pose on the full clip.
    3. Extract the target frame at TARGET_SEC.
    4. Run 2D pose + homography + projection + visualization on the target frame.
"""

import cv2          # temp
import numpy as np  # temp
import os

from . import config
from .paths import VIDEOS_DIR, VISUALIZATION_OUT
from .pipeline import Pipeline
from .homography import calibrate_from_clicks
from .projection import compute_camera_center
from .utils import io_handler, video


def main():
    io_handler.clean_dirs(VISUALIZATION_OUT)

    source_video = str(VIDEOS_DIR / config.VIDEO_FILE)
    pipeline = Pipeline()

    # ---- Extract clip ----
    clip_path = video.extract_clip(
        source_video, config.CLIP_START_SEC, config.CLIP_END_SEC
    )

    # ---- 3D pose estimation on full clip ----
    all_frames_3d = pipeline.pose3d.lift_video(clip_path)

    # ---- Extract frame ----
    frame_offset = config.TARGET_SEC - config.CLIP_START_SEC
    frame_idx = int(round(frame_offset * config.VIDEO_FPS))
    frame_img = video.read_frame_at(clip_path, frame_offset)
    
    kps_3d_frame = all_frames_3d[frame_idx]

    # ---- Homography and Camera Extrinsics ----
    # Hardcoded for match3_1
    src_pts = np.array([(612, 171), (758, 194), (1014, 234), (987, 203), (942, 178), (760, 144), (877, 156), (1025, 173)], dtype=np.float32)
    dst_pts = np.array(config.HOMOGRAPHY_PITCH_POINTS, dtype=np.float32)
    H, _ = cv2.findHomography(src_pts, dst_pts)
    # H, src_pts, dst_pts = calibrate_from_clicks(frame_img)
    pipeline.H = H    
    C = compute_camera_center(src_pts, dst_pts, frame_img.shape[1], frame_img.shape[0])
    pipeline.C = C

    # ---- Process target frame ----
    results = pipeline.process_target_frame(frame_img, kps_3d_frame)

    # ---- Visualization ----
    annotated_img, birds_eye_img = pipeline.visualize(frame_img, results)
    io_handler.save_img(annotated_img, VISUALIZATION_OUT, "annotated_frame.jpg")
    io_handler.save_img(birds_eye_img, VISUALIZATION_OUT, "birds_eye.jpg")
    io_handler.save_json(io_handler.serialize_results(results), VISUALIZATION_OUT, "results.json")

    os.unlink(clip_path)


if __name__ == "__main__":
    main()
