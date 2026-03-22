# main.py
import cv2
import numpy as np
import os
import time
from . import config
from .paths import VIDEOS_DIR, VISUALIZATION_OUT, JSON_OUT, JSON_DIR
from .pipeline import Pipeline
from .projection import compute_camera_center
from .offside import compute_offside_line
from .utils import io_handler, video, pitch_pairs
from .utils.team_classifier import classify_players
from .homography import calculate_h_matrix


def main():
    io_handler.clean_dirs(VISUALIZATION_OUT)
    os.makedirs(JSON_OUT, exist_ok=True)
    os.makedirs(VISUALIZATION_OUT, exist_ok=True)

    source_video = str(VIDEOS_DIR / config.VIDEO_FILE)
    pipeline = Pipeline()

    # ---- Extract clip ----
    clip_path, frame_idx = video.extract_clip(
        source_video, config.TARGET_SEC, config.TEMPORAL_WINDOW, config.VIDEO_FPS
    )
    frame = video.read_frame_by_index(clip_path, frame_idx)

    # ---- Homography (Load or GUI) ----
    pairs_path = JSON_DIR / "pitch_pairs.json"
    if pairs_path.exists():
        pairs_json = io_handler.load_json(pairs_path)
        src_pts = np.array([d["img_pt"]   for d in pairs_json], dtype=np.float32)
        dst_pts = np.array([d["pitch_pt"] for d in pairs_json], dtype=np.float32)
    else:
        src_pts, dst_pts, pairs_json = pitch_pairs.pitch_calibration(frame)
        io_handler.save_json(
            io_handler.serialize_results(pairs_json), JSON_OUT, "pitch_pairs.json"
        )

    H = calculate_h_matrix(src_pts, dst_pts)
    pipeline.H = H
    pipeline.C = compute_camera_center(
        src_pts, dst_pts, frame.shape[1], frame.shape[0]
    )

    # ---- Procesar clip ----
    frame, results = pipeline.process_clip(clip_path, frame_idx)

    # ---- Clasificación manual de jugadores ----
    team_labels_path = JSON_DIR / "team_labels.json"
    if team_labels_path.exists():
        labels = io_handler.load_json(team_labels_path)
    else:
        labels = classify_players(frame, results)
        io_handler.save_json(labels, JSON_OUT, "team_labels.json")

    # ---- Lógica de offside ----
    offside_data = compute_offside_line(results, labels)
    if offside_data is None:
        print("[Offside] No hay suficientes defensores.")
    else:
        print(f"[Offside] Línea en X={offside_data['offside_x']:.2f}m")


    # ---- Visualización (base + offside en una sola llamada) ----
    annotated_img, birds_eye_img = pipeline.visualize(
        frame,
        results,
        offside_data=offside_data,
        labels=labels,
    )

    # ---- Guardar outputs ----
    io_handler.save_img(annotated_img, VISUALIZATION_OUT, "annotated_frame.jpg")
    io_handler.save_img(birds_eye_img, VISUALIZATION_OUT, "birds_eye.jpg")

    os.unlink(clip_path)


if __name__ == "__main__":
    main()