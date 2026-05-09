"""Debug script: per-player crop PNGs, 3D pose CSV, and ground-projection CSV.

Outputs are written to data/results/debug/player_data/:
  player_crops/player_XX.png  – bbox crop from the target frame
  pose_3d.csv                 – H36M 17-joint 3D pose (root-relative metres, Z-up)
  keypoints_2d.csv            – COCO body17 2D keypoints in image and crop coords
  ground_projection.csv       – offside-relevant joints projected onto the pitch plane
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import cv2
import numpy as np

from .debug_run import _load_preload_pitch_pairs, _load_preload_team_profile
from .logging import log_step
from .session import WorkflowSession
from ..domain.calibration import reproject_pitch_points
from ..domain.models import CameraCalibration, PlayerProjection
from ..io import paths

log = logging.getLogger(__name__)

OUTPUT_DIR = paths.RESULTS_DIR / "debug" / "player_data"

# Standard COCO body17 joint names (index → name).
COCO_BODY17_NAMES = [
    "nose",           # 0
    "left_eye",       # 1
    "right_eye",      # 2
    "left_ear",       # 3
    "right_ear",      # 4
    "left_shoulder",  # 5
    "right_shoulder", # 6
    "left_elbow",     # 7
    "right_elbow",    # 8
    "left_wrist",     # 9
    "right_wrist",    # 10
    "left_hip",       # 11
    "right_hip",      # 12
    "left_knee",      # 13
    "right_knee",     # 14
    "left_ankle",     # 15
    "right_ankle",    # 16
]

# Standard H36M 17-joint names (index → name).
H36M_JOINT_NAMES = [
    "pelvis",          # 0  (root)
    "right_hip",       # 1
    "right_knee",      # 2
    "right_foot",      # 3
    "left_hip",        # 4
    "left_knee",       # 5
    "left_foot",       # 6
    "spine",           # 7
    "thorax",          # 8
    "neck",            # 9
    "head",            # 10
    "left_shoulder",   # 11
    "left_elbow",      # 12
    "left_wrist",      # 13
    "right_shoulder",  # 14
    "right_elbow",     # 15
    "right_wrist",     # 16
]


def run_player_debug(*, apply_lens_correction: bool = True) -> None:
    """Run the pipeline headlessly and dump per-player debug data."""
    log_step(log, "Player debug run (headless)")
    session = WorkflowSession(apply_lens_correction=apply_lens_correction)
    session.prepare()

    pitch_pairs = session.cached_pitch_pairs or _load_preload_pitch_pairs()
    if not pitch_pairs:
        raise RuntimeError(
            "No cached pitch pairs found and no fallback preload available. "
            "Run the UI workflow once to calibrate first."
        )
    log.info("Using pitch pairs (%d points).", len(pitch_pairs))
    session.set_pitch_pairs(list(pitch_pairs), persist=False)

    log_step(log, "Processing frames (pose + projection)")
    result = session.ensure_processed()

    log_step(log, "Saving player debug data")
    _save_player_data(result.frame, result.players, session.calibration)
    log.info("Player debug data written to %s", OUTPUT_DIR)


def _save_player_data(
    frame: np.ndarray,
    players: list[PlayerProjection],
    calibration: CameraCalibration,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    crops_dir = OUTPUT_DIR / "player_crops"
    crops_dir.mkdir(exist_ok=True)

    _save_crops(frame, players, crops_dir)
    _save_pose_3d_csv(players, OUTPUT_DIR / "pose_3d.csv")
    _save_keypoints_2d_csv(players, OUTPUT_DIR / "keypoints_2d.csv")
    _save_ground_projection_csv(players, calibration, OUTPUT_DIR / "ground_projection.csv")


_CROP_PAD = 15


def _save_crops(
    frame: np.ndarray,
    players: list[PlayerProjection],
    crops_dir: Path,
) -> None:
    """Save a padded bbox crop PNG (with bbox outline) for each player."""
    h, w = frame.shape[:2]
    for player in players:
        bbox = player.bbox  # [x1, y1, x2, y2] in pixel coords
        bx1 = int(bbox[0])
        by1 = int(bbox[1])
        bx2 = int(bbox[2])
        by2 = int(bbox[3])

        cx1 = max(0, bx1 - _CROP_PAD)
        cy1 = max(0, by1 - _CROP_PAD)
        cx2 = min(w, bx2 + _CROP_PAD)
        cy2 = min(h, by2 + _CROP_PAD)

        crop = frame[cy1:cy2, cx1:cx2].copy()


        out_path = crops_dir / f"player_{player.index:02d}.png"
        cv2.imwrite(str(out_path), crop)
        log.debug("Saved crop %s", out_path.name)


def _save_pose_3d_csv(players: list[PlayerProjection], csv_path: Path) -> None:
    """Save H36M 3D keypoints (root-relative metres, Z-up) for every player.

    Columns: player_index, joint_index, joint_name, x_m, y_m, z_m
    """
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["player_index", "joint_index", "joint_name", "x_m", "y_m", "z_m"])
        for player in players:
            if player.keypoints_3d_h36m is None:
                log.warning("Player %d has no 3D keypoints; skipping.", player.index)
                continue
            kps = player.keypoints_3d_h36m  # shape (17, 3)
            for j, name in enumerate(H36M_JOINT_NAMES):
                if j >= len(kps):
                    break
                x, y, z = float(kps[j, 0]), float(kps[j, 1]), float(kps[j, 2])
                writer.writerow([player.index, j, name, f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"])


def _save_keypoints_2d_csv(players: list[PlayerProjection], csv_path: Path) -> None:
    """Save 2D keypoints in image coords and bbox-relative crop coords.

    Two sources are written, distinguished by the ``source`` column:
    - ``body17``    : COCO body17 joints from the pose estimator (17 joints)
    - ``offside_kp``: all OFFSIDE_RELEVANT_KEYPOINTS (heels, toes, head, ears, …)
                      taken from projection_debug; includes joints not in body17.

    Columns: player_index, source, joint_name,
             image_x_px, image_y_px, crop_x_px, crop_y_px, score,
             bbox_x1, bbox_y1, bbox_x2, bbox_y2
    """
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "player_index", "source", "joint_name",
            "image_x_px", "image_y_px",
            "crop_x_px", "crop_y_px",
            "score",
            "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        ])
        for player in players:
            bbox = player.bbox
            x1, y1 = float(bbox[0]), float(bbox[1])
            x2, y2 = float(bbox[2]), float(bbox[3])

            # --- body17 block ---
            kps = player.keypoints_body17        # (17, 2) absolute pixel coords
            scores = player.keypoint_scores_body17  # (17,) or None
            for j, name in enumerate(COCO_BODY17_NAMES):
                if j >= len(kps):
                    break
                img_x, img_y = float(kps[j, 0]), float(kps[j, 1])
                score = f"{float(scores[j]):.4f}" if scores is not None else ""
                writer.writerow([
                    player.index, "body17", name,
                    f"{img_x:.2f}", f"{img_y:.2f}",
                    f"{img_x - x1:.2f}", f"{img_y - y1:.2f}",
                    score,
                    f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                ])

            # --- offside-relevant block (heels, toes, head, ears, …) ---
            if player.projection_debug is None:
                continue
            for kp_name, kp_debug in player.projection_debug.keypoints.items():
                img_x = float(kp_debug.image_point_xy[0])
                img_y = float(kp_debug.image_point_xy[1])
                writer.writerow([
                    player.index, "offside_kp", kp_name,
                    f"{img_x:.2f}", f"{img_y:.2f}",
                    f"{img_x - x1:.2f}", f"{img_y - y1:.2f}",
                    f"{kp_debug.score_2d:.4f}",
                    f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                ])


def _save_ground_projection_csv(
    players: list[PlayerProjection],
    calibration: CameraCalibration,
    csv_path: Path,
) -> None:
    """Save per-keypoint projection data sufficient to reproduce the drop-line visualization.

    Each row is one offside-relevant keypoint for one player. Columns:

    player_index, keypoint_name
      -- image position (start of the vertical drop line) --
    image_x_px, image_y_px       absolute pixel coords in the full frame
    crop_x_px,  crop_y_px        pixel coords relative to the player's bbox crop
    score_2d                     2D detection confidence
    used                         True if the keypoint was projected (passed threshold)
    skip_reason                  reason it was skipped, or empty
      -- apparent ground position (homography only, no height correction) --
    apparent_pitch_x_m, apparent_pitch_y_m
    apparent_image_x_px, apparent_image_y_px  reprojected back to image space
      -- corrected ground projection (height-corrected via similar-triangles) --
    pitch_x_m, pitch_y_m         empty when not projected
    projected_image_x_px, projected_image_y_px  circle position in image; empty when not projected
      -- anchor (foot keypoint used as ground reference) --
    anchor_name
    anchor_pitch_x_m, anchor_pitch_y_m
      -- bbox --
    bbox_x1, bbox_y1, bbox_x2, bbox_y2
    """
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "player_index", "keypoint_name",
            "image_x_px", "image_y_px",
            "crop_x_px", "crop_y_px",
            "score_2d", "used", "skip_reason",
            "apparent_pitch_x_m", "apparent_pitch_y_m",
            "apparent_image_x_px", "apparent_image_y_px",
            "pitch_x_m", "pitch_y_m",
            "projected_image_x_px", "projected_image_y_px",
            "anchor_name", "anchor_pitch_x_m", "anchor_pitch_y_m",
            "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        ])
        for player in players:
            if player.projection_debug is None:
                continue
            pd = player.projection_debug
            bbox = player.bbox
            x1, y1 = float(bbox[0]), float(bbox[1])
            x2, y2 = float(bbox[2]), float(bbox[3])
            anchor_pitch = pd.anchor_pitch_xy

            for kp_name, kp_debug in pd.keypoints.items():
                img_x = float(kp_debug.image_point_xy[0])
                img_y = float(kp_debug.image_point_xy[1])

                # Apparent position reproyected back to image
                app_pt = kp_debug.apparent_pitch_xy
                app_img = reproject_pitch_points(
                    calibration.homography,
                    np.array([[float(app_pt[0]), float(app_pt[1])]], dtype=np.float32),
                )[0]

                # Corrected projection reproyected back to image (only when used)
                if kp_debug.projected_pitch_xy is not None:
                    proj_pt = kp_debug.projected_pitch_xy
                    proj_img = reproject_pitch_points(
                        calibration.homography,
                        np.array([[float(proj_pt[0]), float(proj_pt[1])]], dtype=np.float32),
                    )[0]
                    pitch_x = f"{float(proj_pt[0]):.6f}"
                    pitch_y = f"{float(proj_pt[1]):.6f}"
                    proj_img_x = f"{float(proj_img[0]):.2f}"
                    proj_img_y = f"{float(proj_img[1]):.2f}"
                else:
                    pitch_x = pitch_y = proj_img_x = proj_img_y = ""

                writer.writerow([
                    player.index, kp_name,
                    f"{img_x:.2f}", f"{img_y:.2f}",
                    f"{img_x - x1:.2f}", f"{img_y - y1:.2f}",
                    f"{kp_debug.score_2d:.4f}", kp_debug.used, kp_debug.skip_reason or "",
                    f"{float(app_pt[0]):.6f}", f"{float(app_pt[1]):.6f}",
                    f"{float(app_img[0]):.2f}", f"{float(app_img[1]):.2f}",
                    pitch_x, pitch_y,
                    proj_img_x, proj_img_y,
                    pd.anchor_name,
                    f"{float(anchor_pitch[0]):.6f}", f"{float(anchor_pitch[1]):.6f}",
                    f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                ])
