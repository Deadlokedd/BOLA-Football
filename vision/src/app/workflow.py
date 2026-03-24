"""High-level workflow for the offside detection run."""

from __future__ import annotations

import logging
from pathlib import Path

from .logging import log_step
from ..domain import settings
from ..domain.calibration import build_camera_calibration
from ..domain.models import pitch_pairs_to_arrays
from ..domain.offside import (
    compute_offside_decision,
    infer_attack_direction_from_pitch_pairs,
)
from ..io.storage import ProjectStorage
from ..io.video import extract_clip, read_frame_by_index
from ..rendering.debug_visualization import render_projection_debug_artifacts
from ..rendering.visualization import draw_birds_eye, draw_frame
from ..services.offside_pipeline import OffsidePipeline
from ..ui.pitch_calibration import run_pitch_calibration
from ..ui.team_labeling import classify_players

log = logging.getLogger(__name__)


def run() -> None:
    """Run the full offside-detection workflow."""
    storage = ProjectStorage(settings.VIDEO_FILE, settings.TARGET_SEC)
    storage.prepare_output_dirs()

    source_video = storage.video_path(settings.VIDEO_FILE)
    pipeline = OffsidePipeline()

    log_step(log, "Input Setup")
    log.info("Source video: %s", source_video.name)

    clip_path, frame_index = extract_clip(
        source_video,
        settings.TARGET_SEC,
        settings.WINDOW_SIZE,
        settings.VIDEO_FPS,
    )

    try:
        reference_frame = read_frame_by_index(clip_path, frame_index)

        log_step(log, "Calibration")
        pitch_pairs = storage.load_pitch_pairs()
        if pitch_pairs is None:
            log.info("No cached pitch calibration found. Launching helper UI.")
            pitch_pairs = run_pitch_calibration(reference_frame)
            if not pitch_pairs:
                raise RuntimeError(
                    "Pitch calibration was aborted before selecting enough points."
                )
            storage.save_pitch_pairs(pitch_pairs)
        else:
            log.info("Using cached pitch calibration")

        image_points, pitch_points = pitch_pairs_to_arrays(pitch_pairs)
        calibration = build_camera_calibration(
            image_points=image_points,
            pitch_points=pitch_points,
            image_width=reference_frame.shape[1],
            image_height=reference_frame.shape[0],
            pitch_pairs=pitch_pairs,
        )
        attack_direction = infer_attack_direction_from_pitch_pairs(pitch_pairs)
        pipeline.set_calibration(calibration)

        log_step(log, "Pose And Projection")
        frame_result = pipeline.process_clip(clip_path, frame_index)

        log_step(log, "Team Labels")
        labels = storage.load_team_labels()
        if labels is None:
            log.info("No cached team labels found. Launching helper UI.")
            labels = classify_players(frame_result.frame, frame_result.players)
            if labels is None:
                raise RuntimeError("Team labelling was aborted by the user.")
            storage.save_team_labels(labels)
        elif len(labels) != len(frame_result.players):
            log.warning(
                "Discarding cached team labels: expected %d labels and found %d.",
                len(frame_result.players),
                len(labels),
            )
            labels = classify_players(frame_result.frame, frame_result.players)
            if labels is None:
                raise RuntimeError("Team labelling was aborted by the user.")
            storage.save_team_labels(labels)
        else:
            log.info("Using cached team labels")

        log_step(log, "Offside Decision")
        offside_decision = compute_offside_decision(
            frame_result.players,
            labels,
            attack_direction=attack_direction,
        )
        if offside_decision is None:
            log.warning("Not enough defenders to compute the offside line.")
        else:
            direction_label = "left" if offside_decision.attack_direction < 0 else "right"
            log.info("Play direction: %s goal", direction_label)
            log.info("Offside line at X=%.2f m", offside_decision.offside_x)

        log_step(log, "Rendering")
        annotated_frame = draw_frame(
            frame_result.frame,
            frame_result.players,
            calibration.homography,
            labels=labels,
            offside_decision=offside_decision,
            attack_direction=attack_direction,
        )
        birds_eye = draw_birds_eye(
            frame_result.players,
            labels=labels,
            offside_decision=offside_decision,
            attack_direction=attack_direction,
        )
        debug_images = render_projection_debug_artifacts(
            frame_result.frame,
            frame_result.players,
            calibration.homography,
            labels=labels,
            offside_decision=offside_decision,
            attack_direction=attack_direction,
        )

        log_step(log, "Saving Outputs")
        storage.save_pitch_pairs(pitch_pairs)
        storage.save_team_labels(labels)
        storage.save_player_projections(frame_result.players)
        storage.save_offside_decision(offside_decision)
        storage.save_visualizations(annotated_frame, birds_eye)
        storage.save_debug_visualizations(debug_images)
        log.info(
            "Results saved to images/ and images/debug/",
        )
    finally:
        _safe_unlink(clip_path)


def _safe_unlink(path: Path) -> None:
    """Best-effort cleanup for temporary files."""
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("Could not remove temporary clip %s: %s", path, exc)
