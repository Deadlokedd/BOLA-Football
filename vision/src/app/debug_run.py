"""Headless debug runner that dumps intermediate artefacts as PNGs."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .logging import log_step
from .session import WorkflowSession
from ..domain.models import PitchPair, TeamColorProfile
from ..io import paths

PRELOAD_PITCH_PAIRS_PATH = paths.PRELOAD_DIR / "pitch_pairs.json"
PRELOAD_TEAM_PROFILE_PATH = paths.PRELOAD_DIR / "team_profile.json"

log = logging.getLogger(__name__)

DEBUG_OUTPUT_DIR = paths.RESULTS_DIR / "debug"


def run_debug(*, apply_lens_correction: bool = True) -> None:
    """Run vision end-to-end without UI and dump every debug image as PNG."""
    log_step(log, "Debug run (headless)")
    session = WorkflowSession(apply_lens_correction=apply_lens_correction)
    session.prepare()

    pitch_pairs = session.cached_pitch_pairs or _load_preload_pitch_pairs()
    if not pitch_pairs:
        raise RuntimeError(
            "No cached pitch pairs found for this video/target and no "
            f"fallback found at {PRELOAD_PITCH_PAIRS_PATH}. "
            "Run the UI workflow once to calibrate, then retry --debug."
        )
    log.info("Using pitch pairs (%d points).", len(pitch_pairs))
    session.set_pitch_pairs(list(pitch_pairs), persist=False)

    log_step(log, "Processing frames (pose + projection)")
    session.ensure_processed()

    log_step(log, "Resolving team labels")
    profile = session.load_team_profile() or _load_preload_team_profile()
    if profile is not None:
        log.info("Using team colour profile.")
        labels = session.build_labels_from_profile(profile)
    else:
        log.info("No team profile available; running automatic clustering.")
        cluster_result = session.compute_cluster_preview({})
        attacking_cluster_id = 0
        session.set_labeling_context({}, cluster_result, attacking_cluster_id)
        labels = session.build_labels_from_ui({}, cluster_result, attacking_cluster_id)
    session.set_labels(labels)

    log_step(log, "Rendering outputs")
    session.compute_outputs(include_debug_artifacts=True)

    _dump_debug_images(session)


def _dump_debug_images(session: WorkflowSession) -> None:
    """Write every available debug image as PNG into the debug directory."""
    DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images: dict[str, np.ndarray] = {}
    if session.annotated_frame is not None:
        images["annotated_frame"] = session.annotated_frame
    if session.birds_eye is not None:
        images["birds_eye"] = session.birds_eye
    if session.raw_reference_frame is not None:
        images["reference_raw"] = session.raw_reference_frame
    if session.reference_frame is not None:
        images["reference_undistorted"] = session.reference_frame
    if session.debug_images:
        for relative_path, image in session.debug_images.items():
            stem = Path(relative_path).with_suffix("")
            images[str(stem)] = image

    for name, image in images.items():
        out_path = DEBUG_OUTPUT_DIR / f"{name}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), image)
        log.info("Saved %s", out_path.relative_to(paths.PROJECT_ROOT))

    log.info("Debug artefacts written to %s", DEBUG_OUTPUT_DIR)


def _load_preload_team_profile() -> TeamColorProfile | None:
    """Load team colour profile from the static preload file, ignoring frame-space metadata."""
    if not PRELOAD_TEAM_PROFILE_PATH.exists():
        return None
    data = json.loads(PRELOAD_TEAM_PROFILE_PATH.read_text())
    payload = data.get("team_profile") if isinstance(data, dict) else data
    if not isinstance(payload, dict):
        return None
    log.info("Loaded preload team profile from %s", PRELOAD_TEAM_PROFILE_PATH)
    return TeamColorProfile.from_dict(payload)


def _load_preload_pitch_pairs() -> list[PitchPair] | None:
    """Load pitch pairs from the static preload file, ignoring frame-space metadata."""
    if not PRELOAD_PITCH_PAIRS_PATH.exists():
        return None
    data = json.loads(PRELOAD_PITCH_PAIRS_PATH.read_text())
    raw_pairs = data.get("pitch_pairs") if isinstance(data, dict) else data
    if not raw_pairs:
        return None
    log.info("Loaded preload pitch pairs from %s", PRELOAD_PITCH_PAIRS_PATH)
    return [PitchPair.from_dict(item) for item in raw_pairs]
