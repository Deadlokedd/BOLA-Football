"""Reusable session controller for the guided workflow UI."""

from __future__ import annotations

import os
import logging
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np

from ..domain import settings
from ..domain.calibration import (
    build_camera_calibration,
    build_default_camera_matrix,
    calculate_homography,
    compute_reprojection_errors,
    reproject_pitch_points,
    resolve_undistort_camera_matrix,
    undistort_frame,
)
from ..domain.models import (
    FrameProcessingResult,
    OffsideDecision,
    PitchPair,
    TeamColorProfile,
    pitch_pairs_to_arrays,
)
from ..domain.offside import (
    compute_offside_decision,
    infer_attack_direction_from_pitch_pairs,
)
from ..io import paths
from ..io.intrinsics import load_camera_intrinsics
from ..io.storage import ProjectStorage
from ..io.video import FrameWindow, read_frame_by_index, read_frame_window
from ..rendering.debug_visualization import render_projection_debug_artifacts
from ..rendering.team_cluster_map import draw_team_cluster_debug_map
from ..rendering.visualization import draw_birds_eye, draw_frame
from ..services.offside_pipeline import OffsidePipeline
from ..services.team_color_classifier import (
    UniformClusterResult,
    build_team_cluster_debug_snapshot,
    build_labels_from_color_profile,
    build_labels_from_clusters,
    build_team_color_profile,
    classify_uniform_clusters,
)

log = logging.getLogger(__name__)


def _resolve_source_video(source_video: str | None) -> str:
    """Resolve a file path override while preserving virtual live sources."""
    if source_video is None:
        configured = os.getenv("INPUT_VIDEO_PATH", "").strip()
        if not configured:
            raise RuntimeError(
                "INPUT_VIDEO_PATH no está configurada. "
                "Lanza vision desde run_all.sh o exporta esa variable antes de arrancar."
            )
        return str(Path(configured).expanduser().resolve())
    if source_video.startswith("live:"):
        return source_video
    return str(Path(source_video).expanduser().resolve())


def _default_video_name(source_video: str) -> str:
    """Return a stable storage/display name for the configured source."""
    if source_video.startswith("live:"):
        return source_video
    return Path(source_video).name


def _resolve_target_second(target_sec: float | None) -> float:
    """Resolve the target second from an explicit value or the launcher env."""
    if target_sec is not None:
        return float(target_sec)
    configured = os.getenv("INPUT_TARGET_SEC", "").strip()
    if not configured:
        raise RuntimeError(
            "INPUT_TARGET_SEC no está configurada. "
            "Lanza vision desde run_all.sh o exporta esa variable antes de arrancar."
        )
    return float(configured)


@dataclass(slots=True)
class CalibrationReview:
    """Evaluation bundle shown after pitch calibration editing."""

    reprojected_points: dict[int, np.ndarray]
    mean_error_px: float
    max_error_px: float
    max_error_point_id: int | None


class WorkflowSession:
    """Stateful session controller shared by the Qt wizard pages."""

    def __init__(
        self,
        *,
        video_file: str | None = None,
        target_sec: float | None = None,
        apply_lens_correction: bool = True,
        storage_key: str | None = None,
        pipeline: OffsidePipeline | None = None,
        preloaded_frame_window: FrameWindow | None = None,
        preloaded_raw_reference_frame: np.ndarray | None = None,
        source_video: str | None = None,
        reset_outputs_on_prepare: bool = True,
    ) -> None:
        default_source_video = _resolve_source_video(source_video)
        self.video_file = video_file or _default_video_name(default_source_video)
        self.target_sec = _resolve_target_second(target_sec)
        self.apply_lens_correction = bool(apply_lens_correction)
        self.storage = ProjectStorage(
            self.video_file,
            self.target_sec,
            storage_key=storage_key,
        )
        self.pipeline = pipeline or OffsidePipeline()
        self._preloaded_frame_window = preloaded_frame_window
        self._preloaded_raw_reference_frame = preloaded_raw_reference_frame
        self._source_video_override = default_source_video
        self.reset_outputs_on_prepare = bool(reset_outputs_on_prepare)

        self.source_video = None
        self.intrinsics = None
        self.intrinsics_signature: str | None = None
        self.intrinsics_source: str | None = None
        self.frame_space = (
            "undistorted_optimal_alpha0"
            if self.apply_lens_correction
            else "raw"
        )
        self.cache_metadata: dict[str, str | None] = {}
        self.frame_window: FrameWindow | None = None
        self.frame_index: int = 0
        self.raw_reference_frame: np.ndarray | None = None
        self.reference_frame: np.ndarray | None = None
        self.resolved_camera_matrix: np.ndarray | None = None
        self.calibration_dist_coeffs: np.ndarray | None = None

        self.cached_pitch_pairs: list[PitchPair] | None = None
        self.calibration_source: str = "undecided"

        self.pitch_pairs: list[PitchPair] | None = None
        self.calibration = None
        self.attack_direction = 1
        self.frame_result: FrameProcessingResult | None = None
        self.labels: list[str | None] | None = None
        self.offside_decision: OffsideDecision | None = None
        self.annotated_frame: np.ndarray | None = None
        self.birds_eye: np.ndarray | None = None
        self.debug_images: dict[str, np.ndarray] | None = None
        self.render_players = None
        self.special_roles: dict[str, int | None] = {}
        self.cluster_result: UniformClusterResult | None = None
        self.attacking_cluster_id: int | None = None
        self.team_profile: TeamColorProfile | None = None

        self._prepared = False

    def prepare(self) -> None:
        """Load input media, reusable metadata and the target reference frame."""
        if self._prepared:
            return

        if self.reset_outputs_on_prepare:
            self.storage.prepare_output_dirs()
        self.source_video = (
            Path(self._source_video_override)
            if self._source_video_override is not None
            else self.storage.video_path(self.video_file)
        )
        if self.apply_lens_correction:
            self.intrinsics = load_camera_intrinsics(paths.CAMERA_INTRINSICS_PATH)
        else:
            self.intrinsics = None
        self.intrinsics_signature = (
            self.intrinsics.signature if self.intrinsics is not None else None
        )
        self.intrinsics_source = (
            self.intrinsics.source_path if self.intrinsics is not None else None
        )
        self.cache_metadata = {
            "frame_space": self.frame_space,
            "intrinsics_signature": (
                self.intrinsics_signature if self.apply_lens_correction else None
            ),
            "intrinsics_source": (
                self.intrinsics_source if self.apply_lens_correction else None
            ),
        }

        if self._preloaded_frame_window is not None:
            self._prepare_from_preloaded_frames()
        else:
            frame_processor = None
            processor_key = "raw"
            if self.intrinsics is not None and self.apply_lens_correction:
                frame_processor = lambda frame: undistort_frame(frame, self.intrinsics)
                processor_key = f"undistort:{self.intrinsics_signature or 'default'}"

            self.frame_window = read_frame_window(
                self.source_video,
                self.target_sec,
                settings.POSE_LIFT_WINDOW_SIZE,
                settings.VIDEO_FPS,
                frame_processor=frame_processor,
                processor_key=processor_key,
            )
            self.frame_index = self.frame_window.target_frame_index
            if self.apply_lens_correction:
                self.raw_reference_frame = read_frame_by_index(
                    self.source_video,
                    self.frame_window.source_target_frame,
                )
            else:
                self.raw_reference_frame = self.frame_window.frames[self.frame_index].copy()
            self.reference_frame = self.frame_window.frames[self.frame_index].copy()

        if self.reference_frame is not None:
            if self.intrinsics is not None and self.apply_lens_correction:
                self.resolved_camera_matrix = resolve_undistort_camera_matrix(
                    self.intrinsics,
                    image_width=self.reference_frame.shape[1],
                    image_height=self.reference_frame.shape[0],
                    alpha=0.0,
                )
                self.calibration_dist_coeffs = np.zeros_like(
                    self.intrinsics.dist_coeffs,
                    dtype=np.float64,
                )
            elif not self.apply_lens_correction:
                self.resolved_camera_matrix = build_default_camera_matrix(
                    image_width=self.reference_frame.shape[1],
                    image_height=self.reference_frame.shape[0],
                )
                self.calibration_dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        self.cached_pitch_pairs = self.storage.load_pitch_pairs(
            expected_frame_space=self.frame_space,
            expected_intrinsics_signature=self.cache_metadata["intrinsics_signature"],
        )
        if not self.cached_pitch_pairs:
            self.calibration_source = "fresh"
        elif self.calibration_source not in {"cached", "fresh"}:
            self.calibration_source = "undecided"
        self._prepared = True

    def _prepare_from_preloaded_frames(self) -> None:
        """Materialise a frame window already available in memory."""
        preloaded = self._preloaded_frame_window
        if preloaded is None:
            raise RuntimeError("No preloaded frame window was provided.")

        raw_frames = [frame.copy() for frame in preloaded.frames]
        self.frame_index = preloaded.target_frame_index
        self.raw_reference_frame = (
            self._preloaded_raw_reference_frame.copy()
            if self._preloaded_raw_reference_frame is not None
            else raw_frames[self.frame_index].copy()
        )

        if self.intrinsics is not None and self.apply_lens_correction:
            processed_frames = [
                undistort_frame(frame, self.intrinsics)
                for frame in raw_frames
            ]
        else:
            processed_frames = [frame.copy() for frame in raw_frames]

        self.frame_window = FrameWindow(
            frames=processed_frames,
            target_frame_index=preloaded.target_frame_index,
            source_fps=preloaded.source_fps,
            source_start_frame=preloaded.source_start_frame,
            source_target_frame=preloaded.source_target_frame,
        )
        self.reference_frame = self.frame_window.frames[self.frame_index].copy()

    def build_calibration_review(
        self,
        pitch_pairs: list[PitchPair],
    ) -> CalibrationReview:
        """Evaluate a set of calibration points before accepting them."""
        image_points, pitch_points = pitch_pairs_to_arrays(pitch_pairs)
        homography = calculate_homography(image_points, pitch_points)
        errors = compute_reprojection_errors(homography, image_points, pitch_points)
        reprojected = reproject_pitch_points(homography, pitch_points)
        reprojected_points = {
            selection.point_id: point.astype(np.float32)
            for selection, point in zip(pitch_pairs, reprojected, strict=False)
        }
        max_error_index = int(np.argmax(errors)) if len(errors) else -1
        return CalibrationReview(
            reprojected_points=reprojected_points,
            mean_error_px=float(np.mean(errors)) if len(errors) else 0.0,
            max_error_px=float(np.max(errors)) if len(errors) else 0.0,
            max_error_point_id=pitch_pairs[max_error_index].point_id if len(errors) else None,
        )

    def set_pitch_pairs(
        self,
        pitch_pairs: list[PitchPair],
        *,
        persist: bool = True,
    ) -> None:
        """Accept pitch pairs, build calibration and optionally persist them."""
        self.prepare()
        if self.reference_frame is None:
            raise RuntimeError("Reference frame is unavailable.")

        self.pitch_pairs = list(pitch_pairs)
        image_points, pitch_points = pitch_pairs_to_arrays(self.pitch_pairs)
        self.calibration = build_camera_calibration(
            image_points=image_points,
            pitch_points=pitch_points,
            image_width=self.reference_frame.shape[1],
            image_height=self.reference_frame.shape[0],
            camera_matrix=self.resolved_camera_matrix,
            dist_coeffs=self.calibration_dist_coeffs,
            pitch_pairs=self.pitch_pairs,
            refine_focal_from_homography=self.intrinsics is None,
        )
        self.attack_direction = infer_attack_direction_from_pitch_pairs(self.pitch_pairs)
        self.pipeline.set_calibration(self.calibration)
        if persist:
            self.storage.save_pitch_pairs(self.pitch_pairs, **self.cache_metadata)

    def use_cached_pitch_pairs(self) -> None:
        """Apply the compatible cached pitch pairs."""
        if not self.cached_pitch_pairs:
            raise RuntimeError("No cached pitch calibration is available.")
        self.set_pitch_pairs(list(self.cached_pitch_pairs), persist=False)

    def ensure_processed(self) -> FrameProcessingResult:
        """Run pose and projection exactly once for the active calibration."""
        self.prepare()
        if self.frame_result is not None:
            return self.frame_result
        if self.calibration is None:
            raise RuntimeError("Calibration must be resolved before processing frames.")
        if self.frame_window is None:
            raise RuntimeError("Frame window is unavailable.")

        self.frame_result = self.pipeline.process_frames(
            self.frame_window.frames,
            self.frame_index,
            fps=self.frame_window.source_fps,
        )

        return self.frame_result

    def compute_cluster_preview(
        self,
        special_roles: dict[str, int | None],
    ) -> UniformClusterResult:
        """Build the uniform-color clustering preview for the labeling stage."""
        result = self.ensure_processed()
        excluded = {
            player_index
            for player_index in special_roles.values()
            if player_index is not None
        }
        return classify_uniform_clusters(
            result.frame,
            result.players,
            excluded_player_indices=excluded,
        )

    def build_labels_from_ui(
        self,
        special_roles: dict[str, int | None],
        cluster_result: UniformClusterResult,
        attacking_cluster_id: int,
    ) -> list[str | None]:
        """Convert UI selections into workflow labels."""
        result = self.ensure_processed()
        return build_labels_from_clusters(
            result.players,
            cluster_result.cluster_by_player,
            attacking_cluster_id,
            goalkeeper_index=special_roles.get("goalkeeper"),
            referee_index=special_roles.get("referee"),
            invalid_player_indices=cluster_result.invalid_player_indices,
        )

    def set_labeling_context(
        self,
        special_roles: dict[str, int | None],
        cluster_result: UniformClusterResult,
        attacking_cluster_id: int,
    ) -> None:
        """Persist the manual labeling decisions made in the UI."""
        self.special_roles = dict(special_roles)
        self.cluster_result = cluster_result
        self.attacking_cluster_id = int(attacking_cluster_id)

    def build_team_profile_from_ui(self) -> TeamColorProfile:
        """Build a reusable colour profile from the completed UI session."""
        result = self.ensure_processed()
        if self.cluster_result is None or self.attacking_cluster_id is None:
            raise RuntimeError("Labeling context is unavailable.")
        profile = build_team_color_profile(
            result.frame,
            result.players,
            self.cluster_result,
            self.attacking_cluster_id,
            attack_direction=self.attack_direction,
            special_roles=self.special_roles,
        )
        self.team_profile = profile
        return profile

    def build_labels_from_profile(
        self,
        profile: TeamColorProfile,
    ) -> list[str | None]:
        """Label the current processed frame from a persisted colour profile."""
        result = self.ensure_processed()
        self.team_profile = profile
        self.attack_direction = int(profile.attack_direction)
        return build_labels_from_color_profile(
            result.frame,
            result.players,
            profile,
        )

    def load_team_profile(self) -> TeamColorProfile | None:
        """Load the cached reusable colour profile, if present."""
        profile = self.storage.load_team_profile(
            expected_frame_space=self.frame_space,
            expected_intrinsics_signature=self.cache_metadata.get(
                "intrinsics_signature"
            ),
        )
        self.team_profile = profile
        if profile is not None:
            self.attack_direction = int(profile.attack_direction)
        return profile

    def save_team_profile(
        self,
        profile: TeamColorProfile | None = None,
        *,
        source_id: str | None = None,
    ) -> TeamColorProfile:
        """Persist the reusable team-colour profile for future runs."""
        profile_to_save = profile or self.team_profile or self.build_team_profile_from_ui()
        self.storage.save_team_profile(
            profile_to_save,
            source_id=source_id,
            **self.cache_metadata,
        )
        self.team_profile = profile_to_save
        return profile_to_save

    def save_calibration_artifacts(self) -> list[str]:
        """Persist the stable calibration images tied to this storage key."""
        if self.debug_images is None:
            self.compute_outputs()
        assert self.debug_images is not None
        return self.storage.save_calibration_artifacts(self.debug_images)

    def set_labels(
        self,
        labels: list[str | None],
    ) -> None:
        """Accept labeling results for the current run."""
        self.ensure_processed()
        self.labels = list(labels)

    def compute_outputs(
        self,
        *,
        include_debug_artifacts: bool = True,
    ) -> None:
        """Compute the offside decision and all exported images."""
        result = self.ensure_processed()
        if self.labels is None:
            raise RuntimeError("Labels must be resolved before rendering outputs.")

        self.offside_decision = compute_offside_decision(
            result.players,
            self.labels,
            attack_direction=self.attack_direction,
        )
        self.render_players = _players_for_output_images(result.players, self.labels)
        self.annotated_frame = draw_frame(
            result.frame,
            self.render_players,
            self.calibration.homography,
            labels=self.labels,
            offside_decision=self.offside_decision,
            attack_direction=self.attack_direction,
        )
        self.birds_eye = draw_birds_eye(
            self.render_players,
            labels=self.labels,
            offside_decision=self.offside_decision,
            attack_direction=self.attack_direction,
        )
        if not include_debug_artifacts:
            self.debug_images = None
            return
        annotated_frame_clean = draw_frame(
            result.frame,
            self.render_players,
            self.calibration.homography,
            labels=self.labels,
            offside_decision=self.offside_decision,
            attack_direction=self.attack_direction,
            show_attacker_tags=False,
        )
        birds_eye_clean = draw_birds_eye(
            self.render_players,
            labels=self.labels,
            offside_decision=self.offside_decision,
            attack_direction=self.attack_direction,
            show_attacker_tags=False,
        )
        self.debug_images = render_projection_debug_artifacts(
            result.frame,
            self.render_players,
            self.calibration.homography,
            labels=self.labels,
            offside_decision=self.offside_decision,
            attack_direction=self.attack_direction,
            pitch_pairs=self.calibration.pitch_pairs,
        )
        cluster_debug_profile = self.team_profile
        if (
            cluster_debug_profile is None
            and self.cluster_result is not None
            and self.attacking_cluster_id is not None
        ):
            try:
                cluster_debug_profile = self.build_team_profile_from_ui()
            except Exception as exc:  # noqa: BLE001
                log.debug(
                    "No se pudo generar el perfil de equipos para el mapa debug: %s",
                    exc,
                )
        cluster_debug_snapshot = build_team_cluster_debug_snapshot(
            result.frame,
            result.players,
            cluster_result=self.cluster_result,
            team_profile=cluster_debug_profile,
            labels=self.labels,
            excluded_player_indices=[
                player_index
                for player_index in self.special_roles.values()
                if player_index is not None
            ],
            attacking_cluster_id=self.attacking_cluster_id,
        )
        if cluster_debug_snapshot is not None:
            self.debug_images["teams_cluster_map.png"] = draw_team_cluster_debug_map(
                cluster_debug_snapshot
            )
        if (
            self.apply_lens_correction
            and self.raw_reference_frame is not None
            and self.reference_frame is not None
        ):
            self.debug_images["undistort_comparison.png"] = _build_undistort_comparison_image(
                self.raw_reference_frame,
                self.reference_frame,
            )
        self.debug_images["annotated_frame_clean.png"] = annotated_frame_clean
        self.debug_images["birds_eye_clean.png"] = birds_eye_clean

    def save_outputs(self) -> None:
        """Persist the current session state and generated images."""
        self.ensure_processed()
        if self.pitch_pairs is None or self.labels is None:
            raise RuntimeError("Pitch pairs and labels must be resolved before saving outputs.")
        if self.annotated_frame is None or self.birds_eye is None or self.debug_images is None:
            self.compute_outputs()

        self.storage.save_pitch_pairs(self.pitch_pairs, **self.cache_metadata)
        self.storage.save_player_projections(self.frame_result.players)
        self.storage.save_team_labels(self.frame_result.players, self.labels)
        self.storage.save_offside_decision(self.offside_decision)
        if self.team_profile is not None:
            self.save_team_profile()
        self.storage.save_visualizations(self.annotated_frame, self.birds_eye)
        self.storage.save_debug_visualizations(self.debug_images)

    def finalize(self) -> None:
        """Compute and save the final outputs."""
        self.compute_outputs()
        self.save_outputs()


def _players_for_output_images(
    players,
    labels: list[str | None] | None,
):
    if labels is None:
        return list(players)
    return [
        player
        for player in players
        if player.index >= len(labels) or labels[player.index] != settings.OTHER_LABEL
    ]


def _build_undistort_comparison_image(
    raw_frame: np.ndarray,
    undistorted_frame: np.ndarray,
) -> np.ndarray:
    if raw_frame.shape != undistorted_frame.shape:
        undistorted_frame = cv2.resize(
            undistorted_frame,
            (raw_frame.shape[1], raw_frame.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    return np.hstack([raw_frame, undistorted_frame])
