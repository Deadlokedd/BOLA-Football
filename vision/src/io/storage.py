"""Persistence helpers for reusable inputs and generated outputs."""

from __future__ import annotations

import json
import shutil
from hashlib import sha1
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from ..domain.models import OffsideDecision, PitchPair, PlayerProjection, TeamColorProfile
from . import paths


CALIBRATION_ARTIFACT_NAMES = (
    "homography_plane.png",
    "teams_cluster.png",
)


class ProjectStorage:
    """Repository-like helper around project inputs and outputs."""

    def __init__(
        self,
        video_file: str,
        target_sec: float,
        storage_key: str | None = None,
    ) -> None:
        self.preload_dir = paths.PRELOAD_DIR
        self.visualizations_dir = paths.RESULTS_IMAGES_DIR
        self.debug_visualizations_dir = paths.RESULTS_IMAGES_DIR
        self.results_json_dir = paths.RESULTS_JSON_DIR
        preload_suffix = (
            _build_storage_suffix(storage_key)
            if storage_key is not None
            else _build_preload_suffix(video_file, target_sec)
        )
        self.pitch_pairs_path = self.preload_dir / f"pitch_pairs_{preload_suffix}.json"
        self.team_profile_path = self.preload_dir / f"team_profile_{preload_suffix}.json"
        self.calibration_artifacts_dir = (
            self.preload_dir / f"calibration_artifacts_{preload_suffix}"
        )

    def prepare_output_dirs(self) -> None:
        """Reset generated outputs while preserving reusable preload data."""
        _reset_directory(self.visualizations_dir)
        self.preload_dir.mkdir(parents=True, exist_ok=True)
        _reset_directory(self.results_json_dir)

    def video_path(self, filename: str) -> Path:
        """Return the path to a raw input video."""
        return paths.VIDEOS_DIR / filename

    def load_pitch_pairs(
        self,
        expected_frame_space: str | None = None,
        expected_intrinsics_signature: str | None = None,
    ) -> list[PitchPair] | None:
        """Load cached pitch calibration pairs if available."""
        if not self.pitch_pairs_path.exists():
            return None
        data = _load_json(self.pitch_pairs_path)
        payload = _load_cached_sequence(
            data,
            sequence_key="pitch_pairs",
            expected_frame_space=expected_frame_space,
            expected_intrinsics_signature=expected_intrinsics_signature,
        )
        if payload is None:
            return None
        return [PitchPair.from_dict(item) for item in payload]

    def save_pitch_pairs(
        self,
        pitch_pairs: Sequence[PitchPair],
        *,
        frame_space: str = "raw",
        intrinsics_signature: str | None = None,
        intrinsics_source: str | None = None,
    ) -> None:
        """Persist pitch calibration pairs for future runs."""
        payload = {
            "frame_space": frame_space,
            "intrinsics_signature": intrinsics_signature,
            "intrinsics_source": intrinsics_source,
            "pitch_pairs": [pair.to_dict() for pair in pitch_pairs],
        }
        _save_json(payload, self.pitch_pairs_path)

    def load_team_profile(
        self,
        expected_frame_space: str | None = None,
        expected_intrinsics_signature: str | None = None,
    ) -> TeamColorProfile | None:
        """Load a persisted automatic team-colour profile if compatible."""
        if not self.team_profile_path.exists():
            return None
        data = _load_json(self.team_profile_path)
        if not isinstance(data, dict):
            return None
        frame_space = data.get("frame_space", "raw")
        intrinsics_signature = data.get("intrinsics_signature")
        if expected_frame_space is not None and frame_space != expected_frame_space:
            return None
        if expected_intrinsics_signature != intrinsics_signature:
            return None
        payload = data.get("team_profile")
        if not isinstance(payload, dict):
            return None
        return TeamColorProfile.from_dict(payload)

    def save_team_profile(
        self,
        profile: TeamColorProfile,
        *,
        frame_space: str = "raw",
        intrinsics_signature: str | None = None,
        intrinsics_source: str | None = None,
        source_id: str | None = None,
    ) -> None:
        """Persist the reusable team-colour profile for future frames."""
        payload = {
            "frame_space": frame_space,
            "intrinsics_signature": intrinsics_signature,
            "intrinsics_source": intrinsics_source,
            "source_id": source_id,
            "team_profile": profile.to_dict(),
        }
        _save_json(payload, self.team_profile_path)

    def save_visualizations(
        self,
        annotated_frame: np.ndarray,
        birds_eye: np.ndarray,
    ) -> None:
        """Save generated images."""
        _save_image(self.visualizations_dir / "annotated_frame.png", annotated_frame)
        _save_image(self.visualizations_dir / "birds_eye.png", birds_eye)

    def save_debug_visualizations(self, images: dict[str, np.ndarray]) -> None:
        """Save auxiliary debug images under the debug output directory."""
        for relative_path, image in images.items():
            _save_image(self.debug_visualizations_dir / relative_path, image)

    def save_calibration_artifacts(
        self,
        images: Mapping[str, np.ndarray],
    ) -> list[str]:
        """Persist stable calibration artifacts for a reusable source."""
        self.calibration_artifacts_dir.mkdir(parents=True, exist_ok=True)
        saved_artifacts: list[str] = []
        for artifact_name in CALIBRATION_ARTIFACT_NAMES:
            artifact_path = self.calibration_artifacts_dir / artifact_name
            image = images.get(artifact_name)
            if image is None:
                artifact_path.unlink(missing_ok=True)
                continue
            _save_image(artifact_path, image)
            saved_artifacts.append(artifact_name)
        return saved_artifacts

    def load_calibration_artifacts(
        self,
        artifact_names: Sequence[str] | None = None,
    ) -> dict[str, bytes]:
        """Load persisted calibration artifacts for the current storage key."""
        names = tuple(artifact_names) if artifact_names is not None else CALIBRATION_ARTIFACT_NAMES
        artifacts: dict[str, bytes] = {}
        for artifact_name in names:
            artifact_path = self.calibration_artifacts_dir / artifact_name
            if artifact_path.exists():
                artifacts[artifact_name] = artifact_path.read_bytes()
        return artifacts

    def clear_reusable_calibration(self) -> None:
        """Delete persisted calibration inputs and artifacts for this storage key."""
        self.pitch_pairs_path.unlink(missing_ok=True)
        self.team_profile_path.unlink(missing_ok=True)
        if self.calibration_artifacts_dir.exists():
            shutil.rmtree(self.calibration_artifacts_dir, ignore_errors=True)

    def save_player_projections(
        self,
        players: Sequence[PlayerProjection],
    ) -> None:
        """Save projected player data for inspection."""
        _save_json(
            [_to_json_compatible(player) for player in players],
            self.results_json_dir / "player_projection.json",
        )

    def save_offside_decision(self, decision: OffsideDecision | None) -> None:
        """Save the offside decision output."""
        _save_json(
            _to_json_compatible(decision),
            self.results_json_dir / "offside_decision.json",
        )

    def save_team_labels(
        self,
        players: Sequence[PlayerProjection],
        labels: Sequence[str | None],
    ) -> None:
        """Save per-player team labels as a JSON result."""
        payload = [
            {"player_index": player.index, "label": label}
            for player, label in zip(players, labels, strict=False)
        ]
        _save_json(payload, self.results_json_dir / "team_labels.json")


def _reset_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _build_preload_suffix(video_file: str, target_sec: float) -> str:
    video_stem = Path(video_file).stem
    target_token = str(target_sec).replace(".", "_")
    return f"{video_stem}_t{target_token}s"


def _build_storage_suffix(storage_key: str) -> str:
    normalized = storage_key.strip()
    digest = sha1(normalized.encode("utf-8")).hexdigest()[:12]
    safe = "".join(
        character if character.isalnum() else "_"
        for character in normalized
    ).strip("_")
    safe = safe[:48] or "source"
    return f"{safe}_{digest}"


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def _save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_cached_sequence(
    data: Any,
    *,
    sequence_key: str,
    expected_frame_space: str | None,
    expected_intrinsics_signature: str | None,
) -> list[Any] | None:
    if isinstance(data, dict):
        frame_space = data.get("frame_space", "raw")
        intrinsics_signature = data.get("intrinsics_signature")
        if expected_frame_space is not None and frame_space != expected_frame_space:
            return None
        if expected_intrinsics_signature != intrinsics_signature:
            return None
        payload = data.get(sequence_key, [])
        return list(payload)

    if expected_frame_space not in (None, "raw"):
        return None
    if expected_intrinsics_signature is not None:
        return None
    return list(data)


def _to_json_compatible(value: Any) -> Any:
    if is_dataclass(value):
        return {
            field.name: _to_json_compatible(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {key: _to_json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(item) for item in value]
    return value
