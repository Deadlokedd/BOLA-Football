"""Shared helpers for validating and resolving web video assets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
WEB_ROOT = Path(__file__).resolve().parent
WEB_ASSETS_ROOT = WEB_ROOT / "Web" / "assets"
VIDEOS_ROOT = (WEB_ASSETS_ROOT / "videos").resolve()
_CAMERA_ID_PATTERN = re.compile(r"[^a-z0-9_-]+")


class InvalidVideoAsset(ValueError):
    """Raised when an asset path or upload identifier is invalid."""


@dataclass(frozen=True, slots=True)
class ResolvedVideoAsset:
    asset_path: str
    absolute_path: Path


def sanitize_camera_id(camera_id: str) -> str:
    normalized = _CAMERA_ID_PATTERN.sub("-", camera_id.strip().lower()).strip("-_")
    if not normalized:
        raise InvalidVideoAsset("camera_id invalido")
    return normalized


def build_upload_destination(camera_id: str, filename: str) -> ResolvedVideoAsset:
    asset_path = f"videos/{camera_id}/{filename}"
    absolute_path = _resolve_relative_video_path(asset_path)
    absolute_path.parent.mkdir(parents=True, exist_ok=True)
    return ResolvedVideoAsset(asset_path=asset_path, absolute_path=absolute_path)


def resolve_video_request(
    *,
    asset_path: str | None = None,
    video_path: str | None = None,
) -> ResolvedVideoAsset:
    if asset_path:
        normalized_asset_path = normalize_asset_path(asset_path)
        absolute_path = _resolve_relative_video_path(normalized_asset_path)
        if not absolute_path.is_file():
            raise FileNotFoundError(normalized_asset_path)
        return ResolvedVideoAsset(
            asset_path=normalized_asset_path,
            absolute_path=absolute_path,
        )

    if video_path:
        absolute_path = Path(video_path).expanduser().resolve()
        if not absolute_path.is_file():
            raise FileNotFoundError(str(absolute_path))
        try:
            relative_asset = absolute_path.relative_to(VIDEOS_ROOT).as_posix()
        except ValueError as exc:
            raise InvalidVideoAsset(
                "video_path debe apuntar a un asset dentro de web/Web/assets/videos"
            ) from exc
        normalized_asset_path = normalize_asset_path(f"videos/{relative_asset}")
        return ResolvedVideoAsset(
            asset_path=normalized_asset_path,
            absolute_path=absolute_path,
        )

    raise InvalidVideoAsset("Debes indicar asset_path o video_path")


def normalize_asset_path(asset_path: str) -> str:
    raw = asset_path.strip()
    if not raw:
        raise InvalidVideoAsset("asset_path vacio")

    path = PurePosixPath(raw.lstrip("/"))
    if any(part in {"..", ".", ""} for part in path.parts):
        raise InvalidVideoAsset("asset_path invalido")
    if path.parts[0] != "videos":
        path = PurePosixPath("videos") / path
    if len(path.parts) < 3:
        raise InvalidVideoAsset("asset_path debe incluir categoria y archivo")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise InvalidVideoAsset("asset_path debe apuntar a un video soportado")
    return path.as_posix()


def _resolve_relative_video_path(asset_path: str) -> Path:
    resolved_path = (WEB_ASSETS_ROOT / asset_path).resolve()
    try:
        resolved_path.relative_to(VIDEOS_ROOT)
    except ValueError as exc:
        raise InvalidVideoAsset("asset_path sale del directorio de videos") from exc
    return resolved_path
