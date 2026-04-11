"""Uniform-color clustering for projected football players."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..domain import settings
from ..domain.models import PlayerProjection

log = logging.getLogger(__name__)

Box = tuple[int, int, int, int]


@dataclass(slots=True)
class UniformColorSample:
    """Color descriptor extracted from one projected player."""

    player_index: int
    box: Box
    crop_box: Box
    body_box: Box
    body_rect_sr: Box
    color_ab: np.ndarray
    feature: np.ndarray
    mean_rgb: tuple[int, int, int]
    sr_used: str
    foreground_method: str
    body_method: str
    color_mode: str
    cluster_id: int | None = None


@dataclass(slots=True)
class UniformClusterResult:
    """Final automatic split of field players into two color clusters."""

    samples: list[UniformColorSample]
    invalid_player_indices: list[int]
    cluster_by_player: dict[int, int]
    centers: np.ndarray


@dataclass(slots=True)
class UniformCropBoxes:
    """Debug boxes produced by the uniform-color classifier."""

    crop_box: Box
    body_box: Box


def extract_uniform_crop_boxes(
    frame_bgr: np.ndarray,
    players: Sequence[PlayerProjection],
) -> dict[int, UniformCropBoxes]:
    """Extract full and torso+shorts crop boxes used by the classifier."""
    sr_engine, sr_backend = load_superres_engine()
    crop_boxes: dict[int, UniformCropBoxes] = {}
    for player in players:
        sample = extract_uniform_sample(
            frame_bgr,
            player,
            sr_engine=sr_engine,
            sr_backend=sr_backend,
        )
        if sample is not None:
            crop_boxes[player.index] = UniformCropBoxes(
                crop_box=sample.crop_box,
                body_box=sample.body_box,
            )
    return crop_boxes


def extract_uniform_body_boxes(
    frame_bgr: np.ndarray,
    players: Sequence[PlayerProjection],
) -> dict[int, Box]:
    """Extract the torso+shorts boxes used by the uniform classifier."""
    crop_boxes = extract_uniform_crop_boxes(frame_bgr, players)
    return {
        player_index: boxes.body_box
        for player_index, boxes in crop_boxes.items()
    }


def classify_uniform_clusters(
    frame_bgr: np.ndarray,
    players: Sequence[PlayerProjection],
    excluded_player_indices: set[int] | None = None,
) -> UniformClusterResult:
    """Cluster field players by uniform color using their MMPose bboxes."""
    excluded = excluded_player_indices or set()
    sr_engine, sr_backend = load_superres_engine()
    samples: list[UniformColorSample] = []
    invalid_player_indices: list[int] = []

    for player in players:
        if player.index in excluded:
            continue
        sample = extract_uniform_sample(
            frame_bgr,
            player,
            sr_engine=sr_engine,
            sr_backend=sr_backend,
        )
        if sample is None:
            invalid_player_indices.append(player.index)
            continue
        samples.append(sample)

    if len(samples) < 2:
        raise ValueError(
            "At least two field players with valid uniform color are required "
            "for automatic team classification."
        )

    cluster_by_player, centers = cluster_samples(samples)
    return UniformClusterResult(
        samples=samples,
        invalid_player_indices=invalid_player_indices,
        cluster_by_player=cluster_by_player,
        centers=centers,
    )


def extract_uniform_sample(
    frame_bgr: np.ndarray,
    player: PlayerProjection,
    *,
    sr_engine=None,
    sr_backend: str = "lanczos",
) -> UniformColorSample | None:
    """Extract the torso+shorts color descriptor for one player."""
    image_h, image_w = frame_bgr.shape[:2]
    box = clip_box(player.bbox, image_h, image_w)
    crop_box = expand_box(box, image_h, image_w)
    x0, y0, x1, y1 = crop_box
    crop_bgr = frame_bgr[y0:y1, x0:x1].copy()
    if crop_bgr.size == 0:
        return None

    crop_sr_bgr, sr_used = apply_superres(crop_bgr, sr_engine, sr_backend)
    fg_mask_sr, foreground_method = grabcut_mask(crop_sr_bgr)
    body_rect_sr, _fg_mask_sr, body_mask_sr, body_method = extract_body_mask(
        crop_sr_bgr,
        fg_mask_sr,
    )
    color_payload = color_feature(crop_sr_bgr, body_mask_sr)
    if color_payload is None:
        return None

    color_ab, feature, mean_rgb, color_mode = color_payload
    scale_x = crop_sr_bgr.shape[1] / max(crop_bgr.shape[1], 1)
    scale_y = crop_sr_bgr.shape[0] / max(crop_bgr.shape[0], 1)
    body_box = clip_box(
        (
            x0 + body_rect_sr[0] / scale_x,
            y0 + body_rect_sr[1] / scale_y,
            x0 + body_rect_sr[2] / scale_x,
            y0 + body_rect_sr[3] / scale_y,
        ),
        image_h,
        image_w,
    )

    return UniformColorSample(
        player_index=player.index,
        box=box,
        crop_box=crop_box,
        body_box=body_box,
        body_rect_sr=body_rect_sr,
        color_ab=color_ab,
        feature=feature,
        mean_rgb=mean_rgb,
        sr_used=sr_used,
        foreground_method=foreground_method,
        body_method=body_method,
        color_mode=color_mode,
    )


def build_labels_from_clusters(
    players: Sequence[PlayerProjection],
    cluster_by_player: dict[int, int],
    attacking_cluster_id: int,
    *,
    goalkeeper_index: int | None = None,
    referee_index: int | None = None,
    invalid_player_indices: Sequence[int] = (),
) -> list[str | None]:
    """Map color clusters and selected special roles to workflow labels."""
    labels: list[str | None] = [settings.OTHER_LABEL] * len(players)
    invalid = set(invalid_player_indices)

    for player in players:
        if player.index in invalid:
            labels[player.index] = settings.OTHER_LABEL
            continue
        cluster_id = cluster_by_player.get(player.index)
        if cluster_id is None:
            labels[player.index] = settings.OTHER_LABEL
            continue
        labels[player.index] = (
            settings.ATTACKING_TEAM_LABEL
            if cluster_id == attacking_cluster_id
            else settings.DEFENDING_TEAM_LABEL
        )

    if goalkeeper_index is not None and 0 <= goalkeeper_index < len(labels):
        labels[goalkeeper_index] = settings.DEFENDING_TEAM_LABEL
    if referee_index is not None and 0 <= referee_index < len(labels):
        labels[referee_index] = settings.REFEREE_LABEL

    return labels


def cluster_samples(
    samples: Sequence[UniformColorSample],
) -> tuple[dict[int, int], np.ndarray]:
    """Run two-cluster k-means over Lab a*b* uniform colors."""
    if len(samples) < 2:
        raise ValueError("At least two samples are required for color clustering.")

    data = np.array([sample.color_ab for sample in samples], dtype=np.float32)
    cv2.setRNGSeed(settings.UNIFORM_KMEANS_SEED)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        settings.UNIFORM_KMEANS_MAX_ITER,
        settings.UNIFORM_KMEANS_EPS,
    )
    _compactness, raw_labels, centers = cv2.kmeans(
        data,
        2,
        None,
        criteria,
        settings.UNIFORM_KMEANS_ATTEMPTS,
        cv2.KMEANS_PP_CENTERS,
    )

    labels = raw_labels.reshape(-1).astype(np.int32)
    counts = np.bincount(labels, minlength=2)
    if counts[1] > counts[0]:
        labels = 1 - labels
        centers = centers[::-1].copy()

    cluster_by_player: dict[int, int] = {}
    for sample, cluster_id in zip(samples, labels):
        sample.cluster_id = int(cluster_id)
        cluster_by_player[sample.player_index] = int(cluster_id)

    return cluster_by_player, centers.astype(np.float32)


def load_superres_engine():
    """Load an optional OpenCV DNN super-resolution engine."""
    mode = settings.UNIFORM_SR_MODE.lower()
    if mode == "lanczos":
        return None, "lanczos"

    if not hasattr(cv2, "dnn_superres"):
        log.info("cv2.dnn_superres unavailable. Uniform crops will use Lanczos SR.")
        return None, "lanczos"

    model_path = Path(settings.UNIFORM_SR_MODEL_PATH)
    if mode in {"auto", "dnn"} and model_path.exists():
        try:
            sr_engine = cv2.dnn_superres.DnnSuperResImpl_create()
            sr_engine.readModel(str(model_path))
            sr_engine.setModel(settings.UNIFORM_SR_MODEL_NAME, settings.UNIFORM_SR_SCALE)
            return sr_engine, "dnn"
        except cv2.error as exc:
            log.warning("Could not load super-resolution model %s: %s", model_path, exc)
            return None, "lanczos"

    if mode == "dnn":
        log.warning("Configured super-resolution model not found at %s", model_path)
    return None, "lanczos"


def apply_superres(
    crop_bgr: np.ndarray,
    sr_engine,
    sr_backend: str,
) -> tuple[np.ndarray, str]:
    """Upscale small crops with DNN SR when available, else Lanczos."""
    height, width = crop_bgr.shape[:2]
    if min(height, width) <= 0:
        return crop_bgr.copy(), "none"
    if height >= settings.UNIFORM_SR_TRIGGER_HEIGHT:
        return crop_bgr.copy(), "none"
    if sr_backend == "dnn" and sr_engine is not None:
        try:
            return sr_engine.upsample(crop_bgr), "dnn"
        except cv2.error:
            pass

    return (
        cv2.resize(
            crop_bgr,
            (
                width * settings.UNIFORM_SR_SCALE,
                height * settings.UNIFORM_SR_SCALE,
            ),
            interpolation=cv2.INTER_LANCZOS4,
        ),
        "lanczos",
    )


def grabcut_mask(crop_bgr: np.ndarray) -> tuple[np.ndarray, str]:
    """Build an approximate foreground mask for the player crop."""
    height, width = crop_bgr.shape[:2]
    if height < 20 or width < 12:
        return np.full((height, width), 255, dtype=np.uint8), "rect"

    margin_x = max(2, int(width * settings.UNIFORM_GRABCUT_MARGIN_X_FRAC))
    margin_y = max(2, int(height * settings.UNIFORM_GRABCUT_MARGIN_Y_FRAC))
    rect = (
        margin_x,
        margin_y,
        max(1, width - 2 * margin_x),
        max(1, height - 2 * margin_y),
    )

    mask = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)
    bgd = np.zeros((1, 65), dtype=np.float64)
    fgd = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(
            crop_bgr,
            mask,
            rect,
            bgd,
            fgd,
            settings.UNIFORM_GRABCUT_ITERATIONS,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        return np.full((height, width), 255, dtype=np.uint8), "rect"

    return (
        np.where(
            (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
            255,
            0,
        ).astype(np.uint8),
        "grabcut",
    )


def extract_body_mask(
    crop_sr_bgr: np.ndarray,
    foreground_mask: np.ndarray,
) -> tuple[Box, np.ndarray, np.ndarray, str]:
    """Return foreground-limited torso+shorts mask with rectangular fallback."""
    body_rect = body_rect_for_crop(crop_sr_bgr.shape[:2])
    body_rect_mask = rect_to_mask(crop_sr_bgr.shape[:2], body_rect)
    clean_foreground = clean_mask(foreground_mask, body_rect)
    body_mask = cv2.bitwise_and(clean_foreground, body_rect_mask)
    method = "grabcut"

    if int(np.sum(body_mask > 0)) < settings.UNIFORM_BODY_MIN_PIXELS:
        body_mask = body_rect_mask
        method = "rect"

    return body_rect, clean_foreground, body_mask, method


def color_feature(
    crop_sr_bgr: np.ndarray,
    region_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], str] | None:
    """Compute compact Lab/HSV color features for a masked region."""
    pixels_bgr = crop_sr_bgr[region_mask > 0]
    if len(pixels_bgr) < settings.UNIFORM_COLOR_MIN_PIXELS:
        return None

    lab = cv2.cvtColor(crop_sr_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    hsv = cv2.cvtColor(crop_sr_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    pixels_lab = lab[region_mask > 0]
    pixels_hsv = hsv[region_mask > 0]

    saturation = pixels_hsv[:, 1]
    value = pixels_hsv[:, 2]
    sat_threshold = max(
        settings.UNIFORM_CHROMA_MIN_SATURATION,
        float(np.percentile(saturation, settings.UNIFORM_CHROMA_PERCENTILE)),
    )
    chroma_mask = (saturation >= sat_threshold) & (
        value >= settings.UNIFORM_CHROMA_MIN_VALUE
    )
    color_mode = "all"
    if int(np.sum(chroma_mask)) >= settings.UNIFORM_COLOR_MIN_PIXELS:
        pixels_lab = pixels_lab[chroma_mask]
        pixels_hsv = pixels_hsv[chroma_mask]
        color_mode = "chromatic"

    mean_lab = pixels_lab.mean(axis=0)
    mean_hsv = pixels_hsv.mean(axis=0)
    mean_rgb_arr = cv2.cvtColor(
        np.uint8([[pixels_bgr.mean(axis=0)]]),
        cv2.COLOR_BGR2RGB,
    )[0, 0]
    hue = pixels_hsv[:, 0] * (2.0 * np.pi / 180.0)

    color_ab = np.array([mean_lab[1], mean_lab[2]], dtype=np.float32)
    feature = np.array(
        [
            mean_lab[1],
            mean_lab[2],
            np.sin(hue).mean(),
            np.cos(hue).mean(),
            mean_hsv[1] / 255.0,
            mean_hsv[2] / 255.0,
        ],
        dtype=np.float32,
    )
    mean_rgb = tuple(int(value) for value in mean_rgb_arr.tolist())
    return color_ab, feature, mean_rgb, color_mode


def body_rect_for_crop(shape_hw: tuple[int, int]) -> Box:
    """ROI covering jersey plus shorts down to the knees."""
    height, width = shape_hw
    return (
        int(width * settings.UNIFORM_BODY_X_FRAC[0]),
        int(height * settings.UNIFORM_BODY_Y_FRAC[0]),
        int(width * settings.UNIFORM_BODY_X_FRAC[1]),
        int(height * settings.UNIFORM_BODY_Y_FRAC[1]),
    )


def clean_mask(mask: np.ndarray, prefer_rect: Box) -> np.ndarray:
    """Remove mask noise and keep the component crossing the body ROI."""
    kernel_small = np.ones((3, 3), np.uint8)
    kernel_big = np.ones((5, 5), np.uint8)
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_big)
    prefer = rect_to_mask(mask.shape, prefer_rect)
    return component_intersecting(clean, prefer)


def component_intersecting(mask: np.ndarray, prefer_mask: np.ndarray) -> np.ndarray:
    """Keep the largest connected component intersecting a preferred mask."""
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )
    if count <= 1:
        return mask

    best_index = -1
    best_area = -1
    for index in range(1, count):
        component = labels == index
        if not np.any(prefer_mask[component] > 0):
            continue
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            best_index = index

    if best_index == -1:
        return largest_component(mask)
    return np.where(labels == best_index, 255, 0).astype(np.uint8)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component of a binary mask."""
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )
    if count <= 1:
        return mask
    best_index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best_index, 255, 0).astype(np.uint8)


def rect_to_mask(shape_hw: tuple[int, int], rect: Box) -> np.ndarray:
    """Create a binary mask from an x0,y0,x1,y1 rectangle."""
    height, width = shape_hw
    x0, y0, x1, y1 = rect
    x0, y0, x1, y1 = clip_box((x0, y0, x1, y1), height, width)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return mask


def expand_box(
    box: Sequence[float],
    image_h: int,
    image_w: int,
    *,
    margin: float | None = None,
    min_side: int | None = None,
) -> Box:
    """Expand a bbox around its center and clip it to image bounds."""
    x0, y0, x1, y1 = box
    box_width = float(x1 - x0)
    box_height = float(y1 - y0)
    margin = settings.UNIFORM_BBOX_MARGIN if margin is None else margin
    min_side = settings.UNIFORM_BBOX_MIN_SIDE if min_side is None else min_side
    target_w = max(box_width * (1.0 + 2.0 * margin), float(min_side))
    target_h = max(box_height * (1.0 + 2.0 * margin), float(min_side))
    center_x = (float(x0) + float(x1)) / 2.0
    center_y = (float(y0) + float(y1)) / 2.0
    return clip_box(
        (
            center_x - target_w / 2.0,
            center_y - target_h / 2.0,
            center_x + target_w / 2.0,
            center_y + target_h / 2.0,
        ),
        image_h,
        image_w,
    )


def clip_box(box: Sequence[float], image_h: int, image_w: int) -> Box:
    """Clip an x0,y0,x1,y1 bbox to valid image bounds."""
    x0, y0, x1, y1 = box
    x0_i = max(0, min(int(round(float(x0))), image_w - 1))
    y0_i = max(0, min(int(round(float(y0))), image_h - 1))
    x1_i = max(x0_i + 1, min(int(round(float(x1))), image_w))
    y1_i = max(y0_i + 1, min(int(round(float(y1))), image_h))
    return x0_i, y0_i, x1_i, y1_i
