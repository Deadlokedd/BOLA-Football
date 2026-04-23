"""Video helpers used by the offside workflow."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(slots=True)
class FrameWindow:
    """Small in-memory frame window centred on the target instant."""

    frames: list[np.ndarray]
    target_frame_index: int
    source_fps: float
    source_start_frame: int
    source_target_frame: int


class _VideoCaptureCache:
    """Keep cv2.VideoCapture handles alive between calls for the same file."""

    def __init__(self, *, idle_ttl_seconds: float) -> None:
        self._lock = threading.Lock()
        self._idle_ttl_seconds = float(idle_ttl_seconds)
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._metadata: dict[str, tuple[float, int]] = {}
        self._last_position: dict[str, int] = {}
        self._last_used: dict[str, float] = {}

    def metadata(self, video_path: str | Path, fallback_fps: float) -> tuple[float, int]:
        """Return cached (fps, total_frames) for the given source."""
        key = str(video_path)
        with self._lock:
            if key in self._metadata:
                return self._metadata[key]
        capture = self._acquire(video_path)
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            self._release(video_path, position=int(capture.get(cv2.CAP_PROP_POS_FRAMES)))
        resolved_fps = fps if fps > 1e-6 else float(fallback_fps)
        if resolved_fps <= 1e-6:
            raise RuntimeError(f"Could not determine a valid FPS for {video_path}")
        with self._lock:
            self._metadata[key] = (resolved_fps, total_frames)
        return resolved_fps, total_frames

    def read_window(
        self,
        video_path: str | Path,
        start_frame: int,
        num_frames: int,
    ) -> list[np.ndarray]:
        """Read ``num_frames`` consecutive frames starting at ``start_frame``."""
        capture = self._acquire(video_path)
        key = str(video_path)
        try:
            with self._lock:
                last_position = self._last_position.get(key)
            if last_position != start_frame:
                capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frames: list[np.ndarray] = []
            for offset in range(num_frames):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"Could not read frame {start_frame + offset} from {video_path}"
                    )
                frames.append(frame)
            next_position = start_frame + num_frames
        finally:
            self._release(video_path, position=next_position if frames else None)
        return frames

    def read_single_frame(
        self,
        video_path: str | Path,
        frame_index: int,
    ) -> np.ndarray:
        """Read a single frame by 0-based index."""
        frames = self.read_window(video_path, frame_index, 1)
        return frames[0]

    def invalidate(self, video_path: str | Path) -> None:
        key = str(video_path)
        with self._lock:
            capture = self._captures.pop(key, None)
            self._metadata.pop(key, None)
            self._last_position.pop(key, None)
            self._last_used.pop(key, None)
        if capture is not None:
            capture.release()

    def _acquire(self, video_path: str | Path) -> cv2.VideoCapture:
        key = str(video_path)
        with self._lock:
            capture = self._captures.get(key)
            if capture is not None and capture.isOpened():
                return capture
            if capture is not None:
                capture.release()
                self._captures.pop(key, None)
                self._last_position.pop(key, None)
        new_capture = cv2.VideoCapture(key)
        if not new_capture.isOpened():
            new_capture.release()
            raise RuntimeError(f"Could not open source video {video_path}")
        with self._lock:
            self._captures[key] = new_capture
        return new_capture

    def _release(
        self,
        video_path: str | Path,
        *,
        position: int | None,
    ) -> None:
        key = str(video_path)
        now = time.monotonic()
        with self._lock:
            if position is not None:
                self._last_position[key] = int(position)
            self._last_used[key] = now
            to_evict: list[str] = []
            for other_key, last_used in self._last_used.items():
                if other_key == key:
                    continue
                if now - last_used > self._idle_ttl_seconds:
                    to_evict.append(other_key)
            evicted = [self._captures.pop(other, None) for other in to_evict]
            for other in to_evict:
                self._metadata.pop(other, None)
                self._last_position.pop(other, None)
                self._last_used.pop(other, None)
        for capture in evicted:
            if capture is not None:
                capture.release()


_VIDEO_CAPTURE_CACHE = _VideoCaptureCache(
    idle_ttl_seconds=float(os.getenv("VISION_VIDEO_CAPTURE_TTL_SECONDS", "120")),
)


class _FrameWindowCache:
    """LRU cache of processed frame windows keyed by (path, target, processor)."""

    def __init__(self, capacity: int) -> None:
        self._capacity = max(1, int(capacity))
        self._lock = threading.Lock()
        self._entries: "OrderedDict[tuple[str, int, str], FrameWindow]" = OrderedDict()

    def get(self, key: tuple[str, int, str]) -> FrameWindow | None:
        with self._lock:
            window = self._entries.get(key)
            if window is None:
                return None
            self._entries.move_to_end(key)
            return window

    def put(self, key: tuple[str, int, str], window: FrameWindow) -> None:
        with self._lock:
            self._entries[key] = window
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def invalidate_path(self, video_path: str) -> None:
        with self._lock:
            stale_keys = [key for key in self._entries if key[0] == video_path]
            for key in stale_keys:
                self._entries.pop(key, None)


_FRAME_WINDOW_CACHE = _FrameWindowCache(
    capacity=int(os.getenv("VISION_FRAME_WINDOW_CACHE_SIZE", "8")),
)


def read_frame_window(
    video_path: str | Path,
    target_sec: float,
    window_size: int,
    fps: float,
    frame_processor: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    processor_key: str | None = None,
) -> FrameWindow:
    """Read the exact causal frame window required by pose lifting."""
    if window_size < 1:
        raise ValueError(f"window_size must be positive, got {window_size!r}.")

    source_fps, total_frames = _VIDEO_CAPTURE_CACHE.metadata(video_path, fallback_fps=fps)
    target_frame = int(round(float(target_sec) * source_fps))
    if total_frames > 0:
        target_frame = max(0, min(total_frames - 1, target_frame))

    past_context = window_size - 1
    start_frame = max(0, target_frame - past_context)
    num_frames = target_frame - start_frame + 1
    frame_index = target_frame - start_frame

    cache_key: tuple[str, int, str] = (
        str(video_path),
        target_frame,
        processor_key or ("id" if frame_processor is None else "proc"),
    )
    cached = _FRAME_WINDOW_CACHE.get(cache_key)
    if cached is not None and len(cached.frames) == num_frames:
        return FrameWindow(
            frames=[frame.copy() for frame in cached.frames],
            target_frame_index=cached.target_frame_index,
            source_fps=cached.source_fps,
            source_start_frame=cached.source_start_frame,
            source_target_frame=cached.source_target_frame,
        )

    log.info(
        "Reading %d-frame pose-lift window around %.3fs directly from source (fps=%.3f, target index=%d)",
        num_frames,
        target_sec,
        source_fps,
        frame_index,
    )
    raw_frames = _VIDEO_CAPTURE_CACHE.read_window(video_path, start_frame, num_frames)
    if frame_processor is not None:
        raw_frames = [frame_processor(frame) for frame in raw_frames]

    window = FrameWindow(
        frames=raw_frames,
        target_frame_index=frame_index,
        source_fps=source_fps,
        source_start_frame=start_frame,
        source_target_frame=target_frame,
    )
    _FRAME_WINDOW_CACHE.put(
        cache_key,
        FrameWindow(
            frames=[frame.copy() for frame in window.frames],
            target_frame_index=window.target_frame_index,
            source_fps=window.source_fps,
            source_start_frame=window.source_start_frame,
            source_target_frame=window.source_target_frame,
        ),
    )
    return window


def read_frame_by_index(
    video_path: str | Path,
    frame_index: int,
    frame_processor: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Read a single frame by 0-based index."""
    frame = _VIDEO_CAPTURE_CACHE.read_single_frame(video_path, frame_index)
    if frame_processor is not None:
        frame = frame_processor(frame)
    return frame


def invalidate_video_cache(video_path: str | Path) -> None:
    """Release any cached state for ``video_path`` (capture + frame windows)."""
    _VIDEO_CAPTURE_CACHE.invalidate(video_path)
    _FRAME_WINDOW_CACHE.invalidate_path(str(video_path))
