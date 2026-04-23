from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


log = logging.getLogger(__name__)


@dataclass(slots=True)
class BufferSegment:
    """One chunk of the rolling live buffer."""

    raw_path: Path
    started_at: float
    started_monotonic: float
    ended_at: float = 0.0
    duration_seconds: float = 0.0
    frame_count: int = 0
    fps: float = 0.0
    ready_path: Path | None = None
    state: str = "recording"
    discarded: bool = False

    def effective_duration_seconds(self) -> float:
        if self.state == "recording":
            if self.fps > 0 and self.frame_count > 0:
                return max(0.0, self.frame_count / self.fps)
            return max(0.0, time.monotonic() - self.started_monotonic)
        if self.fps > 0 and self.frame_count > 0:
            return max(0.0, self.frame_count / self.fps)
        return max(0.0, float(self.duration_seconds))


class RollingLiveBuffer:
    """Keep a rolling cache of the live feed and export a clip only on demand."""

    def __init__(self, project_root: Path) -> None:
        self.enabled = os.getenv("LIVE_BUFFER_ENABLED", "1") != "0"
        self.window_seconds = max(
            10, int(float(os.getenv("LIVE_BUFFER_WINDOW_SECONDS", "120")))
        )
        self.segment_seconds = max(
            2, int(float(os.getenv("LIVE_BUFFER_SEGMENT_SECONDS", "5")))
        )
        self.segment_transcode_preset = os.getenv(
            "LIVE_BUFFER_SEGMENT_TRANSCODE_PRESET",
            "ultrafast",
        )
        self.segment_transcode_crf = int(
            float(os.getenv("LIVE_BUFFER_SEGMENT_TRANSCODE_CRF", "24"))
        )
        self.save_transcode_preset = os.getenv(
            "LIVE_BUFFER_SAVE_TRANSCODE_PRESET",
            self.segment_transcode_preset,
        )
        self.save_transcode_crf = int(
            float(
                os.getenv(
                    "LIVE_BUFFER_SAVE_TRANSCODE_CRF",
                    str(self.segment_transcode_crf),
                )
            )
        )
        self.keep_saved_clips = max(
            1, int(os.getenv("ARBITRATION_BUFFER_KEEP_SAVED", "12"))
        )
        self.clear_saved_on_startup = (
            os.getenv("ARBITRATION_BUFFER_CLEAR_ON_STARTUP", "1") != "0"
        )
        self.category_name = os.getenv("LIVE_BUFFER_CATEGORY", "directo")
        self.saved_category_name = os.getenv(
            "ARBITRATION_BUFFER_CATEGORY",
            "arbitraje",
        )
        self.public_clip_enabled = (
            os.getenv("LIVE_BUFFER_PUBLISH_PUBLIC_CLIP", "0") == "1"
        )
        instance_id = (
            os.getenv("LIVE_BUFFER_INSTANCE_ID")
            or os.getenv("YOUTUBE_SERVICE_PORT")
            or str(os.getpid())
        )
        self.queue_size = max(16, int(os.getenv("LIVE_BUFFER_QUEUE_SIZE", "180")))
        self.operation_timeout_seconds = max(
            5.0,
            float(os.getenv("LIVE_BUFFER_OPERATION_TIMEOUT_SECONDS", "30")),
        )
        self._project_root = project_root
        videos_root = project_root / "web" / "Web" / "assets" / "videos"
        self._public_dir = videos_root / self.category_name
        self._saved_dir = videos_root / self.saved_category_name
        self._private_dir = project_root / ".run" / f"live_buffer_cache_{instance_id}"
        self._public_clip_path = self._public_dir / "buffer_directo_latest.mp4"
        self._public_dir.mkdir(parents=True, exist_ok=True)
        self._saved_dir.mkdir(parents=True, exist_ok=True)
        self._private_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=self.queue_size)
        self._segment_queue: queue.Queue[BufferSegment | None] = queue.Queue()
        self._writer: cv2.VideoWriter | None = None
        self._current_segment: BufferSegment | None = None
        self._segments: deque[BufferSegment] = deque()
        self._saved: deque[Path] = deque()
        self._segment_worker: threading.Thread | None = None
        self._save_thread: threading.Thread | None = None
        self._width = 0
        self._height = 0
        self._fps = 0.0
        self._dropped_frames = 0
        self._latest_clip: str = ""
        self._latest_saved_clip: str = ""
        self._published_count = 0
        self._save_error: str = ""
        self._pending_segment_count = 0
        self._clear_public_artifacts()
        if self.clear_saved_on_startup:
            self._clear_saved_artifacts()

    def configure(self, *, width: int, height: int, fps: float) -> None:
        """Reset the writer if stream properties changed."""
        if not self.enabled:
            return
        normalized_fps = max(float(fps), 1.0)
        with self._lock:
            changed = (
                self._thread is None
                or not self._thread.is_alive()
                or self._width != int(width)
                or self._height != int(height)
                or abs(self._fps - normalized_fps) > 0.01
            )
        if not changed:
            return

        self.stop()
        with self._lock:
            self._clear_storage()
            self._width = int(width)
            self._height = int(height)
            self._fps = normalized_fps
            self._segments.clear()
            self._saved.clear()
            self._current_segment = None
            self._dropped_frames = 0
            self._latest_clip = ""
            self._latest_saved_clip = ""
            self._published_count = 0
            self._save_error = ""
            self._pending_segment_count = 0
            self._clear_public_artifacts()
            if self.clear_saved_on_startup:
                self._clear_saved_artifacts()
            self._stop_event = threading.Event()
            self._queue = queue.Queue(maxsize=self.queue_size)
            self._segment_queue = queue.Queue()
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="youtube-live-buffer",
                daemon=True,
            )
            self._segment_worker = threading.Thread(
                target=self._segment_worker_loop,
                name="youtube-live-buffer-segments",
                daemon=True,
            )
            self._thread.start()
            self._segment_worker.start()
        log.info(
            "Buffer rodante configurado: %sx%s @ %.2f FPS (%ss)",
            width,
            height,
            normalized_fps,
            self.window_seconds,
        )

    def enqueue(self, frame: np.ndarray) -> None:
        if not self.enabled:
            return
        with self._lock:
            thread = self._thread
        if thread is None or not thread.is_alive():
            return

        item = frame.copy()
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                pass
            with self._lock:
                self._dropped_frames += 1

    def save_current_clip(self) -> str:
        """Create an immutable arbitration clip from the current rolling window."""
        snapshot_segments, snapshot_dir = self._snapshot_segments_for_save()
        return self._render_saved_clip(snapshot_segments, snapshot_dir=snapshot_dir)

    def request_save_current_clip(self) -> dict[str, object]:
        """Start saving the current rolling window in the background."""
        if not self.enabled:
            raise RuntimeError("El buffer rodante no está habilitado.")
        with self._lock:
            if self._save_thread is not None and self._save_thread.is_alive():
                return self.status()
            self._save_error = ""
        thread = threading.Thread(
            target=self._save_snapshot_worker,
            name="youtube-live-buffer-save",
            daemon=True,
        )
        with self._lock:
            self._save_thread = thread
        thread.start()
        return self.status()

    def abort_pending_save(self, *, reason: str) -> None:
        """Mark a still-running save as failed so the service can recover.

        The worker thread may still be alive (ffmpeg was already killed via its
        own timeout); this clears the ``saving`` flag so the UI stops spinning.
        """
        with self._lock:
            thread = self._save_thread
            if thread is None or not thread.is_alive():
                # Nothing to abort; leave any prior error in place.
                return
            self._save_thread = None
            self._save_error = reason

    def wait_for_save_completion(self, timeout: float | None = None) -> bool:
        """Block until the current save thread finishes.

        Returns True if the thread finished (or was already done), False if
        the wait timed out while the thread kept running.
        """
        with self._lock:
            thread = self._save_thread
        if thread is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def stop(self) -> None:
        with self._lock:
            thread = self._thread
            self._thread = None
            segment_worker = self._segment_worker
            self._segment_worker = None
            stop_event = self._stop_event
            self._stop_event = threading.Event()
        if thread is None:
            return

        stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._segment_queue.put_nowait(None)
        thread.join(timeout=5)
        if segment_worker is not None:
            segment_worker.join(timeout=5)
        with self._lock:
            self._release_writer(register_segment=False)

    def status(self) -> dict[str, object]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "category": self.category_name,
                "saved_category": self.saved_category_name,
                "latest_clip": self._latest_clip,
                "latest_saved_clip": self._latest_saved_clip,
                "segment_count": len(self._segments),
                "published_count": self._published_count,
                "saved_count": len(self._saved),
                "saving": self._save_thread is not None and self._save_thread.is_alive(),
                "save_error": self._save_error,
                "pending_segments": self._pending_segment_count,
                "window_seconds": self.window_seconds,
                "available_seconds": round(
                    min(float(self.window_seconds), self._total_available_seconds_locked()),
                    2,
                ),
                "dropped_frames": self._dropped_frames,
                "public_clip_enabled": self.public_clip_enabled,
            }

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if frame is None:
                break
            self._append_frame(frame)

        with self._lock:
            self._release_writer(register_segment=True)

    def _segment_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            segment = self._segment_queue.get()
            if segment is None:
                break
            try:
                self._transcode_segment_record(segment)
                if self.public_clip_enabled:
                    self._publish_public_clip()
            finally:
                with self._lock:
                    self._pending_segment_count = max(0, self._pending_segment_count - 1)

    def _append_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            if self._writer is None:
                self._open_segment()
            writer = self._writer
            segment = self._current_segment
            if writer is None or segment is None:
                return
            writer.write(frame)
            segment.frame_count += 1
            if time.monotonic() - segment.started_monotonic >= self.segment_seconds:
                self._release_writer(register_segment=True)
                self._open_segment()

    def _snapshot_segments_for_save(self) -> tuple[list[Path], Path]:
        if not self._ffmpeg_available():
            raise RuntimeError("ffmpeg no está disponible para guardar el buffer.")

        snapshot_dir = self._private_dir / f"save_snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            selected_segments = self._select_segments_for_snapshot_locked()

        materialized_segments: list[Path] = []
        for index, segment in enumerate(selected_segments):
            materialized = self._snapshot_segment_for_save(
                segment,
                snapshot_dir=snapshot_dir,
                index=index,
            )
            if materialized is not None:
                materialized_segments.append(materialized)

        snapshot_tail_raw = self._snapshot_current_raw_segment(snapshot_dir)
        if snapshot_tail_raw is not None:
            materialized_segments.append(snapshot_tail_raw)

        if not materialized_segments:
            shutil.rmtree(snapshot_dir, ignore_errors=True)
            raise RuntimeError("Todavía no hay suficiente vídeo en el buffer.")
        return materialized_segments, snapshot_dir

    def _select_segments_for_snapshot_locked(self) -> list[BufferSegment]:
        accumulated = 0.0
        selected: list[BufferSegment] = []
        for segment in reversed(self._segments):
            if segment.discarded:
                continue
            duration = segment.effective_duration_seconds()
            if duration <= 0:
                continue
            selected.append(segment)
            accumulated += duration
            if accumulated >= self.window_seconds:
                break
        selected.reverse()
        return selected

    def _snapshot_segment_for_save(
        self,
        segment: BufferSegment,
        *,
        snapshot_dir: Path,
        index: int,
    ) -> Path | None:
        snapshot_ready_path = snapshot_dir / f"segment_{index:04d}.mp4"
        ready_path = segment.ready_path
        if ready_path is not None and ready_path.exists():
            if self._copy_or_link_file(ready_path, snapshot_ready_path):
                return snapshot_ready_path
            return None

        raw_path = segment.raw_path
        if not raw_path.exists() or segment.frame_count <= 0:
            return None

        snapshot_raw_path = snapshot_dir / f"raw_segment_{index:04d}.mp4"
        if not self._copy_or_link_file(raw_path, snapshot_raw_path):
            return None
        snapshot_segment = self._transcode_snapshot_segment(
            snapshot_raw_path,
            ready_path=snapshot_ready_path,
        )
        snapshot_raw_path.unlink(missing_ok=True)
        return snapshot_segment

    def _save_snapshot_worker(self) -> None:
        snapshot_segments: list[Path] = []
        snapshot_dir: Path | None = None
        try:
            snapshot_segments, snapshot_dir = self._snapshot_segments_for_save()
            self._render_saved_clip(snapshot_segments, snapshot_dir=snapshot_dir)
        except Exception as exc:  # noqa: BLE001
            log.warning("No se pudo guardar el clip de arbitraje: %s", exc)
            with self._lock:
                self._save_error = str(exc)
        finally:
            with self._lock:
                self._save_thread = None

    def _render_saved_clip(
        self,
        snapshot_segments: list[Path],
        *,
        snapshot_dir: Path | None = None,
    ) -> str:
        try:
            saved_path = self._publish_snapshot(
                snapshot_segments,
                destination_dir=self._saved_dir,
                filename_prefix="clip_arbitraje",
                reencode=False,
            )
            if saved_path is None:
                raise RuntimeError("No se pudo generar el clip de arbitraje.")

            with self._lock:
                self._saved.append(saved_path)
                self._latest_saved_clip = (
                    f"videos/{self.saved_category_name}/{saved_path.name}"
                )
                self._save_error = ""
                while len(self._saved) > self.keep_saved_clips:
                    obsolete = self._saved.popleft()
                    obsolete.unlink(missing_ok=True)
                return self._latest_saved_clip
        finally:
            if snapshot_dir is not None:
                shutil.rmtree(snapshot_dir, ignore_errors=True)

    def _open_segment(self) -> None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        segment_path = self._private_dir / f"raw_segment_{timestamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(segment_path),
            fourcc,
            self._fps,
            (self._width, self._height),
        )
        if not writer.isOpened():
            log.error("No se pudo abrir el escritor del buffer en %s", segment_path)
            self._writer = None
            self._current_segment = None
            return

        self._writer = writer
        self._current_segment = BufferSegment(
            raw_path=segment_path,
            started_at=time.time(),
            started_monotonic=time.monotonic(),
            fps=float(self._fps),
            state="recording",
        )

    def _release_writer(self, *, register_segment: bool) -> None:
        writer = self._writer
        segment = self._current_segment
        self._writer = None
        self._current_segment = None

        if writer is not None:
            writer.release()

        if segment is None:
            return

        if register_segment and segment.raw_path.exists() and segment.frame_count > 0:
            segment.ended_at = time.time()
            if segment.fps > 0:
                segment.duration_seconds = max(0.001, segment.frame_count / segment.fps)
            else:
                segment.duration_seconds = max(
                    0.001,
                    time.monotonic() - segment.started_monotonic,
                )
            segment.state = "pending"
            self._segments.append(segment)
            self._prune_segments_locked()
            self._enqueue_segment_for_transcode(segment)
            return

        if segment.raw_path.exists():
            segment.raw_path.unlink(missing_ok=True)

    def _enqueue_segment_for_transcode(self, segment: BufferSegment) -> None:
        with self._lock:
            self._pending_segment_count += 1
        self._segment_queue.put_nowait(segment)

    def _prune_segments_locked(self) -> None:
        while self._segments and self._total_available_seconds_locked() > self.window_seconds:
            obsolete = self._segments.popleft()
            obsolete.discarded = True
            if obsolete.ready_path is not None:
                obsolete.ready_path.unlink(missing_ok=True)
            obsolete.raw_path.unlink(missing_ok=True)

    def _total_available_seconds_locked(self) -> float:
        total = sum(
            segment.effective_duration_seconds()
            for segment in self._segments
            if not segment.discarded
        )
        if self._current_segment is not None:
            total += self._current_segment.effective_duration_seconds()
        return total

    def _publish_snapshot(
        self,
        segments: list[Path],
        *,
        destination_dir: Path,
        filename_prefix: str,
        fixed_name: str | None = None,
        reencode: bool = False,
    ) -> Path | None:
        if not segments or not self._ffmpeg_available():
            return None

        manifest_path = self._private_dir / f"{filename_prefix}_manifest.txt"
        with manifest_path.open("w", encoding="utf-8") as manifest:
            for segment in segments:
                manifest.write(f"file '{segment.as_posix()}'\n")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if fixed_name:
            final_path = destination_dir / fixed_name
            temp_path = self._private_dir / f".{Path(fixed_name).stem}_{timestamp}.tmp.mp4"
        else:
            final_path = destination_dir / f"{filename_prefix}_{timestamp}.mp4"
            temp_path = self._private_dir / f".{filename_prefix}_{timestamp}.tmp.mp4"

        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(manifest_path),
            "-an",
        ]
        if reencode:
            command.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    self.save_transcode_preset,
                    "-crf",
                    str(self.save_transcode_crf),
                    "-pix_fmt",
                    "yuv420p",
                ]
            )
        else:
            command.extend(["-c:v", "copy"])
        command.extend(["-movflags", "+faststart", str(temp_path)])
        returncode, stderr = self._run_ffmpeg(command, context="publish_snapshot")
        if returncode != 0:
            temp_path.unlink(missing_ok=True)
            log.warning(
                "No se pudo publicar un clip del buffer: %s",
                stderr or "ffmpeg falló sin stderr",
            )
            if returncode == 124:
                raise RuntimeError(stderr or "ffmpeg excedió el timeout")
            return None

        temp_path.replace(final_path)
        return final_path

    def _ffmpeg_available(self) -> bool:
        return (
            subprocess.run(
                ["ffmpeg", "-version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )

    def _run_ffmpeg(
        self,
        command: list[str],
        *,
        context: str,
    ) -> tuple[int, str]:
        """Run an ffmpeg subprocess with a hard timeout.

        Returns a (returncode, stderr) pair; on timeout returns a synthetic
        non-zero return code with a descriptive stderr so callers can propagate
        the failure without hanging.
        """
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as exc:
            return 1, f"No se pudo lanzar ffmpeg ({context}): {exc}"
        try:
            _, stderr = process.communicate(timeout=self.operation_timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                _, stderr = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                stderr = ""
            return 124, (
                f"ffmpeg ({context}) excedió {self.operation_timeout_seconds:.0f}s y fue abortado."
            )
        return process.returncode, (stderr or "").strip()

    def _clear_storage(self) -> None:
        if not self._private_dir.exists():
            return
        for path in self._private_dir.iterdir():
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)

    def _clear_public_artifacts(self) -> None:
        self._public_clip_path.unlink(missing_ok=True)
        self._latest_clip = ""
        self._published_count = 0

    def _clear_saved_artifacts(self) -> None:
        for pattern in ("clip_arbitraje_*.mp4", ".*.tmp.mp4", ".clip_arbitraje_*.tmp.mp4"):
            for path in self._saved_dir.glob(pattern):
                path.unlink(missing_ok=True)
        for pattern in (".clip_arbitraje_*.tmp.mp4", ".*.tmp.mp4"):
            for path in self._private_dir.glob(pattern):
                path.unlink(missing_ok=True)

    def _copy_or_link_file(self, source: Path, destination: Path) -> bool:
        if not source.exists():
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            destination.hardlink_to(source)
            return True
        except OSError:
            try:
                shutil.copy2(source, destination)
                return True
            except OSError:
                return False

    def _snapshot_current_raw_segment(self, snapshot_dir: Path) -> Path | None:
        with self._lock:
            writer = self._writer
            segment = self._current_segment
            self._writer = None
            self._current_segment = None

            if writer is not None:
                writer.release()

            snapshot_raw_path: Path | None = None
            if segment is not None and segment.raw_path.exists():
                if segment.frame_count > 0:
                    segment.ended_at = time.time()
                    if segment.fps > 0:
                        segment.duration_seconds = max(
                            0.001, segment.frame_count / segment.fps
                        )
                    else:
                        segment.duration_seconds = max(
                            0.001,
                            time.monotonic() - segment.started_monotonic,
                        )
                    segment.state = "pending"
                    snapshot_raw_path = snapshot_dir / f"tail_{segment.raw_path.name}"
                    if self._copy_or_link_file(segment.raw_path, snapshot_raw_path):
                        snapshot_raw_path = self._transcode_snapshot_segment(
                            snapshot_raw_path,
                            ready_path=snapshot_dir / "segment_tail.mp4",
                        )
                    else:
                        snapshot_raw_path = None
                    self._segments.append(segment)
                    self._prune_segments_locked()
                    self._enqueue_segment_for_transcode(segment)
                else:
                    segment.raw_path.unlink(missing_ok=True)

            if self._width > 0 and self._height > 0 and self._fps > 0:
                self._open_segment()

        return snapshot_raw_path

    def _publish_public_clip(self) -> None:
        if not self._ffmpeg_available():
            return
        with self._lock:
            segments = self._select_ready_segments_for_publish_locked()
        if not segments:
            return

        published_path = self._publish_snapshot(
            segments,
            destination_dir=self._public_dir,
            filename_prefix="buffer_directo",
            fixed_name=self._public_clip_path.name,
        )
        if published_path is None:
            return
        with self._lock:
            self._latest_clip = f"videos/{self.category_name}/{published_path.name}"
            self._published_count += 1

    def _select_ready_segments_for_publish_locked(self) -> list[Path]:
        accumulated = 0.0
        selected: list[Path] = []
        for segment in reversed(self._segments):
            if segment.discarded or segment.ready_path is None or not segment.ready_path.exists():
                continue
            selected.append(segment.ready_path)
            accumulated += segment.effective_duration_seconds()
            if accumulated >= self.window_seconds:
                break
        selected.reverse()
        return selected

    def _transcode_segment_record(self, segment: BufferSegment) -> Path | None:
        raw_segment_path = segment.raw_path
        if not raw_segment_path.exists():
            return None

        timestamp = raw_segment_path.stem.removeprefix("raw_segment_")
        ready_path = self._private_dir / f"segment_{timestamp}.mp4"
        temp_path = self._private_dir / f".segment_{timestamp}.tmp.mp4"
        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_segment_path),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            self.segment_transcode_preset,
            "-crf",
            str(self.segment_transcode_crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temp_path),
        ]
        returncode, stderr = self._run_ffmpeg(command, context="segment_transcode")
        if returncode != 0:
            temp_path.unlink(missing_ok=True)
            with self._lock:
                segment.state = "failed"
            log.warning(
                "No se pudo transcodificar el segmento del buffer: %s",
                stderr or "ffmpeg falló sin stderr",
            )
            return None

        temp_path.replace(ready_path)
        with self._lock:
            if segment.discarded:
                ready_path.unlink(missing_ok=True)
                return None
            segment.ready_path = ready_path
            segment.state = "ready"
        return ready_path

    def _transcode_snapshot_segment(
        self,
        raw_segment_path: Path,
        *,
        ready_path: Path | None = None,
    ) -> Path | None:
        if not raw_segment_path.exists():
            return None
        if ready_path is None:
            timestamp = raw_segment_path.stem.removeprefix("tail_raw_segment_").removeprefix("tail_")
            ready_path = raw_segment_path.with_name(f"snapshot_segment_{timestamp}.mp4")
        temp_path = ready_path.with_name(f".{ready_path.stem}.tmp{ready_path.suffix}")
        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_segment_path),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            self.segment_transcode_preset,
            "-crf",
            str(self.segment_transcode_crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temp_path),
        ]
        returncode, stderr = self._run_ffmpeg(command, context="snapshot_transcode")
        if returncode != 0:
            temp_path.unlink(missing_ok=True)
            log.warning(
                "No se pudo transcodificar el segmento final del snapshot: %s",
                stderr or "ffmpeg falló sin stderr",
            )
            if returncode == 124:
                raise RuntimeError(stderr or "ffmpeg excedió el timeout")
            return None
        temp_path.replace(ready_path)
        return ready_path
