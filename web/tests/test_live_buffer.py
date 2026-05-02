"""Tests for the rolling live buffer used by arbitration clips."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from web.microservicio_youtube.live_buffer import BufferSegment, RollingLiveBuffer


class RollingLiveBufferTest(unittest.TestCase):
    def test_save_current_clip_creates_saved_arbitration_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            buffer = RollingLiveBuffer(project_root)
            segment = project_root / ".run" / "live_buffer_segments" / "segment_1.mp4"
            segment.parent.mkdir(parents=True, exist_ok=True)
            segment.write_bytes(b"segment")
            buffer._segments.append(
                BufferSegment(
                    raw_path=segment,
                    ready_path=segment,
                    started_at=0.0,
                    started_monotonic=0.0,
                    ended_at=5.0,
                    duration_seconds=5.0,
                    state="ready",
                )
            )
            saved_clip = (
                project_root
                / "web"
                / "Web"
                / "assets"
                / "videos"
                / buffer.saved_category_name
                / "clip_arbitraje_test.mp4"
            )

            with patch.object(buffer, "_ffmpeg_available", return_value=True), patch.object(
                buffer,
                "_publish_snapshot",
                return_value=saved_clip,
            ):
                clip_path = buffer.save_current_clip()

        self.assertEqual(
            clip_path,
            f"videos/{buffer.saved_category_name}/{saved_clip.name}",
        )
        self.assertEqual(buffer.status()["latest_saved_clip"], clip_path)

    def test_status_reports_latest_public_clip_when_snapshot_is_published(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            buffer = RollingLiveBuffer(project_root)
            segment = project_root / ".run" / "live_buffer_segments" / "segment_1.mp4"
            segment.parent.mkdir(parents=True, exist_ok=True)
            segment.write_bytes(b"segment")
            buffer._segments.append(
                BufferSegment(
                    raw_path=segment,
                    ready_path=segment,
                    started_at=0.0,
                    started_monotonic=0.0,
                    ended_at=5.0,
                    duration_seconds=5.0,
                    state="ready",
                )
            )
            published_clip = (
                project_root
                / "web"
                / "Web"
                / "assets"
                / "videos"
                / buffer.category_name
                / "buffer_directo_latest.mp4"
            )

            with patch.object(buffer, "_ffmpeg_available", return_value=True), patch.object(
                buffer,
                "_publish_snapshot",
                return_value=published_clip,
            ):
                buffer._publish_public_clip()

        status = buffer.status()
        self.assertEqual(
            status["latest_clip"],
            f"videos/{buffer.category_name}/{published_clip.name}",
        )
        self.assertEqual(status["published_count"], 1)

    def test_status_exposes_public_clip_flag_disabled_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = RollingLiveBuffer(Path(temp_dir))

        status = buffer.status()
        self.assertIn("public_clip_enabled", status)
        self.assertIn("available_seconds", status)
        self.assertFalse(status["public_clip_enabled"])

    def test_status_reports_available_seconds_from_partial_window(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            buffer = RollingLiveBuffer(project_root)
            segment = project_root / ".run" / "live_buffer_segments" / "segment_ready.mp4"
            segment.parent.mkdir(parents=True, exist_ok=True)
            segment.write_bytes(b"segment")
            buffer._segments.append(
                BufferSegment(
                    raw_path=segment,
                    ready_path=segment,
                    started_at=0.0,
                    started_monotonic=0.0,
                    ended_at=27.0,
                    duration_seconds=27.0,
                    state="ready",
                )
            )

            status = buffer.status()

        self.assertEqual(status["available_seconds"], 27.0)

    def test_snapshot_uses_pending_raw_segment_when_ready_file_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            buffer = RollingLiveBuffer(project_root)
            raw_segment = project_root / ".run" / "live_buffer_segments" / "raw_segment_1.mp4"
            raw_segment.parent.mkdir(parents=True, exist_ok=True)
            raw_segment.write_bytes(b"raw")
            buffer._segments.append(
                BufferSegment(
                    raw_path=raw_segment,
                    started_at=0.0,
                    started_monotonic=0.0,
                    ended_at=37.0,
                    duration_seconds=37.0,
                    frame_count=12,
                    state="pending",
                )
            )

            def _fake_transcode(raw_path: Path, *, ready_path: Path | None = None) -> Path | None:
                assert ready_path is not None
                ready_path.write_bytes(raw_path.read_bytes())
                return ready_path

            with patch.object(buffer, "_ffmpeg_available", return_value=True), patch.object(
                buffer,
                "_transcode_snapshot_segment",
                side_effect=_fake_transcode,
            ):
                snapshot_segments, snapshot_dir = buffer._snapshot_segments_for_save()

                self.assertTrue(snapshot_dir.exists())
                self.assertEqual(len(snapshot_segments), 1)
                self.assertEqual(snapshot_segments[0].name, "segment_0000.mp4")
                self.assertEqual(snapshot_segments[0].read_bytes(), b"raw")

    def test_snapshot_prefers_ready_segment_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            buffer = RollingLiveBuffer(project_root)
            raw_segment = project_root / ".run" / "live_buffer_segments" / "raw_segment_1.mp4"
            ready_segment = project_root / ".run" / "live_buffer_segments" / "segment_1.mp4"
            raw_segment.parent.mkdir(parents=True, exist_ok=True)
            raw_segment.write_bytes(b"raw")
            ready_segment.write_bytes(b"ready")
            buffer._segments.append(
                BufferSegment(
                    raw_path=raw_segment,
                    ready_path=ready_segment,
                    started_at=0.0,
                    started_monotonic=0.0,
                    ended_at=37.0,
                    duration_seconds=37.0,
                    frame_count=12,
                    state="ready",
                )
            )

            with patch.object(buffer, "_ffmpeg_available", return_value=True), patch.object(
                buffer,
                "_transcode_snapshot_segment",
                side_effect=AssertionError("ready segments should be reused"),
            ):
                snapshot_segments, snapshot_dir = buffer._snapshot_segments_for_save()

                self.assertTrue(snapshot_dir.exists())
                self.assertEqual(len(snapshot_segments), 1)
                self.assertEqual(snapshot_segments[0].read_bytes(), b"ready")

    def test_release_writer_discards_empty_segment_without_enqueuing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            buffer = RollingLiveBuffer(project_root)
            raw_segment = project_root / ".run" / "live_buffer_segments" / "raw_segment_1.mp4"
            raw_segment.parent.mkdir(parents=True, exist_ok=True)
            raw_segment.write_bytes(b"")

            class _Writer:
                def release(self) -> None:
                    return None

            buffer._writer = _Writer()
            buffer._current_segment = BufferSegment(
                raw_path=raw_segment,
                started_at=0.0,
                started_monotonic=0.0,
                frame_count=0,
            )

            buffer._release_writer(register_segment=True)

            self.assertEqual(len(buffer._segments), 0)
            self.assertFalse(raw_segment.exists())

    def test_request_save_current_clip_defers_snapshot_work_to_background_thread(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = RollingLiveBuffer(Path(temp_dir))

            class _FakeThread:
                def __init__(self, *, target, name, daemon) -> None:
                    self.target = target
                    self.name = name
                    self.daemon = daemon
                    self.started = False

                def is_alive(self) -> bool:
                    return self.started

                def start(self) -> None:
                    self.started = True

            with patch.object(buffer, "_snapshot_segments_for_save", side_effect=AssertionError), patch(
                "web.microservicio_youtube.live_buffer.threading.Thread",
                side_effect=lambda **kwargs: _FakeThread(**kwargs),
            ):
                status = buffer.request_save_current_clip()

        self.assertTrue(status["saving"])



class RollingLiveBufferHardeningTest(unittest.TestCase):
    def test_publish_snapshot_uses_microsecond_resolution_to_avoid_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            buffer = RollingLiveBuffer(project_root)
            source_segment = project_root / ".run" / "src_segment.mp4"
            source_segment.write_bytes(b"segment")

            def _fake_run_ffmpeg(command, *, context):
                output_path = Path(command[-1])
                output_path.write_bytes(b"clip")
                return 0, ""

            names: list[str] = []
            with patch.object(buffer, "_ffmpeg_available", return_value=True), patch.object(
                buffer,
                "_run_ffmpeg",
                side_effect=_fake_run_ffmpeg,
            ):
                for _ in range(2):
                    result = buffer._publish_snapshot(
                        [source_segment],
                        destination_dir=buffer._saved_dir,
                        filename_prefix="clip_arbitraje",
                    )
                    assert result is not None
                    names.append(result.name)
                    time.sleep(0.002)

        self.assertEqual(len(set(names)), 2, names)

    def test_run_ffmpeg_returns_timeout_code_when_command_hangs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = RollingLiveBuffer(Path(temp_dir))
            buffer.operation_timeout_seconds = 0.3

            returncode, stderr = buffer._run_ffmpeg(
                ["sleep", "5"],
                context="test_timeout",
            )

        self.assertEqual(returncode, 124)
        self.assertIn("excedió", stderr)

    def test_effective_duration_uses_frame_count_over_fps_when_available(self) -> None:
        segment = BufferSegment(
            raw_path=Path("/tmp/x"),
            started_at=0.0,
            started_monotonic=time.monotonic() - 100.0,
            frame_count=60,
            fps=30.0,
            state="ready",
            duration_seconds=999.0,
        )

        self.assertEqual(segment.effective_duration_seconds(), 2.0)

    def test_release_writer_persists_duration_from_frame_count(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            buffer = RollingLiveBuffer(project_root)
            raw_segment = project_root / ".run" / "segment.mp4"
            raw_segment.parent.mkdir(parents=True, exist_ok=True)
            raw_segment.write_bytes(b"raw")

            class _Writer:
                def release(self) -> None:
                    return None

            buffer._writer = _Writer()
            buffer._current_segment = BufferSegment(
                raw_path=raw_segment,
                started_at=0.0,
                started_monotonic=time.monotonic() - 9999.0,
                frame_count=120,
                fps=30.0,
                state="recording",
            )
            with patch.object(buffer, "_enqueue_segment_for_transcode", return_value=None):
                buffer._release_writer(register_segment=True)

            self.assertEqual(len(buffer._segments), 1)
            self.assertAlmostEqual(buffer._segments[0].duration_seconds, 4.0, places=3)

    def test_abort_pending_save_clears_saving_flag_and_records_reason(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = RollingLiveBuffer(Path(temp_dir))
            stop = threading.Event()

            def _blocker() -> None:
                stop.wait(timeout=2)

            thread = threading.Thread(target=_blocker, daemon=True)
            thread.start()
            buffer._save_thread = thread

            self.assertTrue(buffer.status()["saving"])
            buffer.abort_pending_save(reason="timeout")

            status = buffer.status()
            stop.set()
            thread.join(timeout=3)

        self.assertFalse(status["saving"])
        self.assertEqual(status["save_error"], "timeout")


if __name__ == "__main__":
    unittest.main()
