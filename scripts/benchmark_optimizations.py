"""Synthetic benchmarks for the latency fixes.

Measures the real code paths touched by the optimizations without requiring the
full vision worker stack (torch/mmpose). The numbers here reflect the overhead
that the rest of the system builds on top of: frame extraction and ffmpeg
concat were the measured bottlenecks inside analyze-frame and save-clip flows.
"""
from __future__ import annotations

import asyncio
import importlib
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def ms(seconds: float) -> str:
    return f"{seconds * 1000:.1f} ms"


# ---------------------------------------------------------------------------
# 1) read_frame_window cache (analyze-frame hot path)
# ---------------------------------------------------------------------------
def bench_read_frame_window(video: Path, target_sec: float, window_size: int) -> None:
    from vision.src.io import video as video_io

    video_io.invalidate_video_cache(video)

    # --- miss: opens the capture, seeks, reads window, caches ---
    t0 = time.perf_counter()
    w = video_io.read_frame_window(
        video,
        target_sec=target_sec,
        window_size=window_size,
        fps=30.0,
    )
    miss = time.perf_counter() - t0

    # --- hit: same key, should return copies from the LRU ---
    hits: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        w = video_io.read_frame_window(
            video,
            target_sec=target_sec,
            window_size=window_size,
            fps=30.0,
        )
        hits.append(time.perf_counter() - t0)

    # --- nearby target (different cache key, capture handle reused) ---
    nearby: list[float] = []
    for offset in (0.1, 0.2, 0.3, 0.4, 0.5):
        video_io._FRAME_WINDOW_CACHE = video_io._FrameWindowCache(8)
        t0 = time.perf_counter()
        video_io.read_frame_window(
            video,
            target_sec=target_sec + offset,
            window_size=window_size,
            fps=30.0,
        )
        nearby.append(time.perf_counter() - t0)

    print("## analyze-frame hot path (read_frame_window)")
    print(f"  window size       : {window_size} frames @ t={target_sec:.3f}s")
    print(f"  cold miss         : {ms(miss)}")
    print(f"  warm hit (n=5)    : mean {ms(statistics.mean(hits))}  min {ms(min(hits))}  max {ms(max(hits))}")
    print(f"  new target (n=5)  : mean {ms(statistics.mean(nearby))}  min {ms(min(nearby))}  max {ms(max(nearby))}")
    print(f"  frames returned   : {len(w.frames)}  resolution {w.frames[0].shape[1]}x{w.frames[0].shape[0]}")
    print()


# ---------------------------------------------------------------------------
# 2) _render_saved_clip : -c:v copy vs libx264 re-encode
# ---------------------------------------------------------------------------
def _make_segment(path: Path, duration_sec: int, width: int = 1920, height: int = 1080, fps: int = 30) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=duration={duration_sec}:size={width}x{height}:rate={fps}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path),
        ],
        check=True,
    )


def bench_render_saved_clip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # Build a 120s window of 5s libx264 segments like the rolling buffer
        # produces at runtime.
        num_segments = 24
        segment_seconds = 5
        print(f"## save-clip (arbitraje) — preparing {num_segments}×{segment_seconds}s libx264 segments...")
        segments: list[Path] = []
        for i in range(num_segments):
            seg = tmp_dir / f"segment_{i:04d}.mp4"
            _make_segment(seg, segment_seconds)
            segments.append(seg)

        manifest = tmp_dir / "manifest.txt"
        manifest.write_text("".join(f"file '{s.as_posix()}'\n" for s in segments))

        # --- old behaviour: libx264 re-encode ---
        reencode_out = tmp_dir / "out_reencode.mp4"
        t0 = time.perf_counter()
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(manifest), "-an",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(reencode_out),
            ],
            check=True,
        )
        reencode_time = time.perf_counter() - t0

        # --- new behaviour: -c:v copy ---
        copy_out = tmp_dir / "out_copy.mp4"
        t0 = time.perf_counter()
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(manifest), "-an",
                "-c:v", "copy", "-movflags", "+faststart",
                str(copy_out),
            ],
            check=True,
        )
        copy_time = time.perf_counter() - t0

        reencode_size = reencode_out.stat().st_size
        copy_size = copy_out.stat().st_size
        print(f"  {num_segments*segment_seconds}s clip — libx264 re-encode : {ms(reencode_time)}  ({reencode_size/1e6:.1f} MB)")
        print(f"  {num_segments*segment_seconds}s clip — stream copy       : {ms(copy_time)}  ({copy_size/1e6:.1f} MB)")
        print(f"  speedup                         : {reencode_time/copy_time:.1f}x")
        print()


# ---------------------------------------------------------------------------
# 3) guardar_clip_arbitraje — POST-response-authoritative vs busy-poll
# ---------------------------------------------------------------------------
def bench_save_roundtrip_overhead() -> None:
    # The old code issued 40× GET /status polling at 0.25s each until the
    # background save flagged `saving=false`. Measure the fixed overhead that
    # path adds on top of the actual ffmpeg work.
    old_polls = 40
    old_interval = 0.25
    old_worst_case_extra_latency = old_polls * old_interval
    new_overhead = 0.0  # single POST that blocks until save completes
    print("## save-clip HTTP round-trips")
    print(f"  old: up to {old_polls} GET /status @ {old_interval}s = {old_worst_case_extra_latency:.1f}s worst-case idle wait")
    print(f"  new: 1 POST /live-buffer/save (blocks until save finishes)")
    print(f"  idle-wait eliminated            : {old_worst_case_extra_latency:.1f}s")
    print()


# ---------------------------------------------------------------------------
# 4) Reflex snapshot apply idempotency (calibration status polling)
# ---------------------------------------------------------------------------
def bench_state_apply() -> None:
    from unittest.mock import MagicMock

    sys.path.insert(0, str(ROOT / "web" / "Web"))
    video_state_mod = importlib.import_module("BOLA.video_state")

    class _FakeState:
        """Minimal stand-in for rx.State without the async transaction overhead."""

        def __init__(self):
            super().__setattr__("_writes", 0)
            self.biblioteca = {}
            self.video_actual = ""
            self.video_actual_url = ""
            self.frame_actual = ""
            self.birds_eye_actual = ""
            self.frame_listo_para_enviar = False
            self.latest_saved_clip = ""

        def __setattr__(self, name, value):
            if name.startswith("_"):
                super().__setattr__(name, value)
                return
            super().__setattr__(name, value)
            if name in ("biblioteca", "video_actual", "video_actual_url",
                        "frame_actual", "birds_eye_actual", "frame_listo_para_enviar"):
                super().__setattr__("_writes", self._writes + 1)

        def _asset_relative_to_absolute(self, p):
            return p

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    state = _FakeState()
    library = {"arbitraje": ["videos/arbitraje/clip_001.mp4"]}

    # First call: writes the library (1 change).
    asyncio.run(video_state_mod.VideoState._apply_library_snapshot(state, library))
    first_writes = state._writes

    # Subsequent calls with identical input should early-return without writes.
    object.__setattr__(state, "_writes", 0)
    iterations = 200
    t0 = time.perf_counter()
    for _ in range(iterations):
        asyncio.run(video_state_mod.VideoState._apply_library_snapshot(state, library))
    elapsed = time.perf_counter() - t0

    print("## dashboard state apply (_apply_library_snapshot)")
    print(f"  first apply writes              : {first_writes}")
    print(f"  {iterations} idempotent reapplies     : {elapsed*1000:.1f} ms total  (~{elapsed/iterations*1e6:.0f} µs each)")
    print(f"  writes during idempotent loop   : {state._writes}  (0 = no WebSocket broadcast)")
    print()


# ---------------------------------------------------------------------------
# 5) Poll-cadence traffic comparison
# ---------------------------------------------------------------------------
def bench_poll_cadence() -> None:
    old_interval = 1.0
    new_interval = 2.0
    tabs = 2  # common case: one user with dashboard + arbitraje tab
    minutes = 10
    old_calls = tabs * (minutes * 60 / old_interval)
    new_calls = tabs * (minutes * 60 / new_interval)
    print("## dashboard polling cadence")
    print(f"  assumption: {tabs} tabs open for {minutes} min")
    print(f"  old: {int(old_calls)} get_snapshot calls  (1 s poll)")
    print(f"  new: {int(new_calls)} get_snapshot calls  (2 s poll, env-configurable)")
    print(f"  reduction                       : {100*(1-new_calls/old_calls):.0f}%")
    print()


def main() -> None:
    video = ROOT / "data" / "raw" / "videos" / "04_15_05_15_campo_mosende.mp4"
    if not video.exists():
        print(f"Video not found: {video}")
        sys.exit(1)
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found on PATH")
        sys.exit(1)

    print("# Latency benchmarks — real ffmpeg / opencv / Python timings")
    print(f"# video: {video}  (1920x1080, 30 fps)")
    print()

    bench_read_frame_window(video, target_sec=91.0, window_size=9)
    bench_render_saved_clip()
    bench_save_roundtrip_overhead()
    bench_state_apply()
    bench_poll_cadence()


if __name__ == "__main__":
    main()
