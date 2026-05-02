"""Focused tests for the web-side vision integration."""

from __future__ import annotations

import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


class WebVisionIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.processor = importlib.import_module("web.microservicio_youtube.processor")
        cls.timecutter = importlib.import_module("web.microservicio_Timecutter.timecutter")

    def test_processor_uses_birds_eye_and_falls_back_to_last_valid(self) -> None:
        frame = np.full((40, 60, 3), 120, dtype=np.uint8)
        birds_eye = np.full((120, 200, 3), 30, dtype=np.uint8)
        bridge = SimpleNamespace(
            process_live_frame=lambda *args, **kwargs: {
                "status": "ok",
                "image": birds_eye,
            }
        )

        with patch.object(self.processor, "get_vision_bridge", return_value=bridge):
            output = self.processor.process_frame(frame, frame_id=3, captured_at=10.0)
        self.assertTrue(np.array_equal(output, birds_eye))

        bridge_without_image = SimpleNamespace(
            process_live_frame=lambda *args, **kwargs: {
                "status": "uncalibrated",
                "image": None,
            }
        )
        with patch.object(
            self.processor,
            "get_vision_bridge",
            return_value=bridge_without_image,
        ):
            fallback = self.processor.process_frame(frame, frame_id=4, captured_at=11.0)
        self.assertTrue(np.array_equal(fallback, birds_eye))

    def test_timecutter_uses_worker_frames_and_headers(self) -> None:
        source_frame = np.full((32, 48, 3), 180, dtype=np.uint8)
        annotated_frame = np.full((32, 48, 3), 20, dtype=np.uint8)
        bridge = SimpleNamespace(
            analyze_video_frame=lambda **kwargs: {
                "status": "ok",
                "source_frame": source_frame,
                "annotated_frame": annotated_frame,
                "image": annotated_frame,
                "offside_decision": "offside",
                "offside_line_x": 42.75,
                "last_defender_index": 7,
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            asset_root = Path(temp_dir) / "web" / "Web" / "assets" / "videos" / "partido"
            asset_root.mkdir(parents=True, exist_ok=True)
            asset_path = asset_root / "clip.mp4"
            asset_path.write_bytes(b"\x00\x00\x00\x18ftypmp42test")
            resolved_asset = self.timecutter.ResolvedVideoAsset(
                asset_path="videos/partido/clip.mp4",
                absolute_path=asset_path,
            )
            with patch.object(self.timecutter, "get_vision_bridge", return_value=bridge):
                payload, media_type, headers = self.timecutter.extract_frame_blocking(
                    resolved_asset,
                    2.0,
                    "jpeg",
                    None,
                    True,
                )

        self.assertEqual(media_type, "image/jpeg")
        self.assertGreater(len(payload), 0)
        self.assertEqual(headers["X-Offside-Decision"], "offside")
        self.assertEqual(headers["X-Offside-Line-X"], "42.7500")
        self.assertEqual(headers["X-Last-Defender"], "7")


if __name__ == "__main__":
    unittest.main()
