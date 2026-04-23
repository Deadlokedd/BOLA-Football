from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from web.microservicio_youtube.models import RelaySettings
from web.microservicio_youtube.service import YouTubeRelayService


class _FakeLiveBuffer:
    def __init__(self, project_root) -> None:
        del project_root

    def status(self) -> dict[str, object]:
        return {
            "enabled": True,
            "category": "directo",
            "saved_category": "arbitraje",
            "latest_clip": "",
            "latest_saved_clip": "",
            "segment_count": 0,
            "published_count": 0,
            "saved_count": 0,
            "saving": False,
            "save_error": "",
            "pending_segments": 0,
            "window_seconds": 120,
            "available_seconds": 0.0,
            "dropped_frames": 0,
            "public_clip_enabled": False,
        }

    def stop(self) -> None:
        return None


class _FakeWritable:
    def write(self, payload: bytes) -> int:
        return len(payload)

    def close(self) -> None:
        return None


class _FakeFFmpegProcess:
    def __init__(self) -> None:
        self.stdin = _FakeWritable()

    def poll(self):
        return None


class RelayStatusContractTest(unittest.TestCase):
    def test_status_exposes_webrtc_and_throttle_fields(self) -> None:
        settings = RelaySettings(
            media_webrtc_base_url="http://localhost:8889",
            media_stream_path="video",
            vision_live_max_process_fps=5.0,
            preview_encode_fps=4.0,
        )

        with patch("web.microservicio_youtube.service.RollingLiveBuffer", _FakeLiveBuffer), patch(
            "web.microservicio_youtube.service.VisionBridgeClient",
            return_value=MagicMock(),
        ), patch.object(
            YouTubeRelayService,
            "_webrtc_preview_is_available",
            return_value=True,
        ):
            service = YouTubeRelayService(settings)
            status = service.status()

        self.assertEqual(status.preview_webrtc_url, "http://localhost:8889/video/")
        self.assertEqual(status.preview_mjpeg_url, "http://localhost:8003/preview.mjpg")
        self.assertEqual(status.preview_backend, "webrtc")
        self.assertEqual(status.processor_target_fps, 5.0)
        self.assertEqual(status.preview_target_fps, 4.0)
        self.assertFalse(status.ffmpeg_running)
        self.assertFalse(status.live_buffer.public_clip_enabled)

    def test_write_to_ffmpeg_clears_stale_runtime_error_after_success(self) -> None:
        with patch("web.microservicio_youtube.service.RollingLiveBuffer", _FakeLiveBuffer), patch(
            "web.microservicio_youtube.service.VisionBridgeClient",
            return_value=MagicMock(),
        ):
            service = YouTubeRelayService(RelaySettings(youtube_stream_key="valid-key"))
            service.ffmpeg_process = _FakeFFmpegProcess()
            service.last_error = "Error enviando frame a FFmpeg: [Errno 32] Broken pipe"

            written = service._write_to_ffmpeg(np.zeros((4, 4, 3), dtype=np.uint8))

        self.assertTrue(written)
        self.assertEqual(service.last_error, "")

    def test_status_falls_back_to_mjpeg_when_webrtc_is_unavailable(self) -> None:
        settings = RelaySettings(
            source_rtsp="rtsp://localhost:8554/video",
            media_webrtc_base_url="http://localhost:8889",
        )

        with patch("web.microservicio_youtube.service.RollingLiveBuffer", _FakeLiveBuffer), patch(
            "web.microservicio_youtube.service.VisionBridgeClient",
            return_value=MagicMock(),
        ), patch.object(
            YouTubeRelayService,
            "_webrtc_preview_is_available",
            return_value=False,
        ):
            service = YouTubeRelayService(settings)
            status = service.status()

        self.assertEqual(status.preview_backend, "mjpeg")
        self.assertEqual(status.preview_webrtc_url, "")
        self.assertEqual(status.preview_url, "http://localhost:8003/preview.mjpg")

    def test_status_falls_back_to_mjpeg_for_file_sources(self) -> None:
        settings = RelaySettings(
            source_rtsp="/tmp/local-source.mp4",
            media_webrtc_base_url="http://localhost:8889",
        )

        with patch("web.microservicio_youtube.service.RollingLiveBuffer", _FakeLiveBuffer), patch(
            "web.microservicio_youtube.service.VisionBridgeClient",
            return_value=MagicMock(),
        ):
            service = YouTubeRelayService(settings)
            status = service.status()

        self.assertEqual(status.preview_backend, "mjpeg")
        self.assertEqual(status.preview_webrtc_url, "")
        self.assertEqual(status.preview_mjpeg_url, "http://localhost:8003/preview.mjpg")

    def test_service_resets_persisted_calibration_once_per_source_on_startup(self) -> None:
        bridge = MagicMock()
        settings = RelaySettings(vision_source_id="rtsp:test")

        with patch("web.microservicio_youtube.service.RollingLiveBuffer", _FakeLiveBuffer), patch(
            "web.microservicio_youtube.service.VisionBridgeClient",
            return_value=bridge,
        ):
            service = YouTubeRelayService(settings)
            service._maybe_reset_source_calibration_cache("rtsp:test")
            service._maybe_reset_source_calibration_cache("rtsp:test")

        bridge.reset_source_calibration.assert_called_once_with(source_id="rtsp:test")

    def test_calibration_status_loads_persisted_artifacts_from_bridge(self) -> None:
        bridge = MagicMock()
        bridge.get_source_calibration_status.return_value = {
            "status": "calibrated",
            "source_id": "rtsp:test",
        }
        bridge.get_source_calibration_artifacts.return_value = {
            "status": "ok",
            "artifacts_b64": {
                "homography_plane.jpg": "aG9tb2dyYXBoeQ==",
                "teams_cluster.jpg": "Y2x1c3RlcnM=",
            },
        }
        settings = RelaySettings(
            vision_source_id="rtsp:test",
            listen_port=8123,
        )

        with patch("web.microservicio_youtube.service.RollingLiveBuffer", _FakeLiveBuffer), patch(
            "web.microservicio_youtube.service.VisionBridgeClient",
            return_value=bridge,
        ):
            service = YouTubeRelayService(settings)
            service._admin_bridge_ready = True
            service.calibration_updated_at = 123.0
            status = service.calibration_status()

        bridge.get_source_calibration_artifacts.assert_called_once_with(source_id="rtsp:test")
        self.assertEqual(
            status.result_images["homography_plane"],
            "http://localhost:8123/calibration/result/homography_plane.jpg?t=123000",
        )
        self.assertEqual(
            status.result_images["teams_cluster"],
            "http://localhost:8123/calibration/result/teams_cluster.jpg?t=123000",
        )


if __name__ == "__main__":
    unittest.main()
