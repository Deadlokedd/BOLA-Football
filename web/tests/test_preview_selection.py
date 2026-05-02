from __future__ import annotations

import unittest

from web.Web.BOLA.formatters import (
    resolve_calibration_preview,
    resolve_live_preview_urls,
)
from web.contracts import CalibrationStatusResponse, RelayStatusResponse


class PreviewSelectionTest(unittest.TestCase):
    def test_live_preview_prefers_webrtc_and_keeps_mjpeg_fallback(self) -> None:
        relay_status = RelayStatusResponse(
            preview_webrtc_url="http://localhost:8889/video/",
            preview_mjpeg_url="http://localhost:8003/preview.mjpg",
        )

        webrtc_url, mjpeg_url = resolve_live_preview_urls(
            relay_status,
            default_webrtc_url="http://fallback/webrtc/",
            default_mjpeg_url="http://fallback/mjpeg",
        )

        self.assertEqual(webrtc_url, "http://localhost:8889/video/")
        self.assertEqual(mjpeg_url, "http://localhost:8003/preview.mjpg")

    def test_live_preview_keeps_blank_webrtc_when_service_reports_only_mjpeg(self) -> None:
        relay_status = RelayStatusResponse(
            preview_backend="mjpeg",
            preview_mjpeg_url="http://localhost:8003/preview.mjpg",
        )

        webrtc_url, mjpeg_url = resolve_live_preview_urls(
            relay_status,
            default_webrtc_url="http://fallback/webrtc/",
            default_mjpeg_url="http://fallback/mjpeg",
        )

        self.assertEqual(webrtc_url, "")
        self.assertEqual(mjpeg_url, "http://localhost:8003/preview.mjpg")

    def test_calibration_prefers_live_preview_over_frozen_image(self) -> None:
        relay_status = RelayStatusResponse(
            preview_webrtc_url="http://localhost:8889/video/",
            preview_mjpeg_url="http://localhost:8003/preview.mjpg",
        )
        calibration_status = CalibrationStatusResponse(
            status="calibrating",
            frozen_preview_url="http://localhost:8003/preview/frozen.jpg?seq=7",
        )

        preview_kind, preview_url = resolve_calibration_preview(
            relay_status,
            calibration_status,
            default_webrtc_url="http://fallback/webrtc/",
            default_mjpeg_url="http://fallback/mjpeg",
        )

        self.assertEqual(preview_kind, "webrtc")
        self.assertEqual(
            preview_url,
            "http://localhost:8889/video/",
        )

    def test_calibration_falls_back_to_mjpeg_when_webrtc_missing(self) -> None:
        relay_status = RelayStatusResponse(preview_mjpeg_url="http://localhost:8003/preview.mjpg")
        calibration_status = CalibrationStatusResponse(status="uncalibrated")

        preview_kind, preview_url = resolve_calibration_preview(
            relay_status,
            calibration_status,
            default_webrtc_url="",
            default_mjpeg_url="http://fallback/mjpeg",
        )

        self.assertEqual(preview_kind, "mjpeg")
        self.assertEqual(preview_url, "http://localhost:8003/preview.mjpg")

    def test_calibration_uses_frozen_image_when_no_live_preview_exists(self) -> None:
        calibration_status = CalibrationStatusResponse(
            status="calibrating",
            frozen_preview_url="http://localhost:8003/preview/frozen.jpg?seq=7",
        )

        preview_kind, preview_url = resolve_calibration_preview(
            None,
            calibration_status,
            default_webrtc_url="",
            default_mjpeg_url="",
        )

        self.assertEqual(preview_kind, "image")
        self.assertEqual(
            preview_url,
            "http://localhost:8003/preview/frozen.jpg?seq=7",
        )


if __name__ == "__main__":
    unittest.main()
