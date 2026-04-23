"""Tests for the shared web-side vision bridge client."""

from __future__ import annotations

import base64
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from web.vision_bridge.client import VisionBridgeClient


class _FakeReadable:
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses

    def readline(self) -> str:
        if not self._responses:
            return ""
        return self._responses.pop(0)


class _FakeWritable:
    def __init__(self) -> None:
        self.buffer = io.StringIO()

    def write(self, value: str) -> int:
        return self.buffer.write(value)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class _FakeProcess:
    def __init__(self, response_payload: dict) -> None:
        self.stdin = _FakeWritable()
        self.stdout = _FakeReadable([json.dumps(response_payload) + "\n"])
        self._poll = None

    def poll(self):
        return self._poll

    def terminate(self) -> None:
        self._poll = 0

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        self._poll = 0
        return 0

    def kill(self) -> None:
        self._poll = -9


class VisionBridgeClientTest(unittest.TestCase):
    def test_client_round_trips_worker_request(self) -> None:
        image = np.full((24, 32, 3), 140, dtype=np.uint8)
        success, buffer = cv2.imencode(".jpg", image)
        self.assertTrue(success)
        response_payload = {
            "ok": True,
            "status": "ok",
            "image_b64": base64.b64encode(buffer.tobytes()).decode("ascii"),
        }

        fake_process = _FakeProcess(response_payload)
        with patch("web.vision_bridge.client.subprocess.Popen", return_value=fake_process):
            client = VisionBridgeClient()
            client._vision_root = ROOT / "vision"
            frame = np.full((10, 10, 3), 20, dtype=np.uint8)
            response = client.process_live_frame(frame, source_id="rtsp:test")

        self.assertEqual(response["status"], "ok")
        self.assertIsInstance(response["image"], np.ndarray)
        self.assertIn('"command": "process_live_frame"', fake_process.stdin.buffer.getvalue())

    def test_client_can_request_calibration_artifacts(self) -> None:
        response_payload = {
            "ok": True,
            "status": "ok",
            "artifacts_b64": {"homography_plane.jpg": "aG9tbw=="},
        }

        fake_process = _FakeProcess(response_payload)
        with patch("web.vision_bridge.client.subprocess.Popen", return_value=fake_process):
            client = VisionBridgeClient()
            client._vision_root = ROOT / "vision"
            response = client.get_source_calibration_artifacts(source_id="rtsp:test")

        self.assertEqual(response["status"], "ok")
        self.assertIn(
            '"command": "get_source_calibration_artifacts"',
            fake_process.stdin.buffer.getvalue(),
        )

    def test_client_can_reset_source_calibration(self) -> None:
        response_payload = {
            "ok": True,
            "status": "reset",
        }

        fake_process = _FakeProcess(response_payload)
        with patch("web.vision_bridge.client.subprocess.Popen", return_value=fake_process):
            client = VisionBridgeClient()
            client._vision_root = ROOT / "vision"
            response = client.reset_source_calibration(source_id="rtsp:test")

        self.assertEqual(response["status"], "reset")
        self.assertIn(
            '"command": "reset_source_calibration"',
            fake_process.stdin.buffer.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
