"""Process bridge used by web/ to talk to the vision worker."""

from __future__ import annotations

import atexit
import base64
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class VisionBridgeClient:
    """Thread-safe JSON-RPC client over a persistent vision worker process."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self._project_root = Path(__file__).resolve().parents[2]
        self._vision_root = Path(
            os.getenv("VISION_WORKDIR", self._project_root / "vision")
        ).resolve()
        self._python_executable = self._resolve_python_executable()
        self._jpeg_quality = int(os.getenv("VISION_BRIDGE_JPEG_QUALITY", "92"))
        self._allow_gui_if_needed = os.getenv("VISION_ALLOW_GUI_IF_NEEDED", "1") != "0"
        atexit.register(self.close)

    def close(self) -> None:
        """Terminate the worker process when this service exits."""
        with self._lock:
            process = self._process
            self._process = None

        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass

        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

    def process_live_frame(
        self,
        frame: np.ndarray,
        *,
        source_id: str,
        frame_id: int | None = None,
        captured_at: float | None = None,
        allow_gui_if_needed: bool | None = None,
    ) -> dict[str, Any]:
        """Process one live frame through the vision worker."""
        payload = {
            "command": "process_live_frame",
            "source_id": source_id,
            "frame_id": frame_id,
            "captured_at": captured_at,
            "allow_gui_if_needed": (
                self._allow_gui_if_needed
                if allow_gui_if_needed is None
                else bool(allow_gui_if_needed)
            ),
            "image_b64": self._encode_image(frame),
        }
        response = self._send_request(payload)
        response["image"] = self._decode_image(response.get("image_b64"))
        return response

    def bootstrap_live_source(
        self,
        *,
        source_id: str,
        frames: list[np.ndarray],
    ) -> dict[str, Any]:
        """Open the full calibration workflow for a live source."""
        payload = {
            "command": "bootstrap_live_source",
            "source_id": source_id,
            "frames_b64": [self._encode_image(frame) for frame in frames],
        }
        return self._send_request(payload)

    def get_source_calibration_status(self, *, source_id: str) -> dict[str, Any]:
        """Return whether a source already has reusable calibration data."""
        payload = {
            "command": "get_source_calibration_status",
            "source_id": source_id,
        }
        return self._send_request(payload)

    def warm_batch_pipeline(self) -> dict[str, Any]:
        """Preload the batch analysis pipeline inside the worker process."""
        return self._send_request({"command": "warm_batch_pipeline"})

    def get_source_calibration_artifacts(self, *, source_id: str) -> dict[str, Any]:
        """Return persisted calibration result images for a source."""
        payload = {
            "command": "get_source_calibration_artifacts",
            "source_id": source_id,
        }
        return self._send_request(payload)

    def reset_source_calibration(self, *, source_id: str) -> dict[str, Any]:
        """Delete persisted calibration data for a source."""
        payload = {
            "command": "reset_source_calibration",
            "source_id": source_id,
        }
        return self._send_request(payload)

    def analyze_video_frame(
        self,
        *,
        video_path: str,
        time_seconds: float,
        source_id: str | None = None,
        allow_gui_if_needed: bool | None = None,
    ) -> dict[str, Any]:
        """Analyze one video frame through the vision worker."""
        payload = {
            "command": "analyze_video_frame",
            "video_path": video_path,
            "time_seconds": float(time_seconds),
            "source_id": source_id,
            "allow_gui_if_needed": (
                self._allow_gui_if_needed
                if allow_gui_if_needed is None
                else bool(allow_gui_if_needed)
            ),
        }
        response = self._send_request(payload)
        response["annotated_frame"] = self._decode_image(
            response.get("annotated_frame_b64") or response.get("image_b64")
        )
        response["source_frame"] = self._decode_image(response.get("source_frame_b64"))
        response["image"] = response["annotated_frame"]
        response["birds_eye"] = self._decode_image(response.get("birds_eye_b64"))
        return response

    def _send_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for attempt in range(2):
                process = self._ensure_process()
                try:
                    if process.stdin is None or process.stdout is None:
                        raise RuntimeError("Vision worker pipes are not available.")
                    process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    process.stdin.flush()
                    raw_response = process.stdout.readline()
                except (BrokenPipeError, OSError):
                    self._restart_process()
                    if attempt == 0:
                        continue
                    raise RuntimeError("The vision worker pipe broke unexpectedly.")

                if not raw_response:
                    self._restart_process()
                    if attempt == 0:
                        continue
                    raise RuntimeError("The vision worker stopped responding.")

                response = json.loads(raw_response)
                if not response.get("ok", False) and attempt == 0:
                    status = response.get("status")
                    if status in {"worker_restarted", "restarting"}:
                        self._restart_process()
                        continue
                return response

        raise RuntimeError("The vision worker could not complete the request.")

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self._process is not None and self._process.poll() is None:
            return self._process
        self._process = subprocess.Popen(
            [
                str(self._python_executable),
                "-u",
                "-m",
                "vision.src.worker",
            ],
            cwd=str(self._project_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        return self._process

    def _restart_process(self) -> None:
        self.close()
        self._process = None

    def _resolve_python_executable(self) -> Path:
        configured = os.getenv("VISION_PYTHON_EXECUTABLE")
        candidates = [
            Path(configured).expanduser() if configured else None,
            self._project_root / ".venv" / "bin" / "python",
            self._project_root / ".venv" / "bin" / "python3",
            self._vision_root / "venv" / "bin" / "python",
            Path("/usr/bin/python3.10"),
            Path("/usr/bin/python3"),
        ]
        for candidate in candidates:
            if candidate is not None and candidate.exists():
                return candidate.absolute()
        return Path("python3")

    def _encode_image(self, image: np.ndarray) -> str:
        success, buffer = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality],
        )
        if not success:
            raise RuntimeError("Could not encode the frame for the vision worker.")
        return base64.b64encode(buffer.tobytes()).decode("ascii")

    def _decode_image(self, encoded: str | None) -> np.ndarray | None:
        if not encoded:
            return None
        buffer = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("Could not decode the image returned by the vision worker.")
        return image


_VISION_BRIDGE_SINGLETON: VisionBridgeClient | None = None
_VISION_BRIDGE_LOCK = threading.Lock()


def get_vision_bridge() -> VisionBridgeClient:
    """Return a lazily created process bridge shared within the service process."""
    global _VISION_BRIDGE_SINGLETON
    with _VISION_BRIDGE_LOCK:
        if _VISION_BRIDGE_SINGLETON is None:
            _VISION_BRIDGE_SINGLETON = VisionBridgeClient()
        return _VISION_BRIDGE_SINGLETON
