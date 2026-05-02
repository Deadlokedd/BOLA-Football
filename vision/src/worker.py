"""JSON-line worker used by web/vision_bridge."""

from __future__ import annotations

import json
import logging
import sys

from .app.bridge_runtime import VisionBridgeRuntime
from .app.logging import configure_logging


def main() -> None:
    configure_logging()
    runtime = VisionBridgeRuntime()
    log = logging.getLogger(__name__)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            response = runtime.handle_request(request)
        except Exception as exc:  # noqa: BLE001
            log.exception("Worker request failed")
            response = {
                "ok": False,
                "status": "error",
                "error": str(exc),
            }

        try:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except BrokenPipeError:
            break


if __name__ == "__main__":
    main()
