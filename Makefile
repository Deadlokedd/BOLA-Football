PYTHON ?= python3
WEB_PYTHON ?= ./.venv/bin/python
VISION_PYTHON ?= ./vision/venv/bin/python

.PHONY: clean-runtime clean-results clean-web-build clean-all test test-web test-vision check-imports smoke-bridge preflight smoke-web-browser

clean-runtime:
	./scripts/clean_local_artifacts.sh runtime

clean-results:
	./scripts/clean_local_artifacts.sh results

clean-web-build:
	./scripts/clean_local_artifacts.sh web-build

clean-all:
	./scripts/clean_local_artifacts.sh all

test:
	$(PYTHON) -m pytest vision/tests web/tests

test-web:
	$(WEB_PYTHON) -m unittest discover -s web/tests -v

test-vision:
	QT_QPA_PLATFORM=offscreen $(VISION_PYTHON) -m pytest vision/tests -q

check-imports:
	$(PYTHON) - <<'PY'
import importlib

for module_name in (
    "mqtt.mqtt_broker",
    "vision.src.worker",
    "web.vision_bridge.client",
    "web.microservicio_upload.upload",
    "web.microservicio_Timecutter.timecutter",
    "web.microservicio_youtube.main",
):
    importlib.import_module(module_name)
    print(f"import ok: {module_name}")
PY

smoke-bridge:
	$(PYTHON) - <<'PY'
from web.vision_bridge import VisionBridgeClient

client = VisionBridgeClient()
print("vision bridge client ready:", client._python_executable)
client.close()
PY

preflight:
	./run_all.sh --preflight-only

smoke-web-browser:
	./scripts/smoke_web_browser.sh
