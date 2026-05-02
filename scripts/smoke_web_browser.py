#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from urllib.parse import urlparse
from urllib.error import URLError

import paho.mqtt.publish as publish
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / ".run" / "manual_validation"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_PATH = RESULT_DIR / "result.json"

BASE_URL = os.getenv("BROWSER_SMOKE_BASE_URL", "http://localhost:9094").rstrip("/")
RELAY_URL = os.getenv("YOUTUBE_SERVICE_URL", "http://localhost:8003").rstrip("/")
MQTT_HOST = os.getenv("MQTT_HOST", "localhost")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))


def get_json(url: str) -> dict[str, object]:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def get_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")


def wait_for_backend(
    description: str,
    predicate,
    url: str,
    *,
    timeout: float = 180.0,
    interval: float = 1.0,
) -> dict[str, object]:
    deadline = time.time() + timeout
    last_payload: dict[str, object] | None = None
    last_error: str | None = None
    while time.time() < deadline:
        try:
            last_payload = get_json(url)
            last_error = None
        except URLError as exc:
            last_error = str(exc)
            time.sleep(interval)
            continue
        if predicate(last_payload):
            return last_payload
        time.sleep(interval)
    if last_error is not None:
        raise TimeoutException(
            f"Timeout esperando {description}. Último error: {last_error}. "
            f"Último payload: {last_payload}"
        )
    raise TimeoutException(
        f"Timeout esperando {description}. Último payload: {last_payload}"
    )


def wait_for_text(driver: webdriver.Firefox, text: str, *, timeout: float = 60.0):
    return WebDriverWait(driver, timeout).until(
        EC.presence_of_element_located(
            (By.XPATH, f"//*[contains(normalize-space(.), \"{text}\")]")
        )
    )


def wait_for_clickable(
    driver: webdriver.Firefox, text: str, *, timeout: float = 60.0
):
    return WebDriverWait(driver, timeout).until(
        EC.element_to_be_clickable(
            (
                By.XPATH,
                "//button[contains(normalize-space(.), "
                f"\"{text}\")] | //*[@role='tab'][contains(normalize-space(.), \"{text}\")]",
            )
        )
    )


def click_button(driver: webdriver.Firefox, text: str, *, timeout: float = 60.0) -> None:
    button = wait_for_clickable(driver, text, timeout=timeout)
    driver.execute_script(
        "arguments[0].scrollIntoView({block: 'center', inline: 'center'});",
        button,
    )
    button.click()


def navigate_to_page(
    driver: webdriver.Firefox,
    label: str,
    path: str,
    *,
    timeout: float = 60.0,
) -> None:
    current_path = urlparse(driver.current_url).path or "/"
    if current_path == path:
        return
    link = WebDriverWait(driver, timeout).until(
        EC.element_to_be_clickable((By.XPATH, f'//a[@href="{path}"]'))
    )
    driver.execute_script(
        "arguments[0].scrollIntoView({block: 'center', inline: 'center'});",
        link,
    )
    link.click()
    WebDriverWait(driver, timeout).until(
        lambda d: (urlparse(d.current_url).path or "/") == path
    )
    wait_for_text(driver, label, timeout=timeout)


def save_screenshot(driver: webdriver.Firefox, name: str) -> str:
    path = RESULT_DIR / f"{name}.png"
    driver.save_screenshot(str(path))
    return str(path)


def resolve_firefox_binary() -> str:
    candidates = [
        os.getenv("FIREFOX_BINARY"),
        "/snap/firefox/current/usr/lib/firefox/firefox",
        "/usr/lib/firefox/firefox",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError(
        "No se encontró un binario válido de Firefox. Exporta FIREFOX_BINARY."
    )


def resolve_geckodriver() -> str:
    candidates = [
        os.getenv("GECKODRIVER"),
        "/snap/bin/geckodriver",
        "/usr/bin/geckodriver",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise RuntimeError("No se encontró geckodriver. Exporta GECKODRIVER.")


def build_driver() -> webdriver.Firefox:
    options = Options()
    options.binary_location = resolve_firefox_binary()
    options.add_argument("-headless")
    service = Service(resolve_geckodriver())
    driver = webdriver.Firefox(service=service, options=options)
    driver.set_page_load_timeout(60)
    driver.set_window_size(1600, 1400)
    return driver


def validate_endpoints(results: dict[str, object]) -> None:
    status = get_json(f"{RELAY_URL}/status")
    webrtc_html = get_text(str(status["preview_webrtc_url"]))
    with urllib.request.urlopen(str(status["preview_mjpeg_url"]), timeout=10) as response:
        mjpeg_prefix = response.read(128)[:32].decode("latin1", errors="replace")

    results["endpoint_checks"] = {
        "preview_webrtc_url": status["preview_webrtc_url"],
        "preview_mjpeg_url": status["preview_mjpeg_url"],
        "webrtc_html_nonempty": bool(webrtc_html.strip()),
        "mjpeg_prefix": mjpeg_prefix,
    }


def validate_home(driver: webdriver.Firefox, results: dict[str, object]) -> None:
    driver.get(f"{BASE_URL}/")
    for label in ("Calibración", "Arbitraje"):
        wait_for_text(driver, label)

    calibration_link = WebDriverWait(driver, 60).until(
        EC.element_to_be_clickable((By.XPATH, '//a[@href="/calibracion"]'))
    )
    calibration_link.click()
    WebDriverWait(driver, 60).until(
        lambda d: (urlparse(d.current_url).path or "/") == "/calibracion"
    )
    wait_for_text(driver, "Preview de cámara")

    driver.get(f"{BASE_URL}/")
    arbitration_link = WebDriverWait(driver, 60).until(
        EC.element_to_be_clickable((By.XPATH, '//a[@href="/directo"]'))
    )
    arbitration_link.click()
    WebDriverWait(driver, 60).until(
        lambda d: (urlparse(d.current_url).path or "/") == "/directo"
    )
    wait_for_text(driver, "Directo")
    results.setdefault("screenshots", {})["home"] = save_screenshot(driver, "01_home")


def validate_streaming(driver: webdriver.Firefox, results: dict[str, object]) -> None:
    navigate_to_page(driver, "Directo", "/directo")
    click_button(driver, "Streaming")
    wait_for_text(driver, "Directo en vivo")
    wait_for_text(driver, "Stream por WebRTC")
    iframe = WebDriverWait(driver, 60).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "iframe"))
    )
    iframe_src = iframe.get_attribute("src") or ""
    if "/video/" not in iframe_src:
        raise RuntimeError(f"El preview principal no apunta a WebRTC: {iframe_src}")

    click_button(driver, "Iniciar streaming")
    running_status = wait_for_backend(
        "arranque del streaming",
        lambda payload: bool(payload.get("running"))
        and bool(payload.get("ffmpeg_running"))
        and int(payload.get("frames_sent", 0)) > 0,
        f"{RELAY_URL}/status",
    )
    processed_status = wait_for_backend(
        "procesado de frames",
        lambda payload: int(payload.get("frames_processed", 0)) > 0,
        f"{RELAY_URL}/status",
    )

    results["streaming"] = {
        "iframe_src": iframe_src,
        "running": running_status["running"],
        "ffmpeg_running": running_status["ffmpeg_running"],
        "frames_sent": running_status["frames_sent"],
        "frames_processed": processed_status["frames_processed"],
    }
    results.setdefault("screenshots", {})["streaming"] = save_screenshot(
        driver, "02_streaming"
    )


def validate_calibration(driver: webdriver.Firefox, results: dict[str, object]) -> None:
    navigate_to_page(driver, "Calibración", "/calibracion")
    wait_for_text(driver, "Preview de cámara")
    click_button(driver, "INICIAR CALIBRACIÓN")

    calibration_status = wait_for_backend(
        "calibración completa",
        lambda payload: payload.get("status") == "calibrated"
        and bool(payload.get("result_images")),
        f"{RELAY_URL}/calibration/status",
        timeout=240.0,
        interval=2.0,
    )

    results["calibration"] = calibration_status
    results.setdefault("screenshots", {})["calibration"] = save_screenshot(
        driver, "03_calibration"
    )


def validate_arbitration(driver: webdriver.Firefox, results: dict[str, object]) -> None:
    navigate_to_page(driver, "Directo", "/directo")
    click_button(driver, "Arbitraje")
    wait_for_text(driver, "Guardar 2 min")
    previous_clip = str(get_json(f"{RELAY_URL}/status")["live_buffer"]["latest_saved_clip"])
    click_button(driver, "Guardar 2 min")

    clip_status = wait_for_backend(
        "clip de arbitraje guardado",
        lambda payload: bool(payload.get("live_buffer", {}).get("latest_saved_clip"))
        and payload.get("live_buffer", {}).get("latest_saved_clip") != previous_clip,
        f"{RELAY_URL}/status",
        timeout=240.0,
        interval=2.0,
    )
    saved_clip = str(clip_status["live_buffer"]["latest_saved_clip"])

    player = WebDriverWait(driver, 120).until(
        EC.presence_of_element_located(
            (
                By.CSS_SELECTOR,
                'video[data-arbitration-player="true"], video[src*="/videos/"]',
            )
        )
    )
    WebDriverWait(driver, 120).until(lambda _: bool(player.get_attribute("src")))
    driver.execute_script(
        """(() => {
            const player = document.querySelector('video[data-arbitration-player="true"], video[src*="/videos/"]');
            if (player) {
                player.currentTime = Math.min(1.0, player.duration || 1.0);
            }
        })()"""
    )
    time.sleep(1.5)
    click_button(driver, "Analizar frame")
    WebDriverWait(driver, 240).until(
        lambda d: len(d.find_elements(By.XPATH, "//img[starts-with(@src, 'data:image')]"))
        >= 1
    )
    body_text = driver.find_element(By.TAG_NAME, "body").text
    if "Análisis de fuera de juego completado." not in body_text:
        raise RuntimeError("El análisis de arbitraje no completó correctamente.")

    results["arbitration"] = {
        "latest_saved_clip": saved_clip,
        "player_src": player.get_attribute("src"),
        "annotated_images": len(
            driver.find_elements(By.XPATH, "//img[starts-with(@src, 'data:image')]")
        ),
    }
    results.setdefault("screenshots", {})["arbitration"] = save_screenshot(
        driver, "04_arbitration"
    )


def validate_graph(driver: webdriver.Firefox, results: dict[str, object]) -> None:
    publish.single(
        topic="graph/data",
        payload=json.dumps({"time": "11:40:00", "value": 9}),
        hostname=MQTT_HOST,
        port=MQTT_PORT,
    )
    navigate_to_page(driver, "Directo", "/directo")
    click_button(driver, "Gráfica")
    wait_for_text(driver, "Players Offside")
    wait_for_text(driver, "9")
    results["graph"] = {"published_value": 9}
    results.setdefault("screenshots", {})["graph"] = save_screenshot(driver, "05_graph")


def main() -> int:
    results: dict[str, object] = {}
    driver: webdriver.Firefox | None = None
    try:
        validate_endpoints(results)
        driver = build_driver()
        validate_home(driver, results)
        validate_streaming(driver, results)
        validate_calibration(driver, results)
        validate_arbitration(driver, results)
        validate_graph(driver, results)
        RESULT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2))
        return 0
    except Exception as exc:  # noqa: BLE001
        failure = {
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        if driver is not None:
            failure["failure_screenshot"] = save_screenshot(driver, "failure")
        RESULT_PATH.write_text(json.dumps(failure, indent=2), encoding="utf-8")
        print(json.dumps(failure, indent=2))
        return 1
    finally:
        if driver is not None:
            driver.quit()


if __name__ == "__main__":
    sys.exit(main())
