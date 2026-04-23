"""Two saves back-to-back (<60s idle) to confirm biblioteca populates within a live session."""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


CACHE = Path("/home/alfre/universidad/lpro/LPRO-25_26/.cache/guardar_clip_verify")


def _status() -> dict:
    with urllib.request.urlopen("http://localhost:8003/status", timeout=5) as r:
        return json.loads(r.read().decode())


def _wait_saving_done(deadline_s: float) -> dict:
    end = time.time() + deadline_s
    while time.time() < end:
        s = _status()
        if not s["live_buffer"]["saving"]:
            return s
        time.sleep(0.25)
    raise TimeoutError("save did not finish")


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1400, "height": 900})
        page = ctx.new_page()

        page.goto("http://localhost:9094/arbitraje", wait_until="networkidle", timeout=60_000)
        page.wait_for_selector("text=CLIPS GUARDADOS", timeout=15_000)
        # Wait for buffer to have some seconds.
        while _status()["live_buffer"]["available_seconds"] < 10:
            time.sleep(1)
        page.wait_for_timeout(4_000)

        before0 = _status()["live_buffer"]["saved_count"]
        print(f"initial saved_count={before0}")

        def tiles() -> int:
            return page.evaluate(
                "() => [...document.querySelectorAll('div')].filter(e => { const s = getComputedStyle(e); return s.width==='56px'&&s.height==='56px'; }).length"
            )

        print(f"tiles before save #1: {tiles()}")

        # SAVE #1
        page.get_by_text("GUARDAR CLIP", exact=True).click()
        page.wait_for_selector("text=GUARDANDO", timeout=5_000)
        _wait_saving_done(30)
        # Wait for biblioteca update
        deadline = time.time() + 15
        while time.time() < deadline:
            if tiles() >= 1:
                break
            time.sleep(0.5)
        print(f"tiles after save #1: {tiles()}")
        page.screenshot(path=str(CACHE / "12_tile_1_present.png"), full_page=True)

        # Idle 10s (well under WS timeout)
        time.sleep(10)
        print(f"tiles after 10s idle: {tiles()}")

        # SAVE #2
        page.get_by_text("GUARDAR CLIP", exact=True).click()
        page.wait_for_selector("text=GUARDANDO", timeout=5_000)
        _wait_saving_done(30)
        deadline = time.time() + 15
        while time.time() < deadline:
            if tiles() >= 2:
                break
            time.sleep(0.5)
        print(f"tiles after save #2: {tiles()}")
        page.screenshot(path=str(CACHE / "13_tile_2_present.png"), full_page=True)

        # Click the second tile
        page.evaluate("""() => {
            const boxes = [...document.querySelectorAll('div')].filter(e => { const s = getComputedStyle(e); return s.width==='56px'&&s.height==='56px'; });
            if (boxes.length >= 2) boxes[1].click();
        }""")
        page.wait_for_timeout(2_000)
        page.screenshot(path=str(CACHE / "14_second_tile_selected.png"), full_page=True)
        src = page.locator("video.arbitration-video-player").get_attribute("src") or ""
        print(f"video src after selecting 2nd tile: {src}")

        browser.close()


if __name__ == "__main__":
    main()
