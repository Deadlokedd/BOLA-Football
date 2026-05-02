"""Verify clip save + preview after the MIME/serving fix."""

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


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_context(viewport={"width": 1400, "height": 900}).new_page()

        media_errors: list[str] = []
        console_logs: list[str] = []
        page.on(
            "console",
            lambda msg: console_logs.append(f"[{msg.type}] {msg.text}"),
        )
        page.on(
            "pageerror",
            lambda exc: console_logs.append(f"[pageerror] {exc}"),
        )

        page.goto("http://localhost:9094/arbitraje", wait_until="networkidle", timeout=60_000)
        page.wait_for_selector("text=CLIPS GUARDADOS", timeout=15_000)
        page.wait_for_timeout(3_000)

        def tiles() -> int:
            return page.evaluate(
                "() => [...document.querySelectorAll('div')].filter(e => { const s = getComputedStyle(e); return s.width==='56px'&&s.height==='56px'; }).length"
            )

        def video_state() -> dict:
            return page.evaluate(
                """() => {
                    const v = document.querySelector('video.arbitration-video-player');
                    if (!v) return {present: false};
                    return {
                        present: true,
                        src: v.currentSrc || v.src,
                        readyState: v.readyState,
                        networkState: v.networkState,
                        error: v.error ? v.error.code : null,
                    };
                }"""
            )

        before = tiles()
        print(f"tiles before save: {before}")
        initial_saved = _status()["live_buffer"]["saved_count"]
        print(f"status saved_count before: {initial_saved}")

        # Wait for buffer.
        while _status()["live_buffer"]["available_seconds"] < 10:
            time.sleep(1)

        page.get_by_text("GUARDAR CLIP", exact=True).click()
        page.wait_for_selector("text=GUARDANDO", timeout=5_000)

        # Wait saving done
        end = time.time() + 30
        while time.time() < end:
            if not _status()["live_buffer"]["saving"]:
                break
            time.sleep(0.25)
        status_after = _status()
        new_saved = status_after["live_buffer"]["saved_count"]
        latest = status_after["live_buffer"]["latest_saved_clip"]
        print(f"status saved_count after: {new_saved} latest={latest}")

        # Wait biblioteca to update.
        end = time.time() + 20
        while time.time() < end:
            if tiles() > before:
                break
            time.sleep(0.5)
        print(f"tiles after save: {tiles()}")

        page.wait_for_timeout(3_000)
        state = video_state()
        print(f"video state: {state}")

        # Probe video element by evaluating after 3s.
        page.wait_for_timeout(3_000)
        print(f"video state (+3s): {video_state()}")

        page.screenshot(path=str(CACHE / "16_after_mime_fix.png"), full_page=True)
        (CACHE / "16_console.txt").write_text("\n".join(console_logs), encoding="utf-8")
        browser.close()


if __name__ == "__main__":
    main()
