"""Focused test: existing clips pre-loaded, click save, watch biblioteca update."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


CACHE = Path("/home/alfre/universidad/lpro/LPRO-25_26/.cache/guardar_clip_verify")


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1400, "height": 900})
        page = context.new_page()

        page.goto("http://localhost:9094/arbitraje", wait_until="networkidle", timeout=60_000)
        page.wait_for_selector("text=CLIPS GUARDADOS", timeout=15_000)
        page.wait_for_timeout(5_000)  # let biblioteca hydrate

        before_tiles = page.evaluate(
            "() => [...document.querySelectorAll('div')].filter(e => { const s = getComputedStyle(e); return s.width==='56px'&&s.height==='56px'; }).length"
        )
        print(f"tiles before save: {before_tiles}")
        page.screenshot(path=str(CACHE / "08_before_save.png"), full_page=True)

        page.get_by_text("GUARDAR CLIP", exact=True).click()
        page.wait_for_selector("text=GUARDANDO", timeout=5_000)
        page.screenshot(path=str(CACHE / "09_during_save.png"), full_page=True)

        # Poll tile count each second for up to 15s after save finishes.
        # First wait for backend save to finish.
        deadline = time.time() + 20
        while time.time() < deadline:
            with urllib.request.urlopen("http://localhost:8003/status", timeout=5) as r:
                s = json.loads(r.read().decode())
            if not s["live_buffer"]["saving"]:
                break
            time.sleep(0.25)
        print(f"backend saving done: saved_count={s['live_buffer']['saved_count']} latest={s['live_buffer']['latest_saved_clip']}")

        # Now poll frontend tile count for up to 30s.
        for i in range(30):
            tiles = page.evaluate(
                "() => [...document.querySelectorAll('div')].filter(e => { const s = getComputedStyle(e); return s.width==='56px'&&s.height==='56px'; }).length"
            )
            pending = page.evaluate(
                "() => document.body.textContent.includes('GUARDANDO')"
            )
            print(f"t+{i}s: tiles={tiles} pending_label_visible={pending}")
            if tiles > before_tiles and not pending:
                page.screenshot(path=str(CACHE / f"10_after_save_at_t+{i}s.png"), full_page=True)
                break
            time.sleep(1.0)
        else:
            page.screenshot(path=str(CACHE / "10_after_save_timed_out.png"), full_page=True)

        # Select the newest tile (last one). Use a known clip filename.
        newest = s['live_buffer']['latest_saved_clip']
        print(f"selecting newest clip: {newest}")
        # Click the last-number tile.
        page.evaluate("""(tiles_count) => {
            const boxes = [...document.querySelectorAll('div')].filter(e => { const s = getComputedStyle(e); return s.width==='56px'&&s.height==='56px'; });
            if (boxes.length) boxes[boxes.length - 1].click();
        }""", 0)
        page.wait_for_timeout(2_000)
        page.screenshot(path=str(CACHE / "11_newest_selected.png"), full_page=True)

        video_src = page.locator("video.arbitration-video-player").get_attribute("src") or ""
        print(f"video src after selection: {video_src}")

        browser.close()


if __name__ == "__main__":
    main()
