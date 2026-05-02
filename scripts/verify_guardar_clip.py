"""Drive the arbitration page via Playwright to verify GUARDAR CLIP.

Takes screenshots at key moments and saves them to
``.cache/guardar_clip_verify/``. Also pokes the YouTube microservice
``/status`` endpoint to confirm buffer growth over time.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright


REFLEX_URL = "http://localhost:9094/arbitraje"
STATUS_URL = "http://localhost:8003/status"
CACHE_DIR = Path("/home/alfre/universidad/lpro/LPRO-25_26/.cache/guardar_clip_verify")


def _status() -> dict:
    with urllib.request.urlopen(STATUS_URL, timeout=5) as resp:
        return json.loads(resp.read().decode())


def _wait_buffer_at_least(target_seconds: float, timeout: float = 300.0) -> float:
    deadline = time.time() + timeout
    last = 0.0
    while time.time() < deadline:
        buf = _status().get("live_buffer", {})
        last = float(buf.get("available_seconds", 0.0))
        if last >= target_seconds:
            return last
        time.sleep(1.0)
    raise TimeoutError(f"buffer never reached {target_seconds}s (last={last}s)")


def _shot(page: Page, name: str) -> Path:
    out = CACHE_DIR / name
    page.screenshot(path=str(out), full_page=True)
    return out


def _click_guardar(page: Page) -> None:
    button = page.get_by_text("GUARDAR CLIP", exact=True)
    button.wait_for(state="visible", timeout=15_000)
    button.click()


def _wait_save_finished(timeout: float = 90.0) -> dict:
    """Poll /status until saving is false AND a new saved clip is reported."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        buf = _status().get("live_buffer", {})
        if not buf.get("saving") and buf.get("latest_saved_clip"):
            return buf
        time.sleep(0.5)
    raise TimeoutError("save did not finish in time")


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    events: list[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        events.append(line)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1400, "height": 900})
        page = context.new_page()

        log(f"navigating to {REFLEX_URL}")
        page.goto(REFLEX_URL, wait_until="networkidle", timeout=60_000)
        page.wait_for_selector("text=CLIPS GUARDADOS", timeout=20_000)
        _shot(page, "01_initial.png")

        buf0 = _status()["live_buffer"]
        log(f"initial buffer: available_seconds={buf0['available_seconds']} saved_count={buf0['saved_count']}")

        # ─── SAVE #1: short buffer (wait until ~30s available) ───────────
        target_short = 30.0
        log(f"waiting for buffer >= {target_short}s ...")
        short_available = _wait_buffer_at_least(target_short, timeout=120.0)
        log(f"buffer reached {short_available:.1f}s, clicking GUARDAR CLIP")
        before_saved = _status()["live_buffer"]["saved_count"]

        _click_guardar(page)
        # Capture 'GUARDANDO' state as quickly as possible.
        try:
            page.wait_for_selector("text=GUARDANDO", timeout=5_000)
            _shot(page, "02_saving_short_buffer.png")
            log("captured saving state (short buffer)")
        except Exception as exc:  # noqa: BLE001
            log(f"could not capture saving state: {exc}")

        saved = _wait_save_finished(timeout=90.0)
        assert saved["saved_count"] == before_saved + 1, (before_saved, saved)
        short_clip = saved["latest_saved_clip"]
        log(f"save #1 finished. latest_saved_clip={short_clip}")

        # Let the frontend pick up the new clip via live_sync (poll ~2s).
        page.wait_for_timeout(4_000)
        _shot(page, "03_after_short_save.png")

        # ─── SAVE #2: full buffer (>= 120s) ─────────────────────────────
        target_full = 118.0  # window_seconds is 120 — get close.
        log(f"waiting for buffer >= {target_full}s ... (this may take ~90s)")
        full_available = _wait_buffer_at_least(target_full, timeout=240.0)
        log(f"buffer reached {full_available:.1f}s, clicking GUARDAR CLIP")
        before_saved = _status()["live_buffer"]["saved_count"]

        _click_guardar(page)
        try:
            page.wait_for_selector("text=GUARDANDO", timeout=5_000)
            _shot(page, "04_saving_full_buffer.png")
            log("captured saving state (full buffer)")
        except Exception as exc:  # noqa: BLE001
            log(f"could not capture saving state (full): {exc}")

        saved = _wait_save_finished(timeout=120.0)
        assert saved["saved_count"] == before_saved + 1, (before_saved, saved)
        full_clip = saved["latest_saved_clip"]
        log(f"save #2 finished. latest_saved_clip={full_clip}")

        page.wait_for_timeout(4_000)
        _shot(page, "05_after_full_save.png")

        # ─── Select first clip and confirm preview shows ────────────────
        # The clip tiles are 56x56 squares; clicking one selects it.
        # We target by aria position via CSS — album hstack contains
        # square boxes with the filename encoded in its on_click handler.
        # Simplest: query all tile numbers (rendered text "1", "2", ...).
        log("attempting to select first clip tile (text='1')")
        try:
            first_tile = page.locator("text=1").first
            first_tile.click()
            page.wait_for_timeout(1500)
            _shot(page, "06_first_clip_selected.png")
            log("selected first clip, took screenshot")
        except Exception as exc:  # noqa: BLE001
            log(f"could not select first clip: {exc}")

        # Try to verify the <video> element is actually present and has src.
        try:
            video = page.locator("video.arbitration-video-player")
            video.wait_for(state="attached", timeout=5_000)
            src = video.get_attribute("src") or ""
            log(f"video element src={src!r}")
        except Exception as exc:  # noqa: BLE001
            log(f"no video element visible: {exc}")

        # ─── Final summary ──────────────────────────────────────────────
        final_status = _status()["live_buffer"]
        log(f"final library: saved_count={final_status['saved_count']} latest={final_status['latest_saved_clip']}")

        browser.close()

    # Persist log.
    (CACHE_DIR / "events.log").write_text("\n".join(events) + "\n", encoding="utf-8")
    # Also dump the current assets listing for reference.
    arbitraje_dir = Path("/home/alfre/universidad/lpro/LPRO-25_26/web/Web/assets/videos/arbitraje")
    listing = "\n".join(f"{f.name}  {f.stat().st_size}" for f in sorted(arbitraje_dir.glob("*.mp4")))
    (CACHE_DIR / "arbitraje_listing.txt").write_text(listing + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
