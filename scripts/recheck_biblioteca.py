"""Quick recheck: does biblioteca render saved clips after a fresh page load?"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


CACHE_DIR = Path("/home/alfre/universidad/lpro/LPRO-25_26/.cache/guardar_clip_verify")


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1400, "height": 900})
        page = context.new_page()

        page.goto("http://localhost:9094/arbitraje", wait_until="networkidle", timeout=60_000)
        page.wait_for_selector("text=CLIPS GUARDADOS", timeout=15_000)
        # Give live_sync a couple of ticks to hydrate biblioteca.
        page.wait_for_timeout(6_000)
        page.screenshot(path=str(CACHE_DIR / "07_recheck_biblioteca.png"), full_page=True)

        # Dump the DOM around CLIPS GUARDADOS so we can see exactly what's there.
        container_html = page.evaluate(
            """() => {
                const label = [...document.querySelectorAll('*')]
                    .find(el => el.textContent === 'CLIPS GUARDADOS');
                if (!label) return 'LABEL_NOT_FOUND';
                const card = label.closest('.rt-VStackBase,.rt-Flex,div[class*="flex"]') || label.parentElement.parentElement;
                return card ? card.outerHTML.substring(0, 4000) : 'NO_PARENT';
            }"""
        )
        (CACHE_DIR / "07_biblioteca_dom.html").write_text(container_html, encoding="utf-8")

        # Also: count interactive 56x56 tile-like boxes (clip squares).
        tile_count = page.evaluate(
            """() => {
                const candidates = [...document.querySelectorAll('div')]
                    .filter(el => {
                        const cs = getComputedStyle(el);
                        return cs.width === '56px' && cs.height === '56px';
                    });
                return candidates.length;
            }"""
        )
        print(f"56x56 tile elements: {tile_count}")

        # Also check via status what library shows.
        with urllib.request.urlopen("http://localhost:8003/status", timeout=5) as resp:
            st = json.loads(resp.read().decode())
        print("status.live_buffer.saved_count:", st["live_buffer"]["saved_count"])

        browser.close()


if __name__ == "__main__":
    main()
