"""Fresh browser load: how many tiles appear after hydrate?"""

from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright


CACHE = Path("/home/alfre/universidad/lpro/LPRO-25_26/.cache/guardar_clip_verify")


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_context(viewport={"width": 1400, "height": 900}).new_page()
        page.goto("http://localhost:9094/arbitraje", wait_until="networkidle", timeout=60_000)
        page.wait_for_selector("text=CLIPS GUARDADOS", timeout=15_000)

        def tiles() -> int:
            return page.evaluate(
                "() => [...document.querySelectorAll('div')].filter(e => { const s = getComputedStyle(e); return s.width==='56px'&&s.height==='56px'; }).length"
            )

        for i in range(12):
            print(f"t+{i}s tiles={tiles()}")
            time.sleep(1)
        page.screenshot(path=str(CACHE / "15_fresh_load_after_consecutive.png"), full_page=True)
        browser.close()


if __name__ == "__main__":
    main()
