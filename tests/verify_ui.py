"""Headless verification of the Monguno digital twin UI.

Drives the real page in Chromium: captures console/page errors, asserts the
DOM contract the 3D scene and charts depend on, exercises the what-if sliders
and the actuator path, and writes screenshots for visual review.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "http://127.0.0.1:8077"
OUT = Path(__file__).resolve().parent / "shots"
OUT.mkdir(exist_ok=True)

console_errors: list[str] = []
page_errors: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    return ok


results: list[bool] = []


def analyse_png(path: Path) -> dict:
    """Colour variety + lit-pixel share of a rendered PNG."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    w, h = img.size
    arr = np.asarray(img).reshape(-1, 3)
    buckets = len(np.unique(arr // 16, axis=0))
    lit = float((arr.sum(axis=1) > 30).mean()) * 100
    return {"w": w, "h": h, "buckets": int(buckets), "litPct": round(lit, 1)}


def run() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            return _verify(browser)
        finally:
            browser.close()


def _verify(browser) -> int:
    if True:
        page = browser.new_page(viewport={"width": 1600, "height": 1000})

        page.on("console", lambda m: console_errors.append(f"{m.type}: {m.text}")
                if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        page.goto(BASE, wait_until="load")
        # The app polls every second, so "networkidle" never fires.
        page.wait_for_function(
            "() => { const h = document.getElementById('m-hero');"
            " return h && h.textContent.trim() !== '\\u2014'; }",
            timeout=20000,
        )
        # The boot sequence draws the forecast chart then the what-if chart;
        # wait for both to be in the DOM before sampling anything.
        page.wait_for_function(
            "() => document.querySelectorAll('#forecast-chart svg path[stroke]').length >= 1"
            " && document.querySelectorAll('#whatif-chart svg path[stroke]').length >= 2",
            timeout=30000,
        )
        page.wait_for_timeout(1200)

        print("\n-- boot --")
        results.append(check("page title", "Digital Twin" in page.title(), page.title()))
        results.append(check("no uncaught page errors", not page_errors, "; ".join(page_errors[:3])))
        results.append(check("no console errors", not console_errors, "; ".join(console_errors[:3])))
        results.append(check("no boot error banner",
                             page.locator("text=Digital twin failed to start").count() == 0))

        print("\n-- 3D scene --")
        canvas = page.locator("#twin-canvas")
        box = canvas.bounding_box()
        results.append(check("canvas has layout", bool(box), str(box)))
        gl_ok = page.evaluate(
            "() => { const c = document.getElementById('twin-canvas');"
            " const gl = c.getContext('webgl2') || c.getContext('webgl');"
            " return gl ? !gl.isContextLost() : false; }"
        )
        results.append(check("webgl context alive", gl_ok))
        page.screenshot(path=str(OUT / "01-full.png"), full_page=True)
        canvas.screenshot(path=str(OUT / "02-twin.png"))
        # The drawing buffer is transient (preserveDrawingBuffer is false), so
        # judge the scene from the composited canvas screenshot instead.
        scene = analyse_png(OUT / "02-twin.png")
        print(f"     {scene}")
        results.append(check("scene rendered (colour variety)", scene["buckets"] > 20,
                             f"{scene['buckets']} colour buckets"))
        results.append(check("scene non-blank (lit pixels)", scene["litPct"] > 5,
                             f"{scene['litPct']:.1f}% of {scene['w']}x{scene['h']}"))

        print("\n-- telemetry --")
        moisture = page.locator("#m-hero").inner_text() if page.locator("#m-hero").count() else ""
        print(f"     hero moisture = {moisture!r}")
        results.append(check("hero moisture populated", moisture.strip() not in ("", "—", "--")))
        badge = page.locator("#gate-badge").inner_text().replace("\n", " ")
        print(f"     gate badge = {badge!r}")
        results.append(check("gate badge shows state", len(badge) > 4, badge))

        print("\n-- forecast chart --")
        fc = page.evaluate(
            "() => { const svg = document.querySelector('#forecast-chart svg');"
            " if (!svg) return null;"
            " const paths = svg.querySelectorAll('path[stroke]');"
            " const d = paths[0] ? paths[0].getAttribute('d') : '';"
            " const xs = (d.match(/[ML](-?[0-9.]+),/g) || []);"
            " return { paths: paths.length, areaWashes: svg.querySelectorAll('path[fill-opacity]').length,"
            "   gridlines: svg.querySelectorAll('line[stroke]').length,"
            "   endMarkers: svg.querySelectorAll('circle').length,"
            "   distinctX: new Set(xs).size,"
            "   width: svg.getAttribute('viewBox') }; }"
        )
        results.append(check("forecast svg present", fc is not None))
        if fc:
            print(f"     {fc}")
            results.append(check("forecast has one series path", fc["paths"] == 1, str(fc["paths"])))
            results.append(check("forecast has area wash", fc["areaWashes"] >= 1, str(fc["areaWashes"])))
            results.append(check("forecast has gridlines", fc["gridlines"] >= 4, str(fc["gridlines"])))
            results.append(check("forecast has end markers", fc["endMarkers"] >= 2, str(fc["endMarkers"])))
            results.append(check("forecast x-axis spans the horizon", fc["distinctX"] > 50,
                                 f"{fc['distinctX']} distinct x positions"))
        rows = page.locator("#forecast-table tbody tr").count()
        results.append(check("forecast table has 96 rows", rows == 96, str(rows)))

        print("\n-- what-if engine --")
        before = page.evaluate(
            "() => [...document.querySelectorAll('#whatif-chart svg path[stroke]')]"
            ".map(p => p.getAttribute('d'))"
        )
        page.locator("#w-temp").fill("14")
        page.locator("#w-hum").fill("-25")
        page.locator("#w-pre").check()
        # Wait for the round trip rather than a fixed sleep: the server runs two
        # 96-step LSTM rollouts, and the page's own replay polling competes for
        # the same CPU, so a fixed wait can expire before the chart repaints.
        reprojected = False
        try:
            with page.expect_response(
                lambda r: r.url.endswith("/api/whatif") and r.request.method == "POST",
                timeout=30000,
            ):
                page.locator("#btn-whatif").click()
            page.wait_for_function(
                "([prev]) => { const now = [...document.querySelectorAll("
                "'#whatif-chart svg path[stroke]')].map(p => p.getAttribute('d'));"
                " return JSON.stringify(now) !== JSON.stringify(prev); }",
                arg=before,
                timeout=15000,
            )
            reprojected = True
        except PlaywrightTimeoutError:
            reprojected = False
        after = page.evaluate(
            "() => [...document.querySelectorAll('#whatif-chart svg path[stroke]')]"
            ".map(p => p.getAttribute('d'))"
        )
        results.append(check("what-if reprojects on slider change",
                             reprojected and before != after))
        wx = page.evaluate(
            "() => { const d = document.querySelector('#whatif-chart svg path[stroke]').getAttribute('d');"
            " return new Set((d.match(/[ML](-?[0-9.]+),/g) || [])).size; }"
        )
        results.append(check("what-if x-axis spans the horizon", wx > 50, f"{wx} distinct x positions"))
        legend = page.locator("#whatif-legend").inner_text().replace("\n", " | ")
        print(f"     legend = {legend!r}")
        results.append(check("what-if legend names both series",
                             "Baseline" in legend and "Scenario" in legend))
        page.locator("#whatif-chart").screenshot(path=str(OUT / "03-whatif.png"))

        print("\n-- actuators --")
        page.locator("#btn-play").click()          # pause the live replay
        page.wait_for_timeout(300)
        page.locator("#btn-step").click()
        page.wait_for_timeout(1200)
        mqtt_lines = page.locator(".mqtt-line").count()
        results.append(check("mqtt journal has packets", mqtt_lines > 0, f"{mqtt_lines} lines"))
        topics = page.evaluate(
            "() => [...document.querySelectorAll('.mqtt-topic')].map(e => e.textContent)"
        )
        print(f"     topics = {topics[:4]}")
        results.append(check("packets carry actuator topics",
                             any("actuator" in t for t in topics)))

        print("\n-- event log --")
        events = page.evaluate(
            "() => [...document.querySelectorAll('#events li')].map(li => li.innerText.replace(/\\n/g, ' '))"
        )
        print(f"     {events[:4]}")
        results.append(check("event log populated", len(events) > 0, f"{len(events)} entries"))

        print("\n-- responsive --")
        page.set_viewport_size({"width": 900, "height": 1000})
        page.wait_for_timeout(800)
        page.screenshot(path=str(OUT / "04-narrow.png"), full_page=True)
        overflow = page.evaluate(
            "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
        )
        results.append(check("no horizontal overflow at 900px", overflow <= 2, f"{overflow}px"))

    print("\n" + "=" * 62)
    failed = results.count(False)
    print(f"{len(results) - failed}/{len(results)} checks passed")
    if console_errors:
        # Group by message: a repeated error is one defect, not N of them.
        counts: dict[str, int] = {}
        for msg in console_errors:
            counts[msg] = counts.get(msg, 0) + 1
        print(f"console errors ({len(console_errors)}):")
        for msg, n in counts.items():
            print(f"  x{n}  {msg[:180]}")
    if page_errors:
        print("pageerrors:", json.dumps(page_errors[:8], indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
