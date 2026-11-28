"""Render self-contained global-mode p5 sketches. Run inside the isolated image."""
import argparse
import base64
import sys
from pathlib import Path

from PIL import Image
from io import BytesIO
from playwright.sync_api import sync_playwright

P5 = Path("/opt/artsy/p5.min.js")
MAX_SOURCE = 65536
MAX_PNG = 8 * 1024 * 1024

# Source runs in the browser, not in Node or Python. Install the wrappers
# before p5 initializes its global instance.
WRAPPER = r"""
(() => {
  const originalSetup = window.setup;
  const originalDraw = window.draw;
  const target = window.__artsyTarget;
  const seed = window.__artsySeed;
  let frames = 0;
  window.setup = function () {
    pixelDensity(1);
    randomSeed(seed);
    noiseSeed(seed);
    if (originalSetup) originalSetup.call(this);
  };
  window.draw = function () {
    if (originalDraw) originalDraw.call(this);
    if (++frames >= target) {
      noLoop();
      window.__artsyDone = true;
    }
  };
})();
"""

def render(source: str, seed: int, frames: int, expected: tuple[int, int] | None = None) -> bytes:
    if not source.strip() or len(source.encode("utf-8")) > MAX_SOURCE:
        raise ValueError("Expected 1–65536 bytes of JavaScript")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
        try:
            context = browser.new_context(viewport={"width": 1920, "height": 1200},
                                          device_scale_factor=1, service_workers="block")
            context.route("**/*", lambda route: route.abort())
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)[:1024]) if len(errors) < 8 else None)
            page.set_content("<!doctype html><html><body style='margin:0'></body></html>")
            page.evaluate("([seed, frames]) => { window.__artsySeed = seed; window.__artsyTarget = frames; }",
                          [seed, frames])
            page.add_script_tag(content=source)
            if errors:
                raise ValueError(errors[0])
            page.add_script_tag(content=WRAPPER)
            page.add_script_tag(path=str(P5))
            page.wait_for_function("window.__artsyDone === true", timeout=30000)
            if errors:
                raise ValueError(errors[0])
            canvases = page.locator("canvas")
            if canvases.count() != 1:
                raise ValueError("Expected exactly one visible drawing canvas")
            data = canvases.first.evaluate("""c => {
                if (!c.width || !c.height || c.width > 4096 || c.height > 4096)
                    throw Error('Unsupported canvas dimensions');
                return c.toDataURL('image/png');
            }""")
            prefix = "data:image/png;base64,"
            if not data.startswith(prefix) or len(data) > len(prefix) + (MAX_PNG + 2) // 3 * 4:
                raise ValueError("Invalid or oversized PNG")
            png = base64.b64decode(data[len(prefix):], validate=True)
            if len(png) > MAX_PNG:
                raise ValueError("Oversized PNG")
            with Image.open(BytesIO(png)) as image:
                if image.format != "PNG" or not all(1 <= v <= 4096 for v in image.size):
                    raise ValueError("Invalid PNG")
                if expected is not None and image.size != expected:
                    raise ValueError(f"Expected {expected[0]}x{expected[1]} PNG")
                image.verify()
            return png
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--artsy-size", action="store_true", help="Require a 1920x1200 output")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or not 1 <= args.frames <= 600:
        parser.error("Expected a uint32 seed and 1–600 frames")
    try:
        source = sys.stdin.buffer.read(MAX_SOURCE + 1).decode("utf-8")
        png = render(source, args.seed, args.frames, (1920, 1200) if args.artsy_size else None)
        sys.stdout.buffer.write(png)
    except Exception as exc:
        print(str(exc)[:2048], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
