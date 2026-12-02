"""Render self-contained global-mode p5 sketches. Run inside the isolated image."""
import argparse
import base64
import json
import sys
import time
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

P5 = Path("/opt/artsy/p5.min.js")
SKETCH_URL = "https://artsy.invalid/sketch.js"
MAX_SOURCE = 65536
MAX_PNG = 8 * 1024 * 1024

# Keep completion state in a host-held JSHandle. The submitted script runs
# in global mode and never receives that handle or a public completion hook.
CONTROLLER = r"""
([seed, target]) => {
  const state = {result: null, install, snapshot};
  const stringify = String;
  const encodeCanvas = Function.prototype.call.bind(HTMLCanvasElement.prototype.toDataURL);
  let frames = 0;

  function snapshot(expected) {
    const canvases = document.querySelectorAll("canvas");
    if (canvases.length !== 1) return null;
    const canvas = canvases[0];
    const rect = canvas.getBoundingClientRect();
    const style = getComputedStyle(canvas);
    if (!canvas.width || !canvas.height || !rect.width || !rect.height ||
        style.visibility !== "visible" || style.display === "none") return null;
    if (expected && (window.width !== expected[0] || window.height !== expected[1] ||
                     typeof window.pixelDensity !== "function" || window.pixelDensity() !== 1 ||
                     canvas.width !== expected[0] || canvas.height !== expected[1])) return null;
    return encodeCanvas(canvas, "image/png");
  }

  function run(callback) {
    try {
      callback();
    } catch (error) {
      state.result ??= {message: stringify(error), stack: error && error.stack || ""};
      throw error;
    }
  }

  function install() {
    const originalSetup = window.setup;
    const originalDraw = window.draw;
    window.setup = function () {
      run(() => {
        pixelDensity(1);
        randomSeed(seed);
        noiseSeed(seed);
        if (originalSetup) originalSetup.call(this);
      });
    };
    window.draw = function () {
      run(() => {
        if (originalDraw) originalDraw.call(this);
        if (++frames >= target) {
          noLoop();
          state.result ??= {done: true};
        }
      });
    };
  }
  return state;
}
"""


class RenderFailure(ValueError):
    def __init__(self, kind: str, detail: str, stack: str = ""):
        super().__init__(detail)
        self.kind = kind
        self.stack = stack


def _diagnostic(event: str, **details) -> None:
    print(json.dumps({"event": event, **details}), file=sys.stderr, flush=True)


def render(
    source: str, seed: int, frames: int, expected: tuple[int, int] | None = None,
    *, diagnostics: bool = False,
) -> bytes:
    if not source.strip() or len(source.encode("utf-8")) > MAX_SOURCE:
        raise RenderFailure("submission", "Expected 1–65536 bytes of JavaScript")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
        try:
            context = browser.new_context(viewport={"width": 1920, "height": 1200},
                                          device_scale_factor=1, service_workers="block")
            page = context.new_page()
            crashed = False
            failure = None
            served_source = False

            def report_error(message, stack=""):
                nonlocal failure
                if failure is None:
                    failure = RenderFailure("browser_exception", str(message)[:1024],
                                            str(stack)[:4096])
                    if diagnostics:
                        _diagnostic("failure", kind=failure.kind, detail=str(failure),
                                    stack=failure.stack)

            def on_crash(*_args):
                nonlocal crashed
                crashed = True

            def route_request(route):
                nonlocal served_source
                if route.request.url == SKETCH_URL and not served_source:
                    served_source = True
                    route.fulfill(status=200, content_type="text/javascript; charset=utf-8",
                                  body=source)
                else:
                    route.abort()

            context.route("**/*", route_request)
            page.on("pageerror", lambda exc: report_error(exc.message, exc.stack))
            page.on("crash", on_crash)
            page.set_content("<!doctype html><html><body style='margin:0'></body></html>")
            controller = page.evaluate_handle(CONTROLLER, [seed, frames])
            if diagnostics:
                _diagnostic("sketch_started")
            page.add_script_tag(url=SKETCH_URL)
            if failure:
                raise failure
            controller.evaluate("state => state.install()")
            page.add_script_tag(path=str(P5))

            # Poll the private state while pumping host pageerror events.
            # The host runner can still terminate the container if a browser
            # operation never returns.
            deadline = time.monotonic() + 30
            frame = None
            while failure is None and time.monotonic() < deadline:
                if crashed or not browser.is_connected() or page.is_closed():
                    raise RuntimeError("Chromium closed before the first frame")
                try:
                    result = page.wait_for_function("state => state.result", arg=controller,
                                                    timeout=200)
                except PlaywrightTimeout:
                    continue
                frame = result.json_value()
                if not frame.get("done"):
                    report_error(frame["message"], frame["stack"])
                break
            if failure:
                raise failure
            if frame is None:
                raise RenderFailure("execution_timeout", "First frame exceeded its 30-second wait")

            data = controller.evaluate("(state, size) => state.snapshot(size)", expected)
            if data is None:
                detail = "Expected exactly one visible drawing canvas"
                if expected is not None:
                    detail += f" at {expected[0]}x{expected[1]} and pixel density 1"
                raise RenderFailure("canvas_contract", detail)
            prefix = "data:image/png;base64,"
            if not data.startswith(prefix) or len(data) > len(prefix) + (MAX_PNG + 2) // 3 * 4:
                raise RenderFailure("canvas_contract", "Invalid or oversized PNG")
            png = base64.b64decode(data[len(prefix):], validate=True)
            if len(png) > MAX_PNG:
                raise RenderFailure("canvas_contract", "Oversized PNG")
            with Image.open(BytesIO(png)) as image:
                if image.format != "PNG" or not all(v > 0 for v in image.size):
                    raise RenderFailure("canvas_contract", "Invalid PNG")
                if expected is not None and image.size != expected:
                    raise RenderFailure("canvas_contract", f"Expected {expected[0]}x{expected[1]} PNG")
                image.verify()
            return png
        finally:
            browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--artsy-size", action="store_true", help="Require a 1920x1200 output")
    parser.add_argument("--diagnostics", action="store_true", help="Emit structured renderer events")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or not 1 <= args.frames <= 600:
        parser.error("Expected a uint32 seed and 1–600 frames")
    try:
        source = sys.stdin.buffer.read(MAX_SOURCE + 1).decode("utf-8")
        png = render(source, args.seed, args.frames, (1920, 1200) if args.artsy_size else None,
                     diagnostics=args.diagnostics)
        sys.stdout.buffer.write(png)
    except Exception as exc:
        if args.diagnostics:
            if isinstance(exc, RenderFailure):
                _diagnostic("failure", kind=exc.kind, detail=str(exc), stack=exc.stack)
                return 1
            _diagnostic("failure", kind="infrastructure", detail=str(exc)[:2048])
            return 2
        print(str(exc)[:2048], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
