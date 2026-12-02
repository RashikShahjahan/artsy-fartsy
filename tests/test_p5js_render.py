import json
import os
import unittest
from unittest.mock import AsyncMock, patch

from training import p5js_render

IMAGE = "sha256:" + "a" * 64
STARTED = b'{"event": "sketch_started"}\n'
RUNNING = {"Running": True, "ExitCode": 0}
KILLED = {"Running": False, "ExitCode": 137, "OOMKilled": False}


class RendererStatusTests(unittest.TestCase):
    def test_memory_limit_requires_local_cgroup_evidence_and_sketch_start(self):
        killed = {**KILLED, "OOMKilled": True}
        before = {**RUNNING, "memory_limit_events": {"limit_bytes": 1024**3, "oom": 1, "oom_kill": 1}}
        with self.assertRaises(p5js_render.SketchFailure) as caught:
            p5js_render._result(b"", STARTED, 137, killed, before, True)
        self.assertEqual(caught.exception.kind, "memory_limit")
        with self.assertRaises(RuntimeError):
            p5js_render._result(b"", b"", 137, killed, before, True)
        before["memory_limit_events"]["oom"] = 0
        with self.assertRaises(RuntimeError):
            p5js_render._result(b"", STARTED, 137, killed, before, True)

    def test_browser_exception_reports_original_sketch_line(self):
        details = json.dumps({
            "event": "failure",
            "kind": "browser_exception",
            "detail": "ReferenceError: missing is not defined",
            "stack": "ReferenceError: missing is not defined\n"
                     "    at draw (https://artsy.invalid/sketch.js:4:3)",
        }).encode()
        with self.assertRaises(p5js_render.SketchFailure) as caught:
            p5js_render._result(b"", STARTED + details, 1,
                                 {"Running": False, "ExitCode": 1}, None, False)
        self.assertEqual(caught.exception.kind, "browser_exception")
        self.assertEqual(caught.exception.sketch_line, 4)

    def test_watchdog_requires_running_sketch_and_explicit_host_kill(self):
        with self.assertRaises(p5js_render.SketchFailure) as caught:
            p5js_render._result(b"", STARTED, 137, KILLED, RUNNING, True)
        self.assertEqual(caught.exception.kind, "execution_timeout")

        for stderr, state, pre_kill, killed in [
            (STARTED, KILLED, None, False),
            (STARTED, KILLED, RUNNING, False),
            (b"", KILLED, RUNNING, True),
            (STARTED, {**KILLED, "OOMKilled": True}, RUNNING, True),
        ]:
            with self.subTest(stderr=stderr, state=state, pre_kill=pre_kill, killed=killed):
                with self.assertRaises(RuntimeError):
                    p5js_render._result(b"", stderr, 137, state, pre_kill, killed)


class RendererControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_is_only_scored_after_successful_control(self):
        timeout = p5js_render.SketchFailure("execution_timeout", "Timed out")
        worker_failure = p5js_render._WorkerFailure("Unavailable")
        for control, expected in [(b"ok", p5js_render.SketchFailure), (worker_failure, RuntimeError)]:
            with self.subTest(control=control):
                run = AsyncMock(side_effect=[timeout, control])
                with patch.object(p5js_render, "_run", run):
                    with self.assertRaises(expected):
                        await p5js_render.render_sketch("function draw() {}", 42, image=IMAGE)
                run.assert_awaited_with(p5js_render.CONTROL.encode(), 42, IMAGE)


@unittest.skipUnless(os.getenv("P5JS_TEST_IMAGE"), "requires the pinned Docker verifier")
class RendererIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_frame_and_original_exception_location(self):
        image = os.environ["P5JS_TEST_IMAGE"]
        frame = await p5js_render.render_sketch(p5js_render.CONTROL, 42, image=image)
        self.assertTrue(frame.startswith(b"\x89PNG"))
        source = "function setup() { createCanvas(1920, 1200); }\nfunction draw() { missingHelper(); }"
        with self.assertRaises(p5js_render.SketchFailure) as caught:
            await p5js_render.render_sketch(source, 42, image=image)
        self.assertEqual((caught.exception.kind, caught.exception.sketch_line), ("browser_exception", 2))

    async def test_logical_canvas_size_and_density(self):
        source = "function setup() { pixelDensity(2); createCanvas(960, 600); }"
        with self.assertRaises(p5js_render.SketchFailure) as caught:
            await p5js_render.render_sketch(source, 42, image=os.environ["P5JS_TEST_IMAGE"])
        self.assertEqual(caught.exception.kind, "canvas_contract")
