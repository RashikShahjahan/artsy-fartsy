"""Reward boundaries and retry semantics for a one-action p5.js episode."""
from io import BytesIO
import unittest
from unittest.mock import AsyncMock

from PIL import Image

from training.p5js_env import AdherenceJudgment, CANVAS_SIZE, P5Episode
from training.p5js_render import SketchFailure


BRIEF = "A fine pale line crosses a white page."
SOURCE = "function setup() { createCanvas(1920, 1200); }"


def image_bytes(ink=None, background="white"):
    image = Image.new("RGBA", CANVAS_SIZE, background)
    if ink:
        image.putpixel((11, 21), ink)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class RewardTests(unittest.IsolatedAsyncioTestCase):
    def episode(self, render, judge):
        return P5Episode(BRIEF, BRIEF + " Return JavaScript.", 42, render=render, judge=judge)

    async def test_blank_after_compositing_skips_judge(self):
        render = AsyncMock(return_value=image_bytes((100, 81, 10, 0), (0, 0, 0, 0)))
        judge = AsyncMock()
        result = await self.episode(render, judge).step(SOURCE)
        self.assertEqual((result.reward, result.status), (0, "blank"))
        judge.assert_not_called()

    async def test_runtime_only_keeps_worker_failures_pending_and_rewards_blank_frames(self):
        render = AsyncMock(side_effect=[RuntimeError("worker offline"), image_bytes()])
        episode = P5Episode(BRIEF, BRIEF, 42, render=render, runtime_only=True)
        with self.assertRaisesRegex(RuntimeError, "worker offline"):
            await episode.step(SOURCE)
        result = await episode.step(SOURCE)
        self.assertEqual((result.status, result.reward, result.adherence_score), ("blank", 1, None))
        failure = SketchFailure("browser_exception", "missing helper", "https://artsy.invalid/sketch.js:2:3")
        episode = P5Episode(BRIEF, BRIEF, 42, render=AsyncMock(side_effect=failure), runtime_only=True)
        result = await episode.step(SOURCE)
        self.assertEqual((result.status, result.reward, result.sketch_line), ("browser_exception", -1, 2))

    async def test_sparse_marks_get_the_same_adherence_gate_as_ordinary_art(self):
        png = image_bytes((250, 250, 250, 255))
        for score in range(5):
            with self.subTest(score=score):
                judge = AsyncMock(return_value=AdherenceJudgment(score, False, False, "One pale mark."))
                env = self.episode(AsyncMock(return_value=png), judge)
                result = await env.step(SOURCE)
                self.assertEqual((result.reward, result.status),
                                 (1, "usable") if score == 4 else (0, "off_brief"))
                self.assertEqual(result.adherence_score, score)
                self.assertEqual(result.adherence_evidence, "One pale mark.")
                self.assertFalse(result.visible_text)
                judge.assert_awaited_once_with(BRIEF, png)

    async def test_pending_grader_reuses_frame_and_refuses_a_replacement_action(self):
        render = AsyncMock(return_value=image_bytes((0, 0, 0, 255)))
        judge = AsyncMock(side_effect=[RuntimeError("unavailable"), True, 3])
        env = self.episode(render, judge)
        with self.assertRaises(RuntimeError):
            await env.step(SOURCE)
        with self.assertRaises(ValueError):
            await env.step("different candidate")
        with self.assertRaises(RuntimeError):
            await env.step(SOURCE)
        result = await env.step(SOURCE)
        self.assertIs(await env.step(SOURCE), result)
        render.assert_awaited_once_with(SOURCE, 42)
        self.assertEqual(judge.await_count, 3)

    async def test_bad_submissions_never_run(self):
        for source, error in [("", None), ("<!DOCTYPE html>", None), ("x"*65_537, None),
                              ("partial", "Assistant response reached the token limit")]:
            with self.subTest(error=error):
                render = AsyncMock()
                result = await self.episode(render, AsyncMock()).step(source, extraction_error=error)
                self.assertEqual((result.status, result.reward), ("invalid_submission", -1))
                render.assert_not_called()

    async def test_corrupt_frame_is_retryable_not_a_model_penalty(self):
        render = AsyncMock(side_effect=[b"broken PNG", image_bytes()])
        env = self.episode(render, AsyncMock())
        with self.assertRaises(OSError):
            await env.step(SOURCE)
        self.assertEqual((await env.step(SOURCE)).reward, 0)
        self.assertEqual(render.await_count, 2)
