"""Contract checks for the Cookbook and native Inkling boundaries."""
from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

from training.p5js_cookbook import (
    CODE_JUDGE_PROMPT, InklingAdherenceJudge, JUDGE_MODEL, JUDGE_PROMPT, P5EnvFactory,
    POLICY_EFFORT, user_prompt_for,
)


class CookbookTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_factory_judges_verified_source_at_four_out_of_four(self):
        source = "function setup() { createCanvas(1920, 1200); line(0, 0, 3, 5); }"
        png = BytesIO()
        frame = Image.new("RGB", (1920, 1200), "white")
        frame.putpixel((3, 5), (0, 0, 0))
        frame.save(png, format="PNG")
        render = AsyncMock(return_value=png.getvalue())
        sequence = SimpleNamespace(tokens=[5], stop_reason="stop")
        sampler = SimpleNamespace(
            sample_async=AsyncMock(return_value=SimpleNamespace(sequences=[sequence])),
        )
        service = SimpleNamespace(create_sampling_client_async=AsyncMock(return_value=sampler))

        def prompt(messages, *, effort):
            self.assertEqual(messages[0], {"role": "system", "content": CODE_JUDGE_PROMPT})
            self.assertEqual(json.loads(messages[1]["content"]),
                             {"art_brief": "Draw a line.", "p5js_source": source})
            self.assertEqual(effort, 0.2)
            return messages

        renderer = SimpleNamespace(build_generation_prompt=prompt, get_stop_sequences=lambda: [42])
        factory = await P5EnvFactory.create(service, render, policy_renderer=renderer)
        service.create_sampling_client_async.assert_awaited_once_with(base_model=JUDGE_MODEL)
        for score, reward in ((3, 0), (4, 1)):
            with self.subTest(score=score):
                grade = json.dumps(dict(adherence_score=score, visible_text=False,
                                        recognizable_subject=False, evidence="Draws a line."))
                with patch("training.p5js_cookbook.extract_code", side_effect=[(source, None), (grade, None)]):
                    result = await factory("Draw a line.", 100).step([10], extra={"stop_reason": "stop"})
                self.assertEqual(result.reward, reward)
                self.assertEqual(result.logs["detail"], f"Code-inferred adherence {score}/4")
        self.assertEqual(sampler.sample_async.await_count, 2)
        self.assertEqual(render.await_count, 2)

    async def test_truncated_completion_is_terminal_and_never_rendered(self):
        renderer = SimpleNamespace(
            build_generation_prompt=lambda messages, effort: (messages, effort),
            get_stop_sequences=lambda: [42],
        )
        render = AsyncMock()
        judge = AsyncMock()
        env = P5EnvFactory(renderer, render, judge)("Test brief", 100)
        observation, stop = await env.initial_observation()
        self.assertEqual(observation, ([{"role": "user", "content": user_prompt_for("Test brief")}],
                                       POLICY_EFFORT))
        self.assertEqual(stop, [42])

        result = await env.step([10], extra={"stop_reason": "length"})
        self.assertEqual(result.reward, -1)
        self.assertTrue(result.episode_done)
        self.assertEqual(result.metrics["stop/max_tokens"], 1)
        render.assert_not_called()
        judge.assert_not_called()
        with self.assertRaises(ValueError):
            await env.step([11], extra={"stop_reason": "length"})

    async def test_judge_retries_invalid_grades_with_same_brief_and_frozen_rubric(self):
        png = BytesIO()
        Image.new("RGB", (1, 1), "white").save(png, format="PNG")
        reply = {"adherence_score": 4, "visible_text": True, "recognizable_subject": False,
                 "evidence": "A signature appears at right."}
        wrong = json.dumps(reply)
        reply["adherence_score"] = 3
        right = json.dumps(reply)
        sequence = SimpleNamespace(tokens=[5], stop_reason="stop")
        sampler = SimpleNamespace(
            sample_async=AsyncMock(return_value=SimpleNamespace(sequences=[sequence])),
        )

        def prompt(messages, *, effort):
            self.assertEqual(messages[0], {"role": "system", "content": JUDGE_PROMPT})
            self.assertEqual(messages[1]["content"][0], {"type": "text", "text": "Art brief:\nWave"})
            self.assertEqual(len(messages[1]["content"]), 2)
            self.assertEqual(effort, 0.2)
            return messages

        renderer = SimpleNamespace(build_generation_prompt=prompt, get_stop_sequences=lambda: [42])
        judge = InklingAdherenceJudge(sampler, renderer)
        with (patch("training.p5js_cookbook.extract_code", side_effect=[(wrong, None), (right, None)]),
              patch("training.p5js_cookbook.asyncio.sleep", new_callable=AsyncMock)):
            result = await judge.grade("Wave", png.getvalue())
        self.assertEqual(result.adherence_score, 3)
        self.assertTrue(result.visible_text)
        self.assertEqual([call.args[2].max_tokens for call in sampler.sample_async.await_args_list],
                         [2048, 4096])
