"""Verify native evaluation options and matching sample seeds offline."""

import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

if find_spec("inspect_ai") is None or find_spec("inspect_swe") is None:
    raise unittest.SkipTest("Requires the Inkling training environment with the pi extra")

from evaluation.p5js_pi_compare import build_task, run, sampler_path
from inspect_ai import eval_async
from inspect_ai.model import ModelUsage, get_model
from tinker_cookbook.renderers import ToolCall

from training.p5js_pi_policy import make_pi_policy
from inspect_ai.scorer import Score


class PiCompareTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.args = SimpleNamespace(
            image="sha256:" + "a" * 64, seed=213, frozen_200=False, concurrency=2,
            checkpoint=None, output_dir=Path(root) / "output", prompts=Path(root) / "briefs.jsonl",
        )
        self.args.prompts.write_text(
            '{"id":"a","prompt":"Draw a circle.","seed":88}\n{"id":"b","prompt":"Draw a square."}\n'
        )

    def test_seed_schedule_matches_for_both_modes_on_both_datasets(self):
        for use_frozen in (False, True):
            self.args.frozen_200 = use_frozen
            one, interactive = (build_task(self.args, mode) for mode in ("one-write", "interactive"))
            self.assertEqual(len(one.dataset), 200 if use_frozen else 2)
            self.assertEqual(one.token_limit, 24576)
            self.assertEqual(one.config.temperature, 0.7)
            for offset, (sample, baseline) in enumerate(zip(one.dataset, interactive.dataset, strict=True)):
                self.assertEqual(sample.id, baseline.id)
                self.assertEqual(sample.metadata, baseline.metadata)
                self.assertEqual(sample.metadata["sampling_seed"], 213 + offset)
            if not use_frozen:
                self.assertEqual(one.dataset[0].metadata["seed"], 88)

    def test_checkpoint_requires_a_sampler_path(self):
        self.assertIsNone(sampler_path(None))
        final = self.args.prompts.with_name("final.json")
        final.write_text('{"state_path":"tinker://training"}')
        with self.assertRaisesRegex(ValueError, "sampler_path"):
            sampler_path(final)
        final.write_text('{"sampler_path":"tinker://sampler"}')
        self.assertEqual(sampler_path(final), "tinker://sampler")

    async def test_evaluates_both_modes_with_the_checkpoint_and_saves_results(self):
        self.args.checkpoint = self.args.prompts.with_name("final.json")
        self.args.checkpoint.write_text('{"sampler_path":"tinker://sampler"}')

        async def evaluate(task, **kwargs):
            self.assertEqual(kwargs["max_samples"], 2)
            self.assertTrue(kwargs["sandbox_prebuilt"])
            return [SimpleNamespace(
                status="success", location="inspect.mock",
                samples=[SimpleNamespace(
                    id=sample.id, metadata=sample.metadata, store={"final": {"status": "rendered"}},
                    error=None, scores={"revision_reward": Score(value=0.75, metadata={"visible_adherence": 3})},
                    total_time=2.5, model_usage={str(kwargs["model"]): ModelUsage(output_tokens=100)},
                ) for sample in task.dataset],
            )]

        with (
            patch("evaluation.p5js_pi_compare.tinker.ServiceClient") as service,
            patch("evaluation.p5js_pi_compare.make_policy_renderer"),
            patch("evaluation.p5js_pi_compare.make_pi_policy") as policy,
            patch("evaluation.p5js_pi_compare.get_model"),
            patch("evaluation.p5js_pi_compare.eval_async", side_effect=evaluate) as inspect,
        ):
            sampler = AsyncMock()
            service.return_value.create_sampling_client = sampler
            await run(self.args)
            with self.assertRaisesRegex(ValueError, "results already exist"):
                await run(self.args)
        self.assertEqual(sampler.await_count, 1)
        self.assertEqual(sampler.await_args.kwargs["model_path"], "tinker://sampler")
        self.assertEqual(inspect.await_count, 2)
        self.assertEqual([call.kwargs for call in policy.call_args_list], [
            {"captures": None, "temperature": 0.7},
            {"captures": None, "temperature": 0.7},
        ])
        one, interactive = (
            json.loads((self.args.output_dir / f"{mode}.json").read_bytes()) for mode in ("one-write", "interactive")
        )
        self.assertEqual(one["samples"], interactive["samples"])
        self.assertEqual(one["samples"][0]["artist_output_tokens"], 100)
        self.assertEqual(one["samples"][0]["visible_adherence"], 3)
        self.assertEqual(one["mean_reward"], 0.75)
        self.assertEqual(one["inspect_log"], "inspect.mock")


    async def test_native_sample_reaches_the_one_write_workspace(self):
        task = build_task(self.args, "one-write")
        task.sandbox = None
        source = "function setup(){pixelDensity(1);createCanvas(1920,1200);}"
        renderer = SimpleNamespace(
            get_stop_sequences=lambda: [42],
            create_conversation_prefix_with_tools=lambda tools: tools,
            build_generation_prompt=lambda messages, effort: SimpleNamespace(length=30),
            parse_response=lambda tokens: ({
                "content": "",
                "tool_calls": [ToolCall(id="write", function=ToolCall.FunctionBody(
                    name="write", arguments=json.dumps({"path": "sketch.js", "content": source}),
                ))],
            }, SimpleNamespace(is_clean=True)),
        )
        sequence = SimpleNamespace(tokens=[11, 42], logprobs=None, stop_reason="stop")
        sampler = SimpleNamespace(sample=AsyncMock(return_value=SimpleNamespace(sequences=[sequence])))
        policy = make_pi_policy(sampler, renderer, None, temperature=0.7)
        write = AsyncMock()
        # Rendering policies are covered by the sandbox smoke tests.
        final = AsyncMock(return_value={"status": "blank", "frame": "stub", "detail": "Uniform frame"})
        with (
            patch("evaluation.p5js_interactive.sandbox", return_value=SimpleNamespace(write_file=write)),
            patch("evaluation.p5js_interactive.current_sketch", final),
        ):
            log, = await eval_async(
                task, model=policy, model_roles={"grader": get_model("mockllm/grader")},
                limit=1, log_realtime=False, log_dir=str(self.args.output_dir),
                retry_on_error=0,
            )
        self.assertEqual(log.status, "success", log.error)
        sample, = log.samples
        sampler.sample.assert_awaited_once()
        self.assertEqual(sample.model_usage[str(policy)].output_tokens, 2)
        self.assertEqual(sampler.sample.await_args.args[2].max_tokens, 24576)
        self.assertEqual(sampler.sample.await_args.args[2].temperature, 0.7)
        write.assert_awaited_once_with("/home/artsy/sketch.js", source)
