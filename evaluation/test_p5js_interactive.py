"""Revision environment regressions, including an opt-in real OpenCode transport test."""
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from inspect_ai import eval
from inspect_ai.model import ContentImage, ModelOutput, ModelUsage, get_model
from inspect_ai.scorer import Target
from inspect_ai.util import Store
from PIL import Image

from evaluation.p5js_interactive import BENCHMARK, DEFAULT_TOKEN_LIMIT, current_sketch, p5js_interactive, p5js_interactive_200, revision_reward
from training.p5js_render import SketchFailure
from training.p5js_revision import capture_submission


SKETCH = "function setup(){pixelDensity(1);createCanvas(1920,1200);background(240);circle(960,600,400);}"


class FrozenBenchmarkTests(unittest.TestCase):
    def test_all_cases_match_the_frozen_inputs_in_order(self):
        task = p5js_interactive_200(image="sha256:" + "a" * 64)
        self.assertIsNone(task.turn_limit)
        self.assertEqual((task.token_limit, task.token_limit_type), (DEFAULT_TOKEN_LIMIT, "output"))
        rows = [json.loads(line) for line in (BENCHMARK / "prompts.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(task.dataset), 200)
        self.assertEqual(task.metadata["prompts_sha256"], "aba1b35a7638770ffe3b9787452554707b635697a9ec8a22c97be099376ad874")
        for sample, row in zip(task.dataset, rows, strict=True):
            with self.subTest(id=row["id"]):
                self.assertEqual(sample.id, row["id"])
                self.assertEqual(sample.metadata["brief"], row["prompt"])
                for key in ("seed", "visual_family", "target_algorithm_family", "prompt_mode"):
                    self.assertEqual(sample.metadata[key], row[key])
                original, delivery = row["user_prompt"].rsplit(". ", 1)
                self.assertEqual(delivery, "Return only the complete JavaScript.")
                self.assertTrue(sample.input.startswith(original + ". Write the complete JavaScript"))
                self.assertIn("preview repeatedly", sample.input)

    def test_changed_dataset_fails_before_an_episode_starts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "manifest.json").write_bytes((BENCHMARK / "manifest.json").read_bytes())
            (path / "prompts.jsonl").write_bytes(b"")
            with patch("evaluation.p5js_interactive.BENCHMARK", path), self.assertRaisesRegex(ValueError, "checksum"):
                p5js_interactive_200(image="sha256:" + "a" * 64)


class RevisionTests(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_failures_and_blanks_bypass_the_image_judge(self):
        for status, frame, expected in (("blank", "unused", 0), ("browser_exception", None, -1)):
            with self.subTest(status=status):
                state = SimpleNamespace(store={"decision": "REVISE", "replacement": {
                    "status": status, "detail": status, "frame": frame,
                }})
                score = await revision_reward()(state, Target(""))
                self.assertEqual(score.value, expected)
        incomplete = await revision_reward()(SimpleNamespace(store={}), Target(""))
        self.assertEqual(incomplete.value, -1)

    async def test_worker_outage_never_becomes_a_model_failure(self):
        render = AsyncMock(side_effect=RuntimeError("worker offline"))
        with self.assertRaisesRegex(RuntimeError, "worker offline"):
            await capture_submission("Three rings", 19, render, SKETCH)
        self.assertEqual(render.await_count, 2)

    async def test_final_uses_latest_file_even_if_it_breaks_a_good_preview(self):
        frame = io.BytesIO()
        Image.new("RGB", (1920, 1200), "white").save(frame, "PNG")
        render = AsyncMock(side_effect=[frame.getvalue(), SketchFailure("browser_exception", "Missing helper")])
        state = SimpleNamespace(metadata={"brief": "One circle", "seed": 97}, store=Store())
        with (patch("evaluation.p5js_interactive.render_sketch", render),
              patch("evaluation.p5js_interactive.read_submission", AsyncMock(side_effect=[
                  (SKETCH, None), (SKETCH, None), ("bad()", None),
              ]))):
            preview = await current_sketch(state, "image")
            state.store.set("last_preview", preview)
            self.assertIs(await current_sketch(state, "image"), preview)
            score = await revision_reward("image")(state, Target(""))
        self.assertEqual(score.value, -1)
        self.assertEqual([call.args for call in render.await_args_list], [(SKETCH, 97), ("bad()", 97)])


@unittest.skipUnless(os.getenv("P5JS_OPENCODE_TEST_IMAGE"), "requires the pinned server renderer and OpenCode")
class OpenCodeSmokeTest(unittest.TestCase):
    def test_artist_can_preview_repeatedly_and_finish_in_plain_language(self):
        seen = []
        def artist(messages, tools, choice, config):
            names = {tool.name for tool in tools}
            if seen:
                self.assertTrue(any(isinstance(part, ContentImage) for message in messages
                                    if isinstance(message.content, list) for part in message.content))
            if len(seen) < 3:
                self.assertIn("bash", names)
                preview, = [name for name in names if name.endswith("preview")]
                seen.append("preview")
                return ModelOutput.for_tool_call("artist", preview, {})
            seen.append("done")
            return ModelOutput.from_content("artist", "The circle is finished.")

        sample = self.run_episode(artist, SKETCH)
        self.assertEqual(seen, ["preview"] * 3 + ["done"])
        self.assertEqual(sample.store["final"]["image_sha256"], sample.store["last_preview"]["image_sha256"])

    def test_exhausted_output_budget_scores_saved_file_without_a_preview(self):
        caps = []
        def artist(messages, tools, choice, config):
            caps.append(config.max_tokens)
            self.assertLessEqual(len(caps), 2)
            count = 18 if len(caps) == 1 else 12
            output = ModelOutput.for_tool_call("artist", "read", {"filePath": "/home/artsy/sketch.js"})
            output.usage = ModelUsage(input_tokens=1200, output_tokens=count, total_tokens=1200 + count)
            return output

        sample = self.run_episode(artist, SKETCH, token_limit=30)
        self.assertEqual(caps, [30, 12])
        self.assertEqual(sample.limit.type, "token")
        self.assertNotIn("last_preview", sample.store)
        self.assertEqual(sample.store["final"]["source"], SKETCH)

    def test_browser_error_reaches_artist_and_replacement_is_graded(self):
        bad = SKETCH.replace("circle(", "missingCircle(")
        turns = iter(("draft", "preview", "fix", "preview", "done"))

        def artist(messages, tools, choice, config):
            names = {tool.name for tool in tools}
            turn = next(turns)
            if turn == "draft":
                if "apply_patch" in names:
                    return ModelOutput.for_tool_call("artist", "apply_patch", {
                        "patchText": f"*** Begin Patch\n*** Add File: sketch.js\n+{bad}\n*** End Patch",
                    })
                return ModelOutput.for_tool_call("artist", "write", {
                    "filePath": "/home/artsy/sketch.js", "content": bad,
                })
            if turn == "preview":
                preview, = [name for name in names if name.endswith("preview")]
                return ModelOutput.for_tool_call("artist", preview, {})
            if turn == "fix":
                diagnostics = [m.text for m in messages if m.role == "tool"]
                self.assertTrue(any("browser_exception" in text and "missingCircle" in text
                                    for text in diagnostics), str(diagnostics)[-1200:])
                if "apply_patch" in names:
                    return ModelOutput.for_tool_call("artist", "apply_patch", {
                        "patchText": f"*** Begin Patch\n*** Update File: sketch.js\n@@\n-{bad}\n+{SKETCH}\n*** End Patch",
                    })
                return ModelOutput.for_tool_call("artist", "edit", {
                    "filePath": "/home/artsy/sketch.js", "oldString": "missingCircle(", "newString": "circle(",
                })
            self.assertTrue(any(isinstance(part, ContentImage) for message in messages
                                if isinstance(message.content, list) for part in message.content))
            return ModelOutput.from_content("artist", "Finished after checking the repair.")

        sample = self.run_episode(artist)
        self.assertEqual(sample.store["last_preview"]["status"], "rendered")
        self.assertEqual(sample.store["final"]["source"].strip(), SKETCH)

    def run_episode(self, artist, draft=None, token_limit=DEFAULT_TOKEN_LIMIT):
        def judge(messages, tools, choice, config):
            self.assertEqual(len(messages), 2)
            self.assertIsInstance(messages[1].content[-1], ContentImage)
            return ModelOutput.from_content("grader", json.dumps({
                "adherence_score": 3, "visible_text": False, "recognizable_subject": False,
                "evidence": "The centered circle is visible.",
            }))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "briefs.jsonl"
            prompts.write_text(json.dumps({"id": "circle", "prompt": "Draw one circle."}))
            sketch = root / "sketch.js"
            task = p5js_interactive(str(prompts), os.environ["P5JS_OPENCODE_TEST_IMAGE"], token_limit=token_limit)
            if draft is not None:
                sketch.write_text(draft)
                task.dataset[0].files = {"/home/artsy/sketch.js": str(sketch)}
            log, = eval(task, model=get_model("mockllm/artist", custom_outputs=artist),
                        model_roles={"grader": get_model("mockllm/grader", custom_outputs=judge)},
                        sandbox_prebuilt=True, display="none", log_dir=str(root), retry_on_error=0)
            self.assertEqual(log.status, "success", log.error.message if log.error else None)
            sample, = log.samples
            self.assertIsNone(sample.error, sample.error)
            self.assertEqual(sample.scores["revision_reward"].value, 0.75)
            return sample
