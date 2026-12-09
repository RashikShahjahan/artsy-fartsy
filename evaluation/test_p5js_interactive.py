"""Revision environment regressions, including an opt-in real Pi transport test."""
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

from evaluation.p5js import SKETCH_PATH, InvalidSketch
from evaluation.p5js_interactive import (
    BENCHMARK, DEFAULT_TOKEN_LIMIT, current_sketch, one_write_submission,
    p5js_interactive, p5js_interactive_200, revision_reward,
)
from training.p5js_render import SketchFailure
from training.p5js_revision import capture_submission


SKETCH = "function setup(){pixelDensity(1);createCanvas(1920,1200);background(240);circle(960,600,400);}"
SEED = 73
RENDER_COMMAND = f"python /opt/artsy/render.py --artsy-size --seed {SEED} < sketch.js > frame.png"


class FrozenBenchmarkTests(unittest.TestCase):
    def test_all_cases_match_the_frozen_inputs_in_order(self):
        task = p5js_interactive_200(image="sha256:" + "a" * 64)
        self.assertEqual(task.metadata["harness"], "pi-1.8.0")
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
                self.assertIn(f"--artsy-size --seed {row['seed']} < sketch.js > frame.png", sample.input)
                self.assertIn("use read to open frame.png", sample.input)
                self.assertIn("finish whenever you are ready", sample.input)

    def test_one_write_uses_the_same_frozen_briefs_without_feedback_instructions(self):
        kwargs = {"image": "sha256:" + "a" * 64, "temperature": 0.7}
        interactive = p5js_interactive_200(**kwargs)
        one_write = p5js_interactive_200(**kwargs, mode="one-write")
        self.assertEqual(interactive.config, one_write.config)
        self.assertEqual(one_write.config.temperature, 0.7)
        self.assertEqual(interactive.sandbox, one_write.sandbox)
        for baseline, sample in zip(interactive.dataset, one_write.dataset, strict=True):
            self.assertEqual(sample.id, baseline.id)
            self.assertEqual(sample.metadata, baseline.metadata)
            self.assertEqual(sample.input.split("Call write")[0], baseline.input.split("Use the workspace")[0])
            self.assertNotIn("frame.png", sample.input)
        with self.assertRaisesRegex(ValueError, "Mode"):
            p5js_interactive_200(**kwargs, mode="invalid")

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

    async def test_final_renders_independently_of_a_preview_and_uses_the_latest_source(self):
        frame = io.BytesIO()
        Image.new("RGB", (1920, 1200), "white").save(frame, "PNG")
        png = frame.getvalue()
        render = AsyncMock(side_effect=[png, png, SketchFailure("browser_exception", "Missing helper")])
        state = SimpleNamespace(metadata={"brief": "One circle", "seed": 97}, store=Store())
        with (patch("evaluation.p5js_interactive.render_sketch", render),
              patch("evaluation.p5js_interactive.read_submission", AsyncMock(side_effect=[
                  (SKETCH, None), (SKETCH, None), ("bad()", None),
              ]))):
            preview = await current_sketch(state, "image")
            state.store.set("last_preview", preview)
            self.assertEqual(await current_sketch(state, "image"), preview)
            self.assertEqual(render.await_count, 2)
            score = await revision_reward("image")(state, Target(""))
        self.assertEqual(score.value, -1)
        self.assertEqual([call.args for call in render.await_args_list], [(SKETCH, 97)] * 2 + [("bad()", 97)])


class OneWriteTests(unittest.TestCase):
    def test_refuses_malformed_writes(self):
        valid = {"path": "sketch.js", "content": SKETCH}
        malformed = (
            {"path": "/tmp/sketch.js", "content": SKETCH},
            {"path": "../artsy/sketch.js", "content": SKETCH},
            {"path": SKETCH_PATH, "content": True},
            {"path": SKETCH_PATH, "content": " "},
            {"path": SKETCH_PATH, "content": "\ud800"},
            {"path": SKETCH_PATH, "content": "é" * 33000},
            {**valid, "extra": SKETCH},
            {"path": SKETCH_PATH},
        )
        for arguments in malformed:
            with self.subTest(path=arguments.get("path")), self.assertRaises(InvalidSketch):
                one_write_submission(ModelOutput.for_tool_call("artist", "write", arguments))
        with self.assertRaises(InvalidSketch):
            one_write_submission(ModelOutput.for_tool_call("artist", "bash", {"command": "ls"}))
        with self.assertRaises(InvalidSketch):
            one_write_submission(ModelOutput.from_content("artist", SKETCH))
        output = ModelOutput.for_tool_call("artist", "write", valid)
        output.message.tool_calls[0].parse_error = "Truncated argument JSON"
        with self.assertRaises(InvalidSketch):
            one_write_submission(output)

    def test_budget_edge_keeps_a_complete_write_and_uses_the_same_final_reward(self):
        self.run_episodes(multiple=False)

    def test_multiple_calls_make_no_write_and_skip_the_judge(self):
        self.run_episodes(multiple=True)

    def run_episodes(self, *, multiple):
        image = "sha256:" + "a" * 64
        token_limit = 32
        frame = io.BytesIO()
        png = Image.new("RGB", (1920, 1200), "white")
        png.paste("black", (940, 580, 980, 620))
        png.save(frame, "PNG")
        write = AsyncMock()
        read = AsyncMock(return_value=(SKETCH, None))
        render = AsyncMock(return_value=frame.getvalue())
        artist_calls = []
        judge_calls = []

        def artist(messages, tools, choice, config):
            artist_calls.append(messages)
            self.assertEqual([m.role for m in messages], ["user"])
            self.assertIn("Call write exactly once", messages[0].text)
            self.assertEqual([tool.name for tool in tools], ["write"])
            self.assertEqual(config.temperature, 0.7)
            self.assertEqual(config.max_tokens, token_limit)
            output = ModelOutput.for_tool_call("artist", "write", {"path": "sketch.js", "content": SKETCH})
            if multiple:
                second = ModelOutput.for_tool_call("artist", "write", {"path": SKETCH_PATH, "content": SKETCH})
                output.message.tool_calls.extend(second.message.tool_calls)
            output.usage = ModelUsage(input_tokens=100, output_tokens=token_limit, total_tokens=100 + token_limit)
            return output

        def judge(messages, tools, choice, config):
            judge_calls.append(([(message.role, message.content) for message in messages], config))
            output = ModelOutput.from_content("grader", json.dumps({
                "adherence_score": 3, "visible_text": False, "recognizable_subject": False,
                "evidence": "The centered shape is visible.",
            }))
            output.usage = ModelUsage(input_tokens=100, output_tokens=40, total_tokens=140)
            return output

        with tempfile.TemporaryDirectory() as directory:
            prompts = Path(directory) / "briefs.jsonl"
            prompts.write_text(json.dumps({"id": "circle", "prompt": "Draw one circle.", "seed": SEED}))
            task = p5js_interactive(str(prompts), image, token_limit=token_limit, mode="one-write", temperature=0.7)
            # Mock I/O while retaining Inspect's model and output-budget handling.
            task.sandbox = None
            with (
                patch("evaluation.p5js_interactive.sandbox", return_value=SimpleNamespace(write_file=write)),
                patch("evaluation.p5js_interactive.read_submission", read),
                patch("evaluation.p5js_interactive.render_sketch", render),
            ):
                kwargs = dict(
                    model=get_model("mockllm/artist", custom_outputs=artist),
                    model_roles={"grader": get_model("mockllm/grader", custom_outputs=judge)},
                    display="none", log_dir=directory, log_realtime=False, retry_on_error=0,
                )
                log, = eval(task, **kwargs)
                self.assertEqual(log.status, "success", log.error)
                sample, = log.samples
                self.assertEqual(len(artist_calls), 1)
                self.assertEqual(sample.model_usage["mockllm/artist"].output_tokens, token_limit)
                if multiple:
                    self.assertEqual(sample.scores["revision_reward"].value, -1)
                    write.assert_not_awaited()
                    read.assert_not_awaited()
                    render.assert_not_awaited()
                    self.assertEqual(judge_calls, [])
                    return

                write.assert_awaited_once_with(SKETCH_PATH, SKETCH)
                read.assert_awaited_once()
                render.assert_awaited_once_with(SKETCH, SEED, image=image)
                self.assertEqual(sample.store["final"]["source"], SKETCH)
                self.assertEqual(sample.scores["revision_reward"].value, 0.75)

                task = p5js_interactive(str(prompts), image, temperature=0.7)
                task.sandbox = None
                # Interactive Pi would supply this exact saved file to the shared final capture.
                with patch("evaluation.p5js_interactive.as_solver", return_value=AsyncMock(side_effect=lambda s, _: s)):
                    log, = eval(task, **kwargs)
                self.assertEqual(log.status, "success", log.error)
                baseline, = log.samples
                self.assertEqual(sample.store["final"], baseline.store["final"])
                self.assertEqual(sample.scores["revision_reward"], baseline.scores["revision_reward"])
                self.assertEqual(judge_calls[0], judge_calls[1])


@unittest.skipUnless(os.getenv("P5JS_PI_TEST_IMAGE"), "requires the pinned server renderer and Pi")
class PiSmokeTest(unittest.TestCase):
    def test_one_write_uses_the_same_sandbox_score_as_interactive(self):
        seen = []

        def artist(messages, tools, choice, config):
            seen.append(messages)
            output = ModelOutput.for_tool_call("artist", "write", {"path": SKETCH_PATH, "content": SKETCH})
            output.usage = ModelUsage(input_tokens=100, output_tokens=30, total_tokens=130)
            return output

        def finish(messages, tools, choice, config):
            return ModelOutput.from_content("artist", "The saved sketch is finished.")

        sample = self.run_episode(artist, token_limit=30, mode="one-write")
        baseline = self.run_episode(finish, SKETCH)
        self.assertEqual(len(seen), 1)
        self.assertEqual(sample.store["final"], baseline.store["final"])
        self.assertEqual(sample.scores["revision_reward"], baseline.scores["revision_reward"])

    def test_artist_can_read_multiple_frames_and_finish_with_an_unpreviewed_edit(self):
        replacement = SKETCH.replace("400", "420")
        seen = []

        def artist(messages, tools, choice, config):
            step = len(seen)
            seen.append(step)
            images = [part for message in messages if isinstance(message.content, list)
                      for part in message.content if isinstance(part, ContentImage)]
            self.assertEqual(len(images), (0, 0, 1, 1, 2, 2)[step])
            if step == 0:
                self.assertTrue(any(RENDER_COMMAND in message.text for message in messages))
            if step in (0, 2):
                return ModelOutput.for_tool_call("artist", "bash", {"command": RENDER_COMMAND})
            if step in (1, 3):
                return ModelOutput.for_tool_call("artist", "read", {"path": "frame.png"})
            if step == 4:
                return ModelOutput.for_tool_call("artist", "write", {"path": "sketch.js", "content": replacement})
            return ModelOutput.from_content("artist", "The circle is finished.")

        sample = self.run_episode(artist, SKETCH)
        self.assertEqual(seen, list(range(6)))
        self.assertEqual(sample.store["final"]["source"], replacement)
        self.assertNotIn("last_preview", sample.store)

    def test_exhausted_output_budget_scores_saved_file_without_a_preview(self):
        replacement = SKETCH.replace("400", "420")
        caps = []

        def artist(messages, tools, choice, config):
            caps.append(config.max_tokens)
            if len(caps) == 1:
                output = ModelOutput.for_tool_call("artist", "read", {"path": "sketch.js"})
                count = 18
            else:
                self.assertEqual(len(caps), 2)
                output = ModelOutput.for_tool_call("artist", "write", {"path": "sketch.js", "content": replacement})
                count = 12
            output.usage = ModelUsage(input_tokens=1200, output_tokens=count, total_tokens=1200 + count)
            return output

        sample = self.run_episode(artist, SKETCH, token_limit=30)
        self.assertEqual(caps, [30, 12])
        self.assertEqual(sample.limit.type, "token")
        self.assertNotIn("last_preview", sample.store)
        self.assertEqual(sample.store["final"]["source"], replacement)

    def test_artist_can_finish_immediately(self):
        def artist(messages, tools, choice, config):
            return ModelOutput.from_content("artist", "The saved sketch is finished.")

        sample = self.run_episode(artist, SKETCH)
        self.assertEqual(sample.store["final"]["source"], SKETCH)

    def test_browser_error_reaches_artist_and_replacement_is_graded(self):
        bad = SKETCH.replace("circle(", "missingCircle(")
        turns = iter(("missing", "draft", "render", "fix", "done"))

        def artist(messages, tools, choice, config):
            turn = next(turns)
            if turn == "missing":
                return ModelOutput.for_tool_call("artist", "read", {"path": "frame.png"})
            if turn == "draft":
                diagnostics = [m.text.lower() for m in messages if m.role == "tool"]
                self.assertTrue(any("frame.png" in text and ("enoent" in text or "not found" in text)
                                    for text in diagnostics), diagnostics)
                return ModelOutput.for_tool_call("artist", "write", {"path": "sketch.js", "content": bad})
            if turn == "render":
                return ModelOutput.for_tool_call("artist", "bash", {"command": RENDER_COMMAND})
            if turn == "fix":
                diagnostics = [m.text for m in messages if m.role == "tool"]
                self.assertTrue(any("missingCircle is not defined" in text for text in diagnostics), diagnostics)
                return ModelOutput.for_tool_call("artist", "write", {"path": "sketch.js", "content": SKETCH})
            return ModelOutput.from_content("artist", "Finished after repairing the sketch.")

        sample = self.run_episode(artist)
        self.assertEqual(sample.store["final"]["status"], "rendered")
        self.assertEqual(sample.store["final"]["source"], SKETCH)

    def run_episode(self, artist, draft=None, token_limit=DEFAULT_TOKEN_LIMIT, mode="interactive"):
        def native_artist(messages, tools, choice, config):
            names = {tool.name for tool in tools}
            if mode == "one-write":
                self.assertEqual(names, {"write"})
            else:
                self.assertTrue({"read", "bash", "edit", "write"} <= names <= {
                    "read", "bash", "edit", "write", "grep", "find", "ls",
                }, names)
            return artist(messages, tools, choice, config)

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
            prompts.write_text(json.dumps({"id": "circle", "prompt": "Draw one circle.", "seed": SEED}))
            sketch = root / "sketch.js"
            task = p5js_interactive(str(prompts), os.environ["P5JS_PI_TEST_IMAGE"],
                                    token_limit=token_limit, mode=mode)
            if draft is not None:
                sketch.write_text(draft)
                task.dataset[0].files = {"/home/artsy/sketch.js": str(sketch)}
            log, = eval(task, model=get_model("mockllm/artist", custom_outputs=native_artist),
                        model_roles={"grader": get_model("mockllm/grader", custom_outputs=judge)},
                        sandbox_prebuilt=True, display="none", log_dir=str(root), retry_on_error=0)
            self.assertEqual(log.status, "success", log.error.message if log.error else None)
            sample, = log.samples
            self.assertIsNone(sample.error, sample.error)
            self.assertEqual(sample.scores["revision_reward"].value, 0.75)
            return sample
