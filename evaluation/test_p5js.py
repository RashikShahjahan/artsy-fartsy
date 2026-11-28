"""Check the p5.js evaluation contract without Docker or paid inference."""

from collections import Counter
import base64
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from inspect_ai.scorer import Target
from inspect_ai.util import ExecResult
from PIL import Image

from evaluation import p5js


PROMPTS = Path(__file__).with_name("generative-art-v1") / "prompts.jsonl"
FAMILIES = (
    "emergent_systems",
    "expressive_geometry",
    "flow_fields",
    "minimal_abstraction",
    "optical_art",
    "organic_abstraction",
    "parametric_curves",
    "radial_ornament",
    "recursive",
    "tessellation",
)
SKETCH = "function setup() { createCanvas(1920, 1200); background(32); }"


class P5SuiteTests(unittest.TestCase):
    def test_generative_art_v1_is_frozen_and_balanced(self):
        contents = PROMPTS.read_bytes()
        self.assertEqual(
            hashlib.sha256(contents).hexdigest(),
            "a97222f45aad9a5ad3fad974660144d3cdcd673e0dd4cb3314d06fc8f6278b8c",
        )
        rows = [json.loads(line) for line in contents.splitlines()]
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({row["id"] for row in rows}), 60)
        self.assertEqual(Counter(row["family"] for row in rows), dict.fromkeys(FAMILIES, 6))

    def test_task_preserves_briefs_and_metadata(self):
        rows = [json.loads(line) for line in PROMPTS.read_text().splitlines()]
        samples = list(p5js.p5js().dataset)
        self.assertEqual([sample.id for sample in samples], [row["id"] for row in rows])
        for sample, row in zip(samples, rows, strict=True):
            with self.subTest(sample=sample.id):
                self.assertIsInstance(sample.input, str)
                self.assertIn(row["prompt"], sample.input)
                instructions = sample.input.replace(row["prompt"], "", 1)
                self.assertIn("sketch.js", instructions)
                self.assertNotIn(row["id"], instructions)
                self.assertNotIn(row["family"], instructions)
                self.assertEqual(sample.metadata["family"], row["family"])
                self.assertEqual(sample.metadata["seed"], row["seed"])


class P5ScoreTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        encoded = base64.b64encode(SKETCH.encode()).decode("ascii")
        self.agent = SimpleNamespace(exec=AsyncMock(return_value=ExecResult(True, 0, encoded, "")))
        self.renderer = SimpleNamespace(
            exec=AsyncMock(return_value=ExecResult(True, 0, "", "")),
            read_file=AsyncMock(),
        )
        sandboxes = {None: self.agent, "renderer": self.renderer}
        self.transcript = Mock()
        self.enterContext(patch.object(p5js, "sandbox", side_effect=lambda name=None: sandboxes[name]))
        self.enterContext(patch.object(p5js, "transcript", return_value=self.transcript))

    async def score(self):
        state = SimpleNamespace(metadata={"seed": 179, "family": "tessellation"})
        score = await p5js.render_score()(state, Target(""))
        artifacts = {}
        for call in self.transcript.info.call_args_list:
            self.assertEqual(call.kwargs["source"], "p5js")
            artifacts.update(call.args[0] if call.args else call.kwargs["data"])
        return score, artifacts

    async def test_success_records_source_and_render_with_sample_seed(self):
        image = io.BytesIO()
        Image.new("RGB", (1920, 1200), "navy").save(image, format="PNG")
        png = image.getvalue()
        self.renderer.read_file.return_value = png

        score, artifacts = await self.score()

        self.assertEqual(score.value, {"render_valid": 1})
        self.agent.exec.assert_awaited_once()
        self.assertIn("/home/artsy/sketch.js", self.agent.exec.call_args.args[0])
        self.renderer.exec.assert_awaited_once()
        command = self.renderer.exec.call_args.args[0]
        self.assertEqual(command[command.index("--seed") + 1], "179")
        self.assertIn("--artsy-size", command)
        self.assertEqual(self.renderer.exec.call_args.kwargs["input"], SKETCH)
        self.assertIs(self.renderer.read_file.call_args.kwargs["text"], False)
        self.assertEqual(artifacts["sketch.js"], SKETCH)
        self.assertEqual(
            artifacts["artwork.png"],
            "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
        )

    async def test_missing_sketch_scores_zero_without_rendering(self):
        self.agent.exec.return_value = ExecResult(
            False, 2, "", "Expected a readable regular file at sketch.js.",
        )
        score, artifacts = await self.score()
        self.assertEqual(score.value, {"render_valid": 0})
        self.assertEqual(artifacts, {})
        self.renderer.exec.assert_not_awaited()

    async def test_invalid_png_preserves_source_and_scores_zero(self):
        self.renderer.read_file.return_value = b"garbled image"
        score, artifacts = await self.score()
        self.assertEqual(score.value, {"render_valid": 0})
        self.assertEqual(artifacts, {"sketch.js": SKETCH})

    async def test_render_timeout_preserves_source_and_scores_zero(self):
        self.renderer.exec.side_effect = [
            ExecResult(False, 137, "", ""),
            ExecResult(True, 0, "", ""),
        ]
        score, artifacts = await self.score()
        self.assertEqual(score.value, {"render_valid": 0})
        self.assertEqual(artifacts, {"sketch.js": SKETCH})
        self.assertEqual(self.renderer.exec.await_count, 2)
        self.renderer.read_file.assert_not_awaited()

    async def test_renderer_infrastructure_error_propagates(self):
        self.renderer.exec.side_effect = [
            ExecResult(False, 1, "", "Renderer unavailable"),
            ExecResult(False, 1, "", "Renderer unavailable"),
        ]
        with self.assertRaisesRegex(RuntimeError, "Renderer unavailable"):
            await self.score()
        self.renderer.read_file.assert_not_awaited()
