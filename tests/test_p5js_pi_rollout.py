"""Opt-in real-Pi collection test using a scripted native Inkling sampler."""

import base64
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import AsyncMock


PI_IMAGE = os.getenv("P5JS_PI_TEST_IMAGE")
HAS_INSPECT = find_spec("inspect_ai") is not None and find_spec("inspect_swe") is not None
SEED = 73
BRIEF = "Draw a single centered red circle on a light gray background."


def _assistant_tokens(renderer, *, tool=None, arguments=None):
    from tinker_cookbook.renderers import ToolCall

    from training.p5js_cookbook import POLICY_EFFORT

    messages = [{"role": "user", "content": BRIEF}]
    assistant = {"role": "assistant", "content": [{"type": "thinking", "thinking": "Draw the circle."}]}
    if tool is None:
        assistant["content"].append({"type": "text", "text": "The circle is finished."})
    else:
        assistant["tool_calls"] = [ToolCall(id="call", function=ToolCall.FunctionBody(
            name=tool, arguments=json.dumps(arguments),
        ))]
    prefix = renderer.build_generation_prompt(messages, effort=POLICY_EFFORT)
    completion = renderer.build_generation_prompt([*messages, assistant], effort=POLICY_EFFORT)
    tokens = completion.to_ints()[prefix.length:]
    stop, = renderer.get_stop_sequences()
    return tuple(tokens[:tokens.index(stop)])


@unittest.skipUnless(HAS_INSPECT, "requires the optional Inkling Pi dependencies")
@unittest.skipUnless(PI_IMAGE, "set P5JS_PI_TEST_IMAGE to run with real Pi and Chromium")
class PiRolloutTests(unittest.IsolatedAsyncioTestCase):
    async def test_collect_round_trips_native_behavior_and_images_for_two_draws(self):
        from inspect_ai.log import read_eval_log
        from inspect_ai.model import ContentImage, ModelOutput, get_model
        from PIL import Image
        import tinker

        from training.p5js_cookbook import make_policy_renderer
        from training.p5js_pi_grpo import collect, episode_samples, load_groups, load_prompts

        red = ("function setup(){pixelDensity(1);createCanvas(1920,1200);"
               "background(242);noStroke();fill(255,0,0);circle(960,600,400);}")
        blue = red.replace("fill(255,0,0)", "fill(0,0,255)")
        rows = load_prompts(json.dumps({"id": "pi-training-smoke", "prompt": BRIEF}).encode(), 1)
        groups = episode_samples(rows, group_size=2, seed=SEED)
        samples, = groups
        renderer = make_policy_renderer()
        finish = _assistant_tokens(renderer)
        write_red = _assistant_tokens(renderer, tool="write", arguments={"path": "sketch.js", "content": red})
        write_blue = _assistant_tokens(renderer, tool="write", arguments={"path": "sketch.js", "content": blue})
        render = _assistant_tokens(renderer, tool="bash", arguments={
            "command": f"python /opt/artsy/render.py --artsy-size --seed {SEED} < sketch.js > frame.png",
        })
        read = _assistant_tokens(renderer, tool="read", arguments={"path": "frame.png"})
        scripts = [(write_red, render, read, finish), (write_blue, finish)]
        scripted = {}
        draw_seeds = []
        for sample, script in zip(samples, scripts, strict=True):
            seeds = []
            for turn, tokens in enumerate(script):
                digest = sha256(f"{sample.metadata['sampling_seed']}:{turn}".encode()).digest()
                request_seed = int.from_bytes(digest[:4], "big") % (2**31)
                seeds.append(request_seed)
                logprobs = (-0.125 * (len(scripted) + 1),) * len(tokens)
                scripted[request_seed] = SimpleNamespace(tokens=tokens, logprobs=logprobs, stop_reason="stop")
            draw_seeds.append(seeds)

        observed = {}

        async def sample_policy(prompt, count, params):
            self.assertEqual(count, 1)
            self.assertNotIn(params.seed, observed)
            observed[params.seed] = prompt
            return SimpleNamespace(sequences=[scripted[params.seed]])

        sampler = SimpleNamespace(sample=AsyncMock(side_effect=sample_policy))

        def decode_frame(data_url):
            self.assertTrue(data_url.startswith("data:image/png;base64,"))
            png = base64.b64decode(data_url.split(",", 1)[1], validate=True)
            with Image.open(BytesIO(png)) as frame:
                self.assertEqual(frame.size, (1920, 1200))
                return png, frame.convert("RGB").getpixel((960, 600))

        grades = {(255, 0, 0): 4, (0, 0, 255): 2}

        def judge(messages, tools, choice, config):
            self.assertEqual(messages[1].text, BRIEF)
            image = messages[1].content[-1]
            self.assertIsInstance(image, ContentImage)
            _, color = decode_frame(image.image)
            return ModelOutput.from_content("grader", json.dumps({
                "adherence_score": grades[color], "visible_text": False, "recognizable_subject": False,
                "evidence": "A single centered circle is visible.",
            }))

        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(run_dir=Path(directory), image=PI_IMAGE, token_limit=1024, concurrency=2)
            await collect(args, groups, sampler, renderer,
                          get_model("mockllm/pi-rollout-grader", custom_outputs=judge, memoize=False))
            draws, = load_groups(args.run_dir, groups)
            self.assertEqual(sampler.sample.await_count, 6)
            self.assertEqual([len(calls) for calls, _ in draws], [4, 2])
            self.assertEqual([reward for _, reward in draws], [1, 0.5])
            for (calls, _), seeds in zip(draws, draw_seeds, strict=True):
                for call, request_seed in zip(calls, seeds, strict=True):
                    behavior = scripted[request_seed]
                    self.assertEqual(call.tokens, behavior.tokens)
                    self.assertEqual(call.logprobs, behavior.logprobs)
                    self.assertEqual(call.prompt.model_dump(mode="json"), observed[request_seed].model_dump(mode="json"))
            image_counts = [
                [sum(isinstance(chunk, tinker.types.ImageChunk) for chunk in call.prompt.chunks) for call in calls]
                for calls, _ in draws
            ]
            self.assertEqual(image_counts, [[0, 0, 0, 1], [0, 0]])

            record = json.loads((args.run_dir / "episodes" / f"{samples[0].id}.json").read_bytes())
            log = read_eval_log(record["eval_log"], resolve_attachments=True)
            saved = {sample.id: sample.store["final"] for sample in log.samples}
            for sample, source, color in zip(samples, (red, blue), ((255, 0, 0), (0, 0, 255)), strict=True):
                final = saved[sample.id]
                png, pixel = decode_frame(final["frame"])
                self.assertEqual(final["source"], source)
                self.assertEqual(final["status"], "rendered")
                self.assertEqual(final["image_sha256"], sha256(png).hexdigest())
                self.assertEqual(pixel, color)
