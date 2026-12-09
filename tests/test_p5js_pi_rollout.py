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
from unittest.mock import AsyncMock, patch


PI_IMAGE = os.getenv("P5JS_PI_TEST_IMAGE")
HAS_INSPECT = find_spec("inspect_ai") is not None and find_spec("inspect_swe") is not None
SEED = 73
BRIEF = "Draw a single centered red circle on a light gray background."


def _record(status, reward, adherence, **fields):
    return {
        "status": status, "reward": reward, "visible_adherence": adherence,
        "calls": [], "sampled_tokens": 100, "policy_calls": 1, "renderer_preview_calls": 0,
        "image_reads": 0, "sketch_tool_calls": 1, "wall_time_seconds": 2.5,
        **fields,
    }


def _assistant_tokens(renderer, *, tool=None, arguments=None):
    from tinker_cookbook.renderers import ToolCall

    from training.p5js_pi_policy import POLICY_EFFORT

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
class PiRunnerTests(unittest.IsolatedAsyncioTestCase):
    def test_cli_defaults(self):
        from training.p5js_pi_grpo import main

        argv = ["p5js_pi_grpo", "--prompts", "prompts.jsonl", "--run-dir", "run", "--image", "image"]
        with patch("sys.argv", argv), patch("training.p5js_pi_grpo.run", new_callable=AsyncMock) as run:
            main()

        args, = run.await_args.args
        self.assertEqual((args.rank, args.groups, args.group_size, args.token_limit), (32, 128, 4, 24_576))
        self.assertEqual((args.learning_rate, args.kl_beta, args.batch_size), (5e-5, 0.0, 32))
        self.assertEqual(args.mode, "interactive")

    async def test_child_round_restores_optimizer_and_records_settings(self):
        from training import p5js_pi_grpo as runner

        parent = {"state_path": "tinker://parent/state", "sampler_path": "tinker://parent/sampler"}
        client = SimpleNamespace(
            save_state=AsyncMock(return_value=SimpleNamespace(path="tinker://child/state")),
            save_weights_for_sampler=AsyncMock(return_value=SimpleNamespace(path="tinker://child/sampler")),
        )
        sampler = object()
        service = SimpleNamespace(
            create_training_client_from_state_with_optimizer=AsyncMock(return_value=client),
            create_sampling_client=AsyncMock(return_value=sampler),
        )
        episodes = [[([], 0.0), ([], 1.0)]]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "briefs.jsonl"
            prompts.write_text(json.dumps({"id": "pi-training-smoke", "prompt": BRIEF}))
            parent_final = root / "parent.json"
            parent_final.write_text(json.dumps(parent))
            args = SimpleNamespace(
                prompts=prompts, run_dir=root / "run", image="image", parent_final=parent_final,
                rank=32, groups=1, group_size=2, seed=SEED, token_limit=24_576, concurrency=2, mode="interactive",
                learning_rate=5e-5, kl_beta=0.0, microbatch_tokens=65_536, batch_size=32, no_update=False,
            )
            update = AsyncMock(return_value={"optimizer_steps": 1})
            with (
                patch.object(runner.tinker, "ServiceClient", return_value=service),
                patch.object(runner, "get_model"),
                patch.object(runner, "make_policy_renderer"),
                patch.object(runner, "collect", new_callable=AsyncMock),
                patch.object(runner, "load_episode_records", return_value=[[
                    _record("blank", 0.0, None), _record("rendered", 1.0, 4),
                ]]),
                patch.object(runner, "optim_update", update),
                patch("builtins.print"),
            ):
                await runner.run(args)

            manifest = json.loads((args.run_dir / "manifest.json").read_bytes())
            settings = json.loads((args.run_dir / "optimizer-settings.json").read_bytes())
            final = json.loads((args.run_dir / "final.json").read_bytes())

        self.assertEqual((manifest["temperature"], manifest["effort"]), (1.0, 0.3))
        self.assertEqual(manifest["mode"], "interactive")
        self.assertEqual(settings["batch_size"], 32)
        self.assertEqual(final["parent"], parent)
        service.create_sampling_client.assert_awaited_once_with(
            base_model=runner.POLICY_MODEL, model_path=parent["sampler_path"])
        service.create_training_client_from_state_with_optimizer.assert_awaited_once_with(
            parent["state_path"], base_model=runner.POLICY_MODEL)
        update.assert_awaited_once_with(
            client, sampler, episodes, learning_rate=5e-5, kl_beta=0.0, concurrency=2,
            microbatch_tokens=65_536, batch_size=32, seed=SEED)


    async def test_no_update_summarizes_all_groups_and_binds_mode(self):
        from training import p5js_pi_grpo as runner

        service = SimpleNamespace(create_sampling_client=AsyncMock())

        async def collect(args, groups, *_):
            self.assertEqual(args.mode, "one-write")
            self.assertEqual([len(group) for group in groups], [2, 2])
            results = [
                ("rendered", 1.0, 4), ("blank", 0.0, None),
                ("runtime_error", -1.0, None), ("rendered", 0.5, 2),
            ]
            episodes_dir = args.run_dir / "episodes"
            episodes_dir.mkdir()
            for sample, result in zip((sample for group in groups for sample in group), results, strict=True):
                episode = _record(*result, id=sample.id, brief_id=sample.metadata["brief_id"],
                                  seed=sample.metadata["seed"])
                runner.atomic_json(episodes_dir / f"{sample.id}.json", episode)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "briefs.jsonl"
            rows = [{"id": "circle", "prompt": BRIEF}, {"id": "square", "prompt": "Draw a blue square."}]
            prompts.write_text("\n".join(map(json.dumps, rows)))
            args = SimpleNamespace(prompts=prompts, run_dir=root / "run", image="image", parent_final=None,
                                   rank=32, groups=2, group_size=2, seed=SEED, token_limit=24_576,
                                   concurrency=2, mode="one-write", no_update=True)
            with (
                patch.object(runner.tinker, "ServiceClient", return_value=service),
                patch.object(runner, "get_model"),
                patch.object(runner, "make_policy_renderer"),
                patch.object(runner, "collect", side_effect=collect),
                patch.object(runner, "optim_update", new_callable=AsyncMock) as update,
                patch("builtins.print"),
            ):
                await runner.run(args)
                update.assert_not_awaited()
                summary = json.loads((args.run_dir / "summary.json").read_bytes())
                manifest = json.loads((args.run_dir / "manifest.json").read_bytes())
                self.assertFalse((args.run_dir / "optimizer-settings.json").exists())
                self.assertFalse((args.run_dir / "final.json").exists())
                args.mode = "interactive"
                with self.assertRaisesRegex(ValueError, "Incompatible run settings: .*mode"):
                    await runner.run(args)

        self.assertEqual((manifest["mode"], manifest["harness"]), ("one-write", "inspect-one-write"))
        self.assertEqual(summary["mode"], "one-write")
        self.assertEqual(summary["episodes"], 4)
        self.assertEqual(summary["groups_with_reward_variation"], 2)
        self.assertEqual(summary["mean_reward"], 0.125)
        self.assertEqual((summary["rendered_episodes"], summary["blank_episodes"], summary["failed_episodes"]), (2, 1, 1))
        self.assertEqual(summary["mean_visible_adherence"], 3)
        self.assertEqual(summary["sampled_tokens"], 400)
        self.assertEqual(summary["mean_wall_time_seconds"], 2.5)

    def test_episode_diagnostics_uses_inspect_messages_and_native_token_counts(self):
        from inspect_ai.model import ChatMessageAssistant
        from inspect_ai.tool import ToolCall

        from training.p5js_pi_grpo import episode_diagnostics

        tools = [
            ("write", {"path": "/home/artsy/sketch.js"}),
            ("edit", {"path": "other.js"}),
            ("bash", {"command": "python /opt/artsy/render.py < sketch.js > frame.png"}),
            ("read", {"path": "frame.png"}),
            ("read", {"path": "sketch.js"}),
        ]
        message = ChatMessageAssistant(content="", tool_calls=[
            ToolCall(id=str(index), function=name, arguments=arguments, type="function")
            for index, (name, arguments) in enumerate(tools)
        ])
        result = SimpleNamespace(messages=[message], total_time=2.5)
        calls = [SimpleNamespace(tokens=(1, 2)), SimpleNamespace(tokens=(3,))]
        self.assertEqual(episode_diagnostics(result, calls), {
            "sampled_tokens": 3, "policy_calls": 2, "renderer_preview_calls": 1,
            "image_reads": 1, "sketch_tool_calls": 1, "wall_time_seconds": 2.5,
        })


@unittest.skipUnless(HAS_INSPECT, "requires the optional Inkling Pi dependencies")
@unittest.skipUnless(PI_IMAGE, "set P5JS_PI_TEST_IMAGE to run with real Pi and Chromium")
class PiRolloutTests(unittest.IsolatedAsyncioTestCase):
    async def test_collect_round_trips_native_behavior_and_images_for_two_draws(self):
        await self._assert_rollout("interactive")

    async def test_collect_one_write_samples_once_and_grades_the_saved_frames(self):
        await self._assert_rollout("one-write")

    async def _assert_rollout(self, mode):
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
        groups = episode_samples(rows, group_size=2, seed=SEED, mode=mode)
        samples, = groups
        renderer = make_policy_renderer()
        finish = _assistant_tokens(renderer)
        write_red = _assistant_tokens(renderer, tool="write", arguments={"path": "sketch.js", "content": red})
        write_blue = _assistant_tokens(renderer, tool="write", arguments={"path": "sketch.js", "content": blue})
        render = _assistant_tokens(renderer, tool="bash", arguments={
            "command": f"python /opt/artsy/render.py --artsy-size --seed {SEED} < sketch.js > frame.png",
        })
        read = _assistant_tokens(renderer, tool="read", arguments={"path": "frame.png"})
        scripts = [(write_red,), (write_blue,)] if mode == "one-write" else [
            (write_red, render, read, finish), (write_blue, finish),
        ]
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
            self.assertEqual(params.temperature, 1.0)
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
            args = SimpleNamespace(run_dir=Path(directory), image=PI_IMAGE, token_limit=1024, concurrency=2,
                                   mode=mode)
            await collect(args, groups, sampler, renderer,
                          get_model("mockllm/pi-rollout-grader", custom_outputs=judge, memoize=False))
            draws, = load_groups(args.run_dir, groups)
            self.assertEqual(sampler.sample.await_count, sum(map(len, scripts)))
            self.assertEqual([len(calls) for calls, _ in draws], list(map(len, scripts)))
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
            self.assertEqual(image_counts, [[0], [0]] if mode == "one-write" else [[0, 0, 0, 1], [0, 0]])

            record = json.loads((args.run_dir / "episodes" / f"{samples[0].id}.json").read_bytes())
            self.assertEqual(record["visible_adherence"], 4)
            self.assertEqual(record["sampled_tokens"], sum(len(tokens) for tokens in scripts[0]))
            self.assertEqual(record["mode"], mode)
            self.assertEqual(record["sketch_tool_calls"], 1)
            self.assertEqual(record["renderer_preview_calls"], int(mode == "interactive"))
            self.assertEqual(record["image_reads"], int(mode == "interactive"))
            log = read_eval_log(record["eval_log"], resolve_attachments=True)
            saved = {sample.id: sample.store["final"] for sample in log.samples}
            for sample, source, color in zip(samples, (red, blue), ((255, 0, 0), (0, 0, 255)), strict=True):
                final = saved[sample.id]
                png, pixel = decode_frame(final["frame"])
                self.assertEqual(final["source"], source)
                self.assertEqual(final["status"], "rendered")
                self.assertEqual(final["image_sha256"], sha256(png).hexdigest())
                self.assertEqual(pixel, color)
