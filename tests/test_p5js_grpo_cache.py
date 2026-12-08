"""Offline coverage for reward-contract migration and optimizer commit safety."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image
import tinker

from training import p5js_cookbook, p5js_env, p5js_grpo as grpo
from training.run_store import atomic_json


class RewardCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.run_dir = Path(self.enterContext(TemporaryDirectory()))
        self.args = SimpleNamespace(
            run_dir=self.run_dir, seed=100, groups=1, group_size=2, concurrency=1,
            update_groups=1, microbatch_tokens=None, learning_rate=1e-5, kl_beta=0.02, reward="code",
        )
        self.rows = [{"id": "draw", "prompt": "Draw a line."}]
        self.renderer = SimpleNamespace(
            build_generation_prompt=lambda *args, **kwargs: tinker.ModelInput.from_ints([3]),
            get_stop_sequences=lambda: [42],
            parse_response=lambda tokens: (
                {"content": f"function setup() {{ /* draw {tokens[0]} */ }}"},
                SimpleNamespace(is_clean=True),
            ),
        )
        png = BytesIO()
        frame = Image.new("RGB", p5js_env.CANVAS_SIZE, "white")
        frame.putpixel((3, 5), (0, 0, 0))
        frame.save(png, format="PNG")
        self.render = AsyncMock(return_value=png.getvalue())
        self.judge = AsyncMock(return_value=3)
        self.factory = p5js_cookbook.P5EnvFactory(self.renderer, self.render, code_judge=self.judge)
        self.sampler = SimpleNamespace(sample=AsyncMock(side_effect=[
            SimpleNamespace(sequences=[SimpleNamespace(tokens=[token], logprobs=[-0.2], stop_reason="stop")])
            for token in (5, 6)
        ]))
        self.contract = grpo.reward_contract("image-one", self.renderer, {})

    async def collect(self, contract=None, legacy_image=None):
        contract = contract or self.contract
        grpo.activate_reward_contract(self.run_dir, contract)
        return await grpo.collect(self.args, self.factory, self.sampler, self.rows, contract, legacy_image)

    def artifact(self, draw, name):
        return self.run_dir / "rollouts" / f"000-{draw:02d}" / name

    async def test_cutoff_change_during_partial_retry_reuses_samples_and_frames(self):
        self.judge.side_effect = [3, RuntimeError("pending")]
        with self.assertRaisesRegex(RuntimeError, "1 rollouts remain pending"):
            await self.collect()
        self.assertEqual(grpo.read_json(self.artifact(0, "result.json"))["reward"], 0)
        self.assertFalse(self.artifact(1, "result.json").exists())
        atomic_json(self.run_dir / "summary.json", {"stale": True})

        with patch.object(p5js_env, "MIN_ADHERENCE", 3):
            changed = grpo.reward_contract("image-one", self.renderer, {})
            self.judge.side_effect = [3, RuntimeError("pending again")]
            with self.assertRaisesRegex(RuntimeError, "1 rollouts remain pending"):
                await self.collect(changed)
            self.assertFalse((self.run_dir / "summary.json").exists())
            self.assertEqual(grpo.read_json(self.artifact(0, "result.json"))["reward"], 1)
            self.assertFalse(self.artifact(1, "result.json").exists())

            self.judge.side_effect = [3]
            outcomes = await self.collect(changed)
        identity = grpo.fingerprint(changed)
        self.assertNotEqual(identity, grpo.fingerprint(self.contract))
        self.assertEqual([result["reward"] for _, result in outcomes], [1, 1])
        self.assertEqual({result["reward_fingerprint"] for _, result in outcomes}, {identity})
        summary = grpo.read_json(self.run_dir / "summary.json")
        self.assertEqual(summary["rewards"], {"1": 2})
        self.assertEqual(summary["reward_fingerprint"], identity)
        self.assertEqual(self.sampler.sample.await_count, 2)
        self.assertEqual(self.render.await_count, 2)
        self.assertEqual(self.judge.await_count, 5)

    async def test_legacy_grades_are_replaced_and_old_frames_adopted_by_image(self):
        await self.collect()
        for draw in range(2):
            self.artifact(draw, "frame.json").unlink()
            atomic_json(self.artifact(draw, "result.json"), {"reward": 1})
        self.judge.reset_mock()
        outcomes = await self.collect(legacy_image="image-one")
        self.assertEqual([result["reward"] for _, result in outcomes], [0, 0])
        self.assertEqual(self.judge.await_count, 2)
        self.assertEqual(self.render.await_count, 2)

        changed_image = grpo.reward_contract("image-two", self.renderer, {})
        await self.collect(changed_image, legacy_image="image-one")
        self.assertEqual(self.render.await_count, 4)
        self.assertEqual(self.sampler.sample.await_count, 2)
        self.assertEqual(grpo.read_json(self.artifact(0, "frame.json"))["render"]["image"], "image-two")

    async def test_complete_matching_summary_preserves_elapsed_time(self):
        await self.collect()
        path = self.run_dir / "summary.json"
        summary = grpo.read_json(path)
        summary["elapsed_seconds"] = 123.4
        atomic_json(path, summary)
        await self.collect()
        self.assertEqual(grpo.read_json(path), summary)
        self.assertEqual(self.judge.await_count, 2)

    async def test_switching_to_runtime_regrades_cached_frames_without_adherence_calls(self):
        await self.collect()
        self.factory = p5js_cookbook.P5EnvFactory(self.renderer, self.render, runtime_only=True)
        contract = grpo.reward_contract("image-one", self.renderer, {}, "runtime")
        outcomes = await self.collect(contract)
        self.assertNotEqual(grpo.fingerprint(contract), grpo.fingerprint(self.contract))
        for _, result in outcomes:
            self.assertEqual((result["reward"], result["logs"]["status"]), (1, "rendered"))
            self.assertEqual(result["metrics"]["p5js/judged"], 0)
            self.assertEqual(result["metrics"]["p5js/usable"], 0)
        self.assertEqual(self.judge.await_count, 2)
        self.assertEqual(self.render.await_count, 2)
        self.assertEqual(self.sampler.sample.await_count, 2)

    async def test_optimizer_refuses_mixed_grades_and_mismatched_commits(self):
        outcomes = await self.collect()
        service = Mock()
        identity = grpo.fingerprint(self.contract)
        outcomes[0][1]["reward_fingerprint"] = "old"
        with self.assertRaisesRegex(ValueError, "active reward contract"):
            await grpo.update(self.args, service, {}, None, outcomes, identity)
        self.assertFalse((self.run_dir / "update-settings.json").exists())

        checkpoint = {"state_path": "saved", "reward_fingerprint": "old"}
        atomic_json(self.run_dir / "update.json", checkpoint)
        with self.assertRaisesRegex(ValueError, "committed optimizer update"):
            await grpo.update(self.args, service, {}, None, outcomes, identity)
        self.assertEqual(grpo.read_json(self.run_dir / "update.json"), checkpoint)
        self.assertEqual(service.mock_calls, [])

    async def test_historical_commit_only_exports_sampler(self):
        checkpoint = {"step": 1, "state_path": "saved"}
        atomic_json(self.run_dir / "update.json", checkpoint)
        client = SimpleNamespace(save_weights_for_sampler=AsyncMock(return_value=SimpleNamespace(path="sampler")))
        service = SimpleNamespace(create_training_client_from_state_with_optimizer=AsyncMock(return_value=client))
        await grpo.update(self.args, service, {}, None, None, None)
        service.create_training_client_from_state_with_optimizer.assert_awaited_once_with("saved")
        self.assertEqual(grpo.read_json(self.run_dir / "final.json"), {**checkpoint, "sampler_path": "sampler"})
        self.assertFalse((self.run_dir / "summary.json").exists())

    async def test_historical_final_preserves_summary_without_a_judge_or_sampler(self):
        self.args.parent_final = self.run_dir / "parent-final.json"
        self.args.parent_manifest = self.run_dir / "parent-manifest.json"
        self.args.prompts = self.run_dir / "prompts.jsonl"
        self.args.image = "image-two"
        self.args.no_update = False
        atomic_json(self.args.parent_final, {})
        atomic_json(self.args.parent_manifest, {})
        self.args.prompts.write_text('{"id":"test","prompt":"Draw a line."}\n')
        summary = {"rewards": {"1": 2}}
        final = {"step": 1, "state_path": "historical", "sampler_path": "historical-sampler"}
        settings = {"groups": 1, "learning_rate": 1e-5, "kl_beta": 0.02, "microbatch_tokens": 4}
        atomic_json(self.run_dir / "summary.json", summary)
        atomic_json(self.run_dir / "final.json", final)
        atomic_json(self.run_dir / "update-settings.json", settings)
        with (
            patch.object(grpo, "validate_parent"),
            patch.object(grpo, "bind_sampling_manifest", return_value="image-one"),
            patch.object(grpo, "make_policy_renderer") as renderer,
            patch.object(grpo.tinker, "ServiceClient") as service,
        ):
            await grpo.run(self.args)
            self.args.learning_rate *= 2
            with self.assertRaisesRegex(ValueError, "Incompatible run settings: learning_rate"):
                await grpo.run(self.args)
            self.args.no_update = True
            await grpo.run(self.args)
        renderer.assert_not_called()
        service.assert_not_called()
        self.assertEqual(grpo.read_json(self.run_dir / "final.json"), final)
        self.assertEqual(grpo.read_json(self.run_dir / "summary.json"), summary)
        self.assertEqual(grpo.read_json(self.run_dir / "update-settings.json"), settings)
