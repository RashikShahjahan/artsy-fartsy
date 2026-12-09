"""Offline checks for alignment and weighting of Pi GRPO updates."""

import asyncio
import math
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import tinker
import torch

from training.p5js_pi_update import optim_update, training_example


def policy_call(prompt, tokens):
    return SimpleNamespace(prompt=prompt, tokens=tokens, logprobs=(-0.5,) * len(tokens))


def completed(value):
    future = asyncio.get_running_loop().create_future()
    future.set_result(value)
    return future


class PiUpdateTests(unittest.IsolatedAsyncioTestCase):
    async def test_multimodal_reference_and_training_target_alignment(self):
        image = tinker.types.ImageChunk(data=b"frame", format="png", expected_tokens=3)
        prompt = tinker.ModelInput(chunks=[
            tinker.EncodedTextChunk(tokens=[10, 11]), image, tinker.EncodedTextChunk(tokens=[12]),
        ])
        turn = policy_call(prompt, (20, 21))
        reference = SimpleNamespace(compute_logprobs=Mock(return_value=completed([None] * 6 + [-0.7, -0.8])))

        datum, completion = await training_example(turn, 1.0, reference, asyncio.Semaphore(1))

        reference.compute_logprobs.assert_called_once_with(
            prompt.append(tinker.EncodedTextChunk(tokens=[20, 21])), prompt_logprobs_last_n=2,
        )
        self.assertEqual(datum.model_input.chunks, prompt.chunks + [tinker.EncodedTextChunk(tokens=[20])])
        self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, [11, 0, 0, 0, 12, 20, 21])
        self.assertEqual(datum.loss_fn_inputs["logprobs"].data, [0.0] * 5 + [-0.5, -0.5])
        self.assertEqual(datum.loss_fn_inputs["advantages"].data, [0.0] * 5 + [1.0, 1.0])
        self.assertEqual(completion, (5, (-0.5, -0.5), [-0.7, -0.8], 1.0))

    async def test_centered_advantages_filter_ties_and_step_after_each_episode_batch(self):
        image = tinker.types.ImageChunk(data=b"frame", format="png", expected_tokens=3)
        prompt = tinker.ModelInput(chunks=[
            tinker.EncodedTextChunk(tokens=[1, 2]), image, tinker.EncodedTextChunk(tokens=[3]),
        ])
        groups = []
        episodes = []
        for start in range(100, 136, 3):
            groups.append([([policy_call(prompt, (start + i,))], reward)
                           for i, reward in enumerate((-1.0, 1.0, 1.0))])
            episodes.extend((start + i, advantage)
                            for i, advantage in enumerate((-4 / 3, 2 / 3, 2 / 3)))
        groups.append([([policy_call(prompt, (200,))], 1.0)] * 2)

        reference = Mock()
        client = Mock()
        client.forward_backward.side_effect = lambda *_args, **_kwargs: completed(
            SimpleNamespace(metrics={"loss:sum": 1.0}),
        )
        client.optim_step.side_effect = lambda _params: completed(SimpleNamespace(metrics={"step": 1}))
        result = await optim_update(
            client, reference, groups, learning_rate=1e-5, concurrency=1, microbatch_tokens=48, seed=42,
        )

        expected = episodes.copy()
        random.Random(42).shuffle(expected)
        actual = []
        episode_counts = []
        for rpc in client.mock_calls:
            if rpc[0] == "optim_step":
                params = rpc.args[0]
                self.assertEqual((params.learning_rate, params.beta1, params.beta2, params.eps), (1e-5, .9, .95, 1e-8))
                self.assertEqual(params.grad_clip_norm, 0.0)
                episode_counts.append(len(actual) - sum(episode_counts))
                continue
            self.assertEqual(rpc[0], "forward_backward")
            self.assertEqual(rpc.kwargs, {"loss_fn": "importance_sampling"})
            for datum in rpc.args[0]:
                self.assertEqual(datum.model_input.chunks, prompt.chunks)
                inputs = datum.loss_fn_inputs
                self.assertEqual(inputs["logprobs"].data, [0.0] * 5 + [-0.5])
                self.assertEqual(inputs["advantages"].data[:-1], [0.0] * 5)
                actual.append((inputs["target_tokens"].data[-1], inputs["advantages"].data[-1]))
        self.assertEqual(episode_counts, [32, 4])
        self.assertEqual(len(actual), len(expected))
        for (actual_token, actual_advantage), (expected_token, expected_advantage) in zip(actual, expected, strict=True):
            self.assertEqual(actual_token, expected_token)
            self.assertAlmostEqual(actual_advantage, expected_advantage)
        self.assertEqual(result["retained_groups"], 12)
        self.assertEqual(result["retained_episodes"], 36)
        self.assertEqual(result["optimizer_steps"], 2)
        self.assertEqual(result["microbatches"], 5)
        self.assertEqual(result["loss_metrics"], {"loss:sum": 5.0})
        self.assertEqual(reference.mock_calls, [])

    async def test_tied_groups_do_not_apply_gradients_or_score_reference(self):
        prompt = tinker.ModelInput.from_ints([1, 2])
        groups = [[([policy_call(prompt, (3,))], -1.0), ([policy_call(prompt, (4,))], -1.0)]]
        client = Mock()
        reference = Mock()

        result = await optim_update(client, reference, groups, learning_rate=1e-5, concurrency=1)

        self.assertEqual(result["retained_groups"], 0)
        self.assertEqual(result["retained_episodes"], 0)
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertEqual(client.mock_calls, [])
        self.assertEqual(reference.mock_calls, [])

    async def test_retained_episodes_need_an_advantage_on_sampled_tokens(self):
        prompt = tinker.ModelInput.from_ints([1, 2])
        groups = [[([], -1.0), ([policy_call(prompt, (3,))], 0.0), ([], 1.0)]]
        client = Mock()
        reference = Mock()

        with self.assertRaisesRegex(ValueError, "no nonzero task advantages on sampled tokens"):
            await optim_update(client, reference, groups, learning_rate=1e-5, concurrency=1)

        self.assertEqual(client.mock_calls, [])
        self.assertEqual(reference.mock_calls, [])

    async def test_oversized_sequence_is_rejected_before_any_step(self):
        short = policy_call(tinker.ModelInput.from_ints([1, 2]), (3,))
        long = policy_call(tinker.ModelInput.from_ints([1, 2, 3]), (4, 5))
        groups = [[([short], -1.0), ([long], 1.0)]]
        client = Mock()
        reference = Mock()

        with self.assertRaisesRegex(ValueError, "exceeding --microbatch-tokens"):
            await optim_update(
                client, reference, groups, learning_rate=1e-5, concurrency=1,
                batch_size=1, microbatch_tokens=3,
            )

        self.assertEqual(client.mock_calls, [])
        self.assertEqual(reference.mock_calls, [])

    async def test_episode_weight_and_context_mask_survive_microbatching(self):
        first = policy_call(tinker.ModelInput.from_ints([1, 2]), (3,))
        revision = policy_call(tinker.ModelInput.from_ints([1, 2, 3, 4]), (5, 6))
        other = policy_call(tinker.ModelInput.from_ints([1, 2]), (7, 8))

        def score(prompt, prompt_logprobs_last_n):
            return completed([None] * (prompt.length - prompt_logprobs_last_n) + [-0.7] * prompt_logprobs_last_n)

        gradients = []

        def forward_backward(data, loss_fn):
            logprobs = [torch.full((datum.model_input.length,), -0.5, requires_grad=True) for datum in data]
            loss, metrics = loss_fn(data, logprobs)
            loss.backward()
            gradients.extend(rows.grad.tolist() for rows in logprobs)
            return completed(SimpleNamespace(metrics=metrics))

        reference = SimpleNamespace(compute_logprobs=Mock(side_effect=score))
        client = SimpleNamespace(
            forward_backward_custom=Mock(side_effect=forward_backward),
            optim_step=Mock(return_value=completed(SimpleNamespace(metrics={"step": 1}))),
        )
        result = await optim_update(
            client, reference, [[([first, revision], 1.0), ([other], -1.0)]],
            learning_rate=1e-5, kl_beta=0.1, concurrency=2, microbatch_tokens=5,
        )
        self.assertEqual(result["optimized_episodes"], 2)
        self.assertEqual(result["optimized_turns"], 3)
        self.assertEqual(result["optimized_tokens"], 5)
        self.assertEqual(result["microbatches"], 3)
        self.assertAlmostEqual(result["loss_metrics"]["policy_loss"], 0.0)
        self.assertAlmostEqual(result["loss_metrics"]["reference_kl"], math.expm1(-0.2) + 0.2)
        client.optim_step.assert_called_once()
        self.assertEqual(client.forward_backward_custom.call_count, 3)
        gradient = (-1 + 0.02) / 6
        negative_episode_gradient = (1 + 0.02) / 4
        for actual, expected in zip(gradients, [
            [0, gradient], [0, 0, 0, gradient, gradient], [0, negative_episode_gradient, negative_episode_gradient],
        ], strict=True):
            for value, target in zip(actual, expected, strict=True):
                self.assertAlmostEqual(value, target)


if __name__ == "__main__":
    unittest.main()
