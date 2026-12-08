"""Offline checks for alignment and weighting of Pi GRPO updates."""

import asyncio
import math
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
        self.assertEqual(completion, (5, (-0.5, -0.5), [-0.7, -0.8], 1.0))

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
