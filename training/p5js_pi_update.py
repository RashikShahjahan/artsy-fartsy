"""One GRPO update over the sampled policy calls in Pi episodes."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import math
from typing import TYPE_CHECKING, cast

import tinker
from tinker_cookbook.supervised.common import create_rightshifted_model_input_and_leftshifted_targets

from training.p5js_grpo import grpo_loss, microbatches, validate_logprobs

if TYPE_CHECKING:
    from training.p5js_pi_policy import PolicyCall

Completion = tuple[int, Sequence[float], Sequence[float], float]
Episode = tuple[Sequence["PolicyCall"], float]


async def training_example(
    turn: PolicyCall, advantage: float, reference: tinker.SamplingClient, gate: asyncio.Semaphore,
) -> tuple[tinker.Datum, Completion] | None:
    """Attach reference scores to the same multimodal prompt and tokens used at sampling."""
    tokens = turn.tokens
    validate_logprobs(turn.logprobs, len(tokens))
    if not tokens:
        return None
    prompt_length = turn.prompt.length
    if prompt_length < 1:
        raise ValueError("A sampled policy call requires a nonempty prompt")
    full = turn.prompt.append(tinker.EncodedTextChunk(tokens=list(tokens)))
    async with gate:
        scored = await reference.compute_logprobs(full, prompt_logprobs_last_n=len(tokens))
    if len(scored) != full.length:
        raise ValueError("Reference and sampled sequence lengths differ")
    ref = scored[prompt_length:]
    validate_logprobs(ref, len(tokens))

    model_input, targets = create_rightshifted_model_input_and_leftshifted_targets(full.chunks)
    datum = tinker.Datum(model_input=model_input, loss_fn_inputs={
        "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
    })
    # Positions before start are context only, including tool output, images,
    # and earlier assistant messages. Their loss gradients stay zero.
    return datum, (prompt_length - 1, turn.logprobs, cast(list[float], ref), advantage)


def _episode_loss(completions: Sequence[tuple[Completion, float]], episode_count: int, beta: float):
    # The single-turn objective averages over that turn's tokens. Each turn's
    # share restores an average over its whole episode, even across microbatches.
    turn_losses = [grpo_loss([completion], episode_count / share, beta) for completion, share in completions]

    def loss_fn(data, logprobs):
        losses = []
        metrics = {"policy_loss": 0.0, "reference_kl": 0.0}
        for datum, logp, turn_loss in zip(data, logprobs, turn_losses, strict=True):
            contribution, turn_metrics = turn_loss([datum], [logp])
            losses.append(contribution)
            for key in metrics:
                metrics[key] += turn_metrics[key]
        return sum(losses), metrics

    return loss_fn


async def optim_update(
    client: tinker.TrainingClient,
    reference: tinker.SamplingClient,
    groups: Sequence[Sequence[Episode]],
    *,
    learning_rate: float,
    kl_beta: float,
    concurrency: int,
    microbatch_tokens: int | None = None,
) -> dict:
    """Apply one Adam step after all selected episodes have been graded."""
    if concurrency < 1:
        raise ValueError("Reference-scoring concurrency must be positive")
    episode_count = sum(map(len, groups))
    turns_to_score = []
    for group in groups:
        rewards = [reward for _, reward in group]
        if len(rewards) < 2 or not all(math.isfinite(reward) for reward in rewards):
            raise ValueError("Each GRPO group requires at least two finite terminal rewards")
        mean = sum(rewards) / len(rewards)
        scale = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards))
        for turns, reward in group:
            advantage = (reward - mean) / scale if scale else 0.0
            token_count = sum(len(turn.tokens) for turn in turns)
            for turn in turns:
                if turn.tokens:
                    turns_to_score.append((turn, advantage, len(turn.tokens) / token_count))
                elif turn.logprobs:
                    raise ValueError("Received behavior log probabilities for an empty policy call")

    if not any(advantage for _, advantage, _ in turns_to_score):
        raise ValueError("The selected groups have no nonzero task advantages on sampled tokens")
    gate = asyncio.Semaphore(concurrency)
    examples = await asyncio.gather(*(
        training_example(turn, advantage, reference, gate) for turn, advantage, _ in turns_to_score
    ))
    weighted_examples = []
    for example, (_, _, share) in zip(examples, turns_to_score, strict=True):
        if example is not None:
            datum, completion = example
            weighted_examples.append((datum, (completion, share)))
    # Materialize and validate every batch before submitting any gradients.
    batches = list(microbatches(weighted_examples, microbatch_tokens))
    metrics = {"policy_loss": 0.0, "reference_kl": 0.0}
    for batch in batches:
        data, completions = zip(*batch, strict=True)
        loss_fn = _episode_loss(completions, episode_count, kl_beta)
        result = await client.forward_backward_custom(list(data), loss_fn)
        for key in metrics:
            metrics[key] += result.metrics[key]
    result = await client.optim_step(tinker.AdamParams(
        learning_rate=learning_rate, beta1=0.9, beta2=0.95, grad_clip_norm=1.0,
    ))
    return {
        "optimized_episodes": episode_count,
        "optimized_turns": len(weighted_examples),
        "optimized_tokens": sum(len(turn.tokens) for turn, _, _ in turns_to_score),
        "microbatches": len(batches),
        "loss_metrics": metrics,
        "optimizer_metrics": result.metrics,
    }
