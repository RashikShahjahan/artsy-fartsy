"""Optimize sampled policy calls from grouped Pi episodes."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import math
import random
from typing import TYPE_CHECKING, cast

import tinker
from tinker_cookbook.supervised.common import create_rightshifted_model_input_and_leftshifted_targets

from training.p5js_grpo import grpo_loss, microbatches, validate_logprobs

if TYPE_CHECKING:
    from training.p5js_pi_policy import PolicyCall

Completion = tuple[int, Sequence[float], Sequence[float], float]
Episode = tuple[Sequence["PolicyCall"], float]
DEFAULT_BATCH_SIZE = 32


def _sampled_sequence(turn: PolicyCall) -> tinker.ModelInput:
    if turn.prompt.length < 1:
        raise ValueError("A sampled policy call requires a nonempty prompt")
    return turn.prompt.append(tinker.EncodedTextChunk(tokens=list(turn.tokens)))


def _sampled_datum(turn: PolicyCall, advantage: float, full: tinker.ModelInput) -> tinker.Datum:
    context_length = turn.prompt.length - 1
    model_input, targets = create_rightshifted_model_input_and_leftshifted_targets(full.chunks)
    # Positions for prompt text, images and tool output have zero advantage.
    return tinker.Datum(model_input=model_input, loss_fn_inputs={
        "target_tokens": tinker.TensorData(data=targets, dtype="int64"),
        "logprobs": tinker.TensorData(data=[0.0] * context_length + list(turn.logprobs), dtype="float32"),
        "advantages": tinker.TensorData(data=[0.0] * context_length + [advantage] * len(turn.tokens),
                                        dtype="float32"),
    })


async def training_example(
    turn: PolicyCall, advantage: float, reference: tinker.SamplingClient, gate: asyncio.Semaphore,
) -> tuple[tinker.Datum, Completion] | None:
    """Attach reference scores to the same multimodal prompt and tokens used at sampling."""
    tokens = turn.tokens
    validate_logprobs(turn.logprobs, len(tokens))
    if not tokens:
        return None
    prompt_length = turn.prompt.length
    full = _sampled_sequence(turn)
    async with gate:
        scored = await reference.compute_logprobs(full, prompt_logprobs_last_n=len(tokens))
    if len(scored) != full.length:
        raise ValueError("Reference and sampled sequence lengths differ")
    ref = scored[prompt_length:]
    validate_logprobs(ref, len(tokens))

    return _sampled_datum(turn, advantage, full), (prompt_length - 1, turn.logprobs, cast(list[float], ref), advantage)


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
    kl_beta: float = 0.0,
    concurrency: int,
    microbatch_tokens: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 0,
) -> dict:
    """Apply one Adam step per batch of retained episodes."""
    if concurrency < 1:
        raise ValueError("Reference-scoring concurrency must be positive")
    if batch_size < 1:
        raise ValueError("Optimizer batch size must be positive")
    retained_groups = 0
    episodes = []
    has_signal = False
    for group in groups:
        rewards = [reward for _, reward in group]
        if len(rewards) < 2 or not all(math.isfinite(reward) for reward in rewards):
            raise ValueError("Each GRPO group requires at least two finite terminal rewards")
        if min(rewards) == max(rewards):
            continue
        retained_groups += 1
        mean = sum(rewards) / len(rewards)
        for turns, reward in group:
            sampled = []
            for turn in turns:
                validate_logprobs(turn.logprobs, len(turn.tokens))
                if not turn.tokens:
                    continue
                if turn.prompt.length < 1:
                    raise ValueError("A sampled policy call requires a nonempty prompt")
                length = turn.prompt.length + len(turn.tokens) - 1
                if microbatch_tokens is not None and length > microbatch_tokens:
                    raise ValueError(f"One training sequence has {length} tokens, exceeding --microbatch-tokens")
                sampled.append(turn)
            advantage = reward - mean
            has_signal |= bool(sampled) and advantage != 0.0
            episodes.append((sampled, advantage))

    if retained_groups and not has_signal:
        raise ValueError("The selected groups have no nonzero task advantages on sampled tokens")
    random.Random(seed).shuffle(episodes)
    gate = asyncio.Semaphore(concurrency)
    steps = microbatch_count = 0
    metrics = {}
    optimizer_metrics = {}
    adam = tinker.AdamParams(learning_rate=learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)

    optimized_episodes = optimized_turns = optimized_tokens = 0
    for offset in range(0, len(episodes), batch_size):
        batch_episodes = episodes[offset:offset + batch_size]
        turns_to_train = []
        for turns, advantage in batch_episodes:
            if not turns:
                continue
            optimized_episodes += 1
            token_count = sum(len(turn.tokens) for turn in turns)
            optimized_turns += len(turns)
            optimized_tokens += token_count
            turns_to_train.extend((turn, advantage, len(turn.tokens) / token_count) for turn in turns)
        if not turns_to_train:
            continue
        if kl_beta:
            examples = await asyncio.gather(*(
                training_example(turn, advantage, reference, gate) for turn, advantage, _ in turns_to_train
            ))
            entries = [
                (example[0], (example[1], share))
                for example, (_, _, share) in zip(examples, turns_to_train, strict=True)
                if example is not None
            ]
        else:
            entries = [
                (_sampled_datum(turn, advantage, _sampled_sequence(turn)), None)
                for turn, advantage, _ in turns_to_train
            ]
        for part in microbatches(entries, microbatch_tokens):
            microbatch_count += 1
            data, completions = zip(*part, strict=True)
            if kl_beta:
                loss_fn = _episode_loss(completions, len(batch_episodes), kl_beta)
                result = await client.forward_backward_custom(list(data), loss_fn)
                loss_keys = ("policy_loss", "reference_kl")
            else:
                result = await client.forward_backward(list(data), loss_fn="importance_sampling")
                loss_keys = ("loss:sum",)
            for key in loss_keys:
                if key in result.metrics:
                    metrics[key] = metrics.get(key, 0.0) + result.metrics[key]
        optimizer_metrics = (await client.optim_step(adam)).metrics
        steps += 1
    return {
        "retained_groups": retained_groups,
        "retained_episodes": len(episodes),
        "optimized_episodes": optimized_episodes,
        "optimized_turns": optimized_turns,
        "optimized_tokens": optimized_tokens,
        "optimizer_steps": steps,
        "microbatches": microbatch_count,
        "loss_metrics": metrics,
        "optimizer_metrics": optimizer_metrics,
    }
