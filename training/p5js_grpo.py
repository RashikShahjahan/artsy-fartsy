"""Collect single-turn p5.js rollouts and optionally take one GRPO pilot step."""
import argparse
import asyncio
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

from dotenv import load_dotenv
import tinker

from training.p5js_cookbook import (
    CODE_JUDGE_PROMPT,
    JUDGE_ATTEMPTS,
    POLICY_EFFORT,
    POLICY_MAX_TOKENS,
    POLICY_MODEL,
    POLICY_RENDERER,
    POLICY_TEMPERATURE,
    P5EnvFactory,
    make_policy_renderer,
)
from training.p5js_render import IMAGE_ID, render_sketch
from training.run_store import atomic_json, atomic_text, run_lock


PARENT = "tinker://4bbd4736-ba7d-5754-acca-ddf7819d8faa:train:0"
BENCHMARK = Path(__file__).resolve().parents[1] / "evaluation/abstract-p5js-target-v1/prompts.jsonl"


def read_json(path):
    return json.loads(path.read_bytes())


def validate_parent(final, manifest):
    expected_final = {
        "step": 125,
        "slot": 1,
        "state_path": f"{PARENT}/weights/abstract-reasoning-and-code-rolling-1",
        "sampler_path": f"{PARENT}/sampler_weights/abstract-reasoning-and-code-final",
    }
    expected_manifest = {
        "variant": "reasoning-and-code",
        "model": POLICY_MODEL,
        "rank": 64,
        "renderer": POLICY_RENDERER,
        "seed": 20261129,
        "examples": 2000,
        "steps": 125,
        "effort": POLICY_EFFORT,
        "dataset_sha256": "b8f6f7a42fa44cb9ddb5eea05625940a40892cc1f41edae2b9bf5c7db1dd26dc",
    }
    for label, actual, expected in (
        ("checkpoint", final, expected_final), ("manifest", manifest, expected_manifest),
    ):
        wrong = [key for key, value in expected.items() if actual.get(key) != value]
        if wrong:
            raise ValueError(f"The balanced 2k SFT parent {label} differs on: {', '.join(wrong)}")


def load_prompts(data, groups):
    held_out = [json.loads(line) for line in BENCHMARK.read_text().splitlines()]
    held_out_ids = {row["id"] for row in held_out}
    held_out_prompts = {" ".join(row["prompt"].split()).casefold() for row in held_out}
    rows = []
    ids = set()
    briefs = set()
    for line_number, line in enumerate(data.splitlines(), 1):
        row = json.loads(line)
        brief = row.get("prompt")
        ident = row.get("id", str(line_number))
        if not isinstance(brief, str) or not brief.strip() or not isinstance(ident, str) or not ident:
            raise ValueError(f"Invalid brief or ID on input line {line_number}")
        normalized = " ".join(brief.split()).casefold()
        if ident in ids or normalized in briefs:
            raise ValueError(f"Repeated brief or ID on input line {line_number}")
        if ident in held_out_ids or normalized in held_out_prompts:
            raise ValueError(f"Frozen benchmark brief on input line {line_number}")
        briefs.add(normalized)
        ids.add(ident)
        rows.append({"id": ident, "prompt": brief})
    if len(rows) < groups:
        raise ValueError(f"Requested {groups} groups and received {len(rows)} briefs")
    return rows[:groups]


def bind_manifest(path, config):
    if path.exists():
        previous = read_json(path)
        if previous != config:
            changed = sorted(key for key in config.keys() | previous.keys()
                             if config.get(key) != previous.get(key))
            raise ValueError(f"Incompatible run settings: {', '.join(changed)}")
    else:
        atomic_json(path, config)


def validate_logprobs(logprobs, count):
    if logprobs is None or len(logprobs) != count or any(
        lp is None or not math.isfinite(lp) or lp > 0 for lp in logprobs
    ):
        raise ValueError("Missing or invalid log probabilities for sampled tokens")


async def rollout(args, factory, sampler, policy_gate, group, draw, row):
    directory = args.run_dir / "rollouts" / f"{group:03d}-{draw:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    sample_path = directory / "sample.json"
    result_path = directory / "result.json"
    source_path = directory / "sketch.js"
    frame_path = directory / "frame.png"
    render_seed = args.seed + group
    sample_seed = args.seed + group * args.group_size + draw

    async def cached_render(source, seed):
        if source_path.exists():
            if source_path.read_bytes() != source.encode("utf-8"):
                raise ValueError(f"Cached sketch differs at {source_path}")
        else:
            atomic_text(source_path, source)
        if frame_path.exists():
            return frame_path.read_bytes()
        png = await factory.render(source, seed)
        temporary = frame_path.with_suffix(".tmp")
        temporary.write_bytes(png)
        temporary.replace(frame_path)
        return png

    env = replace(factory, render=cached_render)(row["prompt"], render_seed)
    if sample_path.exists():
        sample = read_json(sample_path)
    else:
        prompt, stops = await env.initial_observation()
        params = tinker.SamplingParams(
            max_tokens=POLICY_MAX_TOKENS, temperature=POLICY_TEMPERATURE,
            stop=stops, seed=sample_seed,
        )
        async with policy_gate:
            response = await sampler.sample(prompt, 1, params)
        sequence, = response.sequences
        sample = {
            "id": row["id"], "brief": row["prompt"], "render_seed": render_seed,
            "sample_seed": sample_seed, "prompt_tokens": prompt.to_ints(),
            "tokens": sequence.tokens, "logprobs": sequence.logprobs or [],
            "stop_reason": sequence.stop_reason,
        }
        validate_logprobs(sample["logprobs"], len(sample["tokens"]))
        atomic_json(sample_path, sample)
    if result_path.exists():
        result = read_json(result_path)
    else:
        grade = await env.step(sample["tokens"], extra={"stop_reason": sample["stop_reason"]})
        if not grade.episode_done or grade.reward not in (-1, 0, 1):
            raise ValueError(f"Invalid terminal result: {row['id']}")
        result = {"reward": grade.reward, "metrics": grade.metrics, "logs": grade.logs}
        atomic_json(result_path, result)
    return sample, result


def summarize(outcomes, group_size, elapsed_seconds):
    results = [result for _, result in outcomes]
    metrics = Counter()
    for result in results:
        metrics.update(result["metrics"])
    rewards = Counter(result["reward"] for result in results)
    differing = sum(
        len({item["reward"] for item in results[start:start + group_size]}) > 1
        for start in range(0, len(outcomes), group_size)
    )
    return {
        "groups": len(outcomes) // group_size, "completions": len(outcomes),
        "differing_groups": differing, "rewards": {str(int(k)): v for k, v in rewards.items()},
        "metrics": dict(metrics), "elapsed_seconds": elapsed_seconds,
    }


async def collect(args, factory, sampler, rows):
    started = time.monotonic()
    policy_gate = asyncio.Semaphore(args.concurrency)
    # Keep the number of full episodes and renderer processes bounded independently.
    episode_gate = asyncio.Semaphore(2 * args.concurrency)
    total = len(rows) * args.group_size
    done = 0

    async def collect_one(group, draw, row):
        nonlocal done
        async with episode_gate:
            try:
                return await rollout(args, factory, sampler, policy_gate, group, draw, row)
            finally:
                done += 1
                if done == 1 or done % 8 == 0 or done == total:
                    print(json.dumps({"rollouts_processed": done, "total": total}), flush=True)

    outcomes = await asyncio.gather(*(
        collect_one(group, draw, row)
        for group, row in enumerate(rows)
        for draw in range(args.group_size)
    ), return_exceptions=True)
    failures = [
        {"group": index // args.group_size, "draw": index % args.group_size,
         "error": f"{type(outcome).__name__}: {outcome}"}
        for index, outcome in enumerate(outcomes) if isinstance(outcome, Exception)
    ]
    atomic_json(args.run_dir / "pending.json", failures)
    if failures:
        raise RuntimeError(f"{len(failures)} rollouts remain pending. See pending.json and retry this run")
    summary_path = args.run_dir / "summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
    else:
        summary = summarize(outcomes, args.group_size, time.monotonic() - started)
        atomic_json(summary_path, summary)
    print(json.dumps({"summary": summary}), flush=True)
    return outcomes


def group_advantages(outcomes, group_size):
    advantages = []
    for start in range(0, len(outcomes), group_size):
        rewards = [result["reward"] for _, result in outcomes[start:start + group_size]]
        mean = sum(rewards) / group_size
        scale = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / group_size)
        advantages.extend((reward - mean) / scale if scale else 0.0 for reward in rewards)
    return advantages


async def training_example(sample, advantage, reference, gate):
    tokens = sample["tokens"]
    if not tokens:
        return None
    prompt = sample["prompt_tokens"]
    validate_logprobs(sample["logprobs"], len(tokens))
    async with gate:
        full = tinker.ModelInput.from_ints(prompt + tokens)
        scored = await reference.compute_logprobs(full, prompt_logprobs_last_n=len(tokens))
    if len(scored) != full.length:
        raise ValueError("Reference and sampled token lengths differ")
    ref = scored[len(prompt):]
    validate_logprobs(ref, len(tokens))
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints((prompt + tokens)[:-1]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=(prompt + tokens)[1:], dtype="int64"),
        },
    )
    return datum, (len(prompt) - 1, sample["logprobs"], ref, advantage)


def grpo_loss(completions, sample_count, beta):
    import torch

    def loss_fn(data, logprobs):
        policy_losses = []
        kl_losses = []
        for logp, (start, behavior, reference, advantage) in zip(logprobs, completions, strict=True):
            current = logp[start:]
            log_ratio = current - current.new_tensor(behavior)
            ratio = log_ratio.clamp(-30, 30).exp()
            clipped = ratio.clamp(0.8, 1.2)
            policy_losses.append(-torch.minimum(ratio * advantage, clipped * advantage).mean())
            # Correct the frozen-parent KL estimator for actions drawn by the
            # behavior policy. Keep the ratio differentiable for the KL gradient.
            delta = (current.new_tensor(reference) - current).clamp(-30, 30)
            kl_losses.append((ratio * (delta.expm1() - delta)).mean())
        policy = torch.stack(policy_losses).sum() / sample_count
        kl = torch.stack(kl_losses).sum() / sample_count
        return policy + beta * kl, {"policy_loss": policy.item(), "reference_kl": kl.item()}

    return loss_fn


def microbatches(examples, limit):
    if limit is None:
        if examples:
            yield examples
        return
    batch = []
    tokens = 0
    for example in examples:
        length = example[0].model_input.length
        if length > limit:
            raise ValueError(f"One training sequence has {length} tokens, exceeding --microbatch-tokens")
        if batch and tokens + length > limit:
            yield batch
            batch, tokens = [], 0
        batch.append(example)
        tokens += length
    if batch:
        yield batch


async def update(args, service, parent, reference, outcomes):
    final_path = args.run_dir / "final.json"
    step_path = args.run_dir / "update.json"
    settings_path = args.run_dir / "update-settings.json"
    microbatch_tokens = args.microbatch_tokens
    if microbatch_tokens is None and settings_path.exists():
        microbatch_tokens = read_json(settings_path)["microbatch_tokens"]
    bind_manifest(settings_path, {
        "groups": args.update_groups, "learning_rate": args.learning_rate,
        "kl_beta": args.kl_beta, "microbatch_tokens": microbatch_tokens,
    })
    if final_path.exists():
        print(final_path.read_text(), flush=True)
        return
    if step_path.exists():
        checkpoint = read_json(step_path)
        client = await service.create_training_client_from_state_with_optimizer(checkpoint["state_path"])
    else:
        chosen = outcomes[:args.update_groups * args.group_size]
        advantages = group_advantages(chosen, args.group_size)
        if not any(advantage and sample["tokens"]
                   for (sample, _), advantage in zip(chosen, advantages, strict=True)):
            raise ValueError("The selected groups have no nonzero task advantages on sampled tokens")
        gate = asyncio.Semaphore(args.concurrency)
        print(json.dumps({"scoring_reference_for": len(chosen)}), flush=True)
        examples = await asyncio.gather(*(
            training_example(sample, advantage, reference, gate)
            for (sample, _), advantage in zip(chosen, advantages, strict=True)
        ))
        batches = list(microbatches(
            [example for example in examples if example is not None], microbatch_tokens,
        ))
        client = await service.create_training_client_from_state(parent["state_path"], base_model=POLICY_MODEL)
        info = await client.get_info_async()
        if info.is_lora is not True or info.lora_rank != 64:
            raise RuntimeError("Loaded training state does not have the expected rank-64 LoRA")
        # The custom losses use a shared denominator. Accumulate all gradients at the
        # untouched parent weights before applying a single optimizer step.
        for index, batch in enumerate(batches, 1):
            data, completions = zip(*batch, strict=True)
            loss_fn = grpo_loss(completions, len(chosen), args.kl_beta)
            result = await client.forward_backward_custom(list(data), loss_fn)
            print(json.dumps({"microbatch": index, "total": len(batches),
                              "metrics": result.metrics}), flush=True)
        optim = await client.optim_step(tinker.AdamParams(
            learning_rate=args.learning_rate, beta1=0.9, beta2=0.95, grad_clip_norm=1.0,
        ))
        state = await client.save_state("p5js-grpo-step-1")
        checkpoint = {"step": 1, "state_path": state.path, "parent": parent,
                      "optimized_completions": sum(len(batch) for batch in batches),
                      "optimizer_metrics": optim.metrics}
        atomic_json(step_path, checkpoint)
    sampler = await client.save_weights_for_sampler("p5js-grpo-step-1")
    final = {**checkpoint, "sampler_path": sampler.path}
    atomic_json(final_path, final)
    print(json.dumps({"checkpoint": final}), flush=True)


async def run(args):
    parent = read_json(args.parent_final)
    manifest = read_json(args.parent_manifest)
    validate_parent(parent, manifest)
    prompts_data = args.prompts.read_bytes()
    rows = load_prompts(prompts_data, args.groups)
    with run_lock(args.run_dir):
        bind_manifest(args.run_dir / "manifest.json", {
            "parent": parent, "sft_manifest": manifest, "image": args.image,
            "prompts_sha256": sha256(prompts_data).hexdigest(),
            "groups": args.groups, "group_size": args.group_size, "seed": args.seed,
            "model": POLICY_MODEL, "renderer": POLICY_RENDERER, "effort": POLICY_EFFORT,
            "temperature": POLICY_TEMPERATURE, "max_tokens": POLICY_MAX_TOKENS,
            "judge_prompt_sha256": sha256(CODE_JUDGE_PROMPT.encode()).hexdigest(),
            "judge_attempts": [list(attempt) for attempt in JUDGE_ATTEMPTS],
            "packages": {name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers")},
        })
        load_dotenv(".env")
        service = tinker.ServiceClient()
        renderer = make_policy_renderer()
        reference = await service.create_sampling_client(model_path=parent["sampler_path"])
        render_gate = asyncio.Semaphore(args.render_concurrency)

        async def render(source, seed):
            async with render_gate:
                return await render_sketch(source, seed, image=args.image)

        factory = await P5EnvFactory.create(
            service, render, policy_renderer=renderer, judge_concurrency=args.concurrency,
        )
        outcomes = await collect(args, factory, reference, rows)
        if not args.no_update:
            await update(args, service, parent, reference, outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--parent-final", required=True, type=Path)
    parser.add_argument("--parent-manifest", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--image", required=True, help="Immutable verified renderer image ID")
    parser.add_argument("--groups", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--render-concurrency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--microbatch-tokens", type=int,
                        help="Cap input tokens per backward pass (default: one full batch for new runs)")
    parser.add_argument("--update-groups", type=int, help="Use only the first N complete groups in the update")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--no-update", action="store_true")
    args = parser.parse_args()
    if args.update_groups is None:
        args.update_groups = args.groups
    if args.microbatch_tokens is not None and args.microbatch_tokens < 1:
        parser.error("--microbatch-tokens must be positive")
    if (min(args.concurrency, args.render_concurrency) < 1
            or args.group_size < 2 or not 1 <= args.update_groups <= args.groups):
        parser.error("Require positive concurrency and group counts, and at least two draws")
    if not 0 <= args.seed <= 2**31 - args.groups * args.group_size:
        parser.error("Sampling seeds must fit within 31 bits")
    if not all(math.isfinite(value) and value > 0 for value in (args.learning_rate, args.kl_beta)):
        parser.error("Learning rate and KL beta must be finite and positive")
    if not IMAGE_ID.fullmatch(args.image):
        parser.error("Image must be an immutable sha256 image ID")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
