"""Collect single-turn p5.js rollouts and optionally take one GRPO pilot step."""
import argparse
import asyncio
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
from inspect import getsource
import json
import math
from pathlib import Path
import time

from dotenv import load_dotenv
import tinker

from training import p5js_cookbook, p5js_env, p5js_render
from training.p5js_cookbook import (
    POLICY_EFFORT,
    POLICY_MAX_TOKENS,
    POLICY_MODEL,
    POLICY_RENDERER,
    POLICY_SUFFIX,
    POLICY_TEMPERATURE,
    POLICY_TOKENIZER,
    P5EnvFactory,
    make_policy_renderer,
)
from training.p5js_render import IMAGE_ID, render_sketch
from training.run_store import atomic_json, atomic_text, run_lock


PARENT = "tinker://4bbd4736-ba7d-5754-acca-ddf7819d8faa:train:0"
DOUBLE_PASS_PARENT = "tinker://660f7c48-bf60-5afd-ad37-e9681365fc77:train:0"
BENCHMARK = Path(__file__).resolve().parents[1] / "evaluation/abstract-p5js-target-v1/prompts.jsonl"
LEGACY_POLICY_INPUT = {
    "tokenizer": "thinkingmachines/Inkling-2-Mini",
    "policy_suffix_sha256": "8ed5a29e9b681505438e5054d242710260af6ba9595933261f602a296a33abe5",
}
LEGACY_HOST_RENDERER = "7423ac5661cd175ac5087bede5b21b24e9b4b2be9c015c437c172949d9c8394c"
# Prior code-graded commits may still need their sampler exported. Recognize
# their exact implementation fingerprint only when reopening an existing update.
PRE_RUNTIME_IMPLEMENTATION = {
    "episode": "4fd05f98eb617617ca0f4943af4f78201cfc792aeea794ee635835bde9d6b52c",
    "adapter": "0b93d5d54eda146afee46ffa65b1998fcd0f60036e865644e6f159fff15d837e",
    "factory": "11e20ccaca96d9944d6943e500f94bf08aa5c1ffb942a1db5d1d694e48a26cb2",
}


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
    if final.get("state_path") == f"{DOUBLE_PASS_PARENT}/weights/double-pass-2k-20261129-step-125":
        expected_final = {
            "step": 125,
            "state_path": f"{DOUBLE_PASS_PARENT}/weights/double-pass-2k-20261129-step-125",
            "sampler_path": f"{DOUBLE_PASS_PARENT}/sampler_weights/double-pass-2k-20261129-final",
            "optimizer_restore_verified": True,
        }
        expected_manifest.update(
            model=POLICY_TOKENIZER,
            dataset_sha256="952f901f645eaea7984dc35396aead9023ab323a4b9a52bc0eb09149b22780c1",
        )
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


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def reward_contract(image, renderer, packages, mode="code"):
    contract = {
        "render": {
            "image": image,
            "host_sha256": sha256(Path(p5js_render.__file__).read_bytes()).hexdigest(),
        },
        "packages": {**packages, "Pillow": version("Pillow")},
        "implementation_sha256": {
            "episode": sha256(Path(p5js_env.__file__).read_bytes()).hexdigest(),
            "adapter": sha256(getsource(p5js_cookbook.P5CookbookEnv.step).encode()).hexdigest(),
            "factory": sha256(getsource(p5js_cookbook.P5EnvFactory).encode()).hexdigest(),
            "extraction": sha256(getsource(p5js_cookbook.extract_code).encode()).hexdigest(),
        },
    }
    if mode == "runtime":
        return {**contract, "version": p5js_env.RUNTIME_REWARD_VERSION, "judge": "renderer"}
    if mode != "code":
        raise ValueError(f"Unknown reward mode: {mode}")
    contract["implementation_sha256"].update(
        judge=sha256(getsource(p5js_cookbook.grade_code).encode()).hexdigest(),
        judge_parser=sha256(getsource(p5js_cookbook.parse_judgment).encode()).hexdigest(),
    )
    return {**contract, "version": p5js_env.CODE_REWARD_VERSION,
            "min_adherence": p5js_env.MIN_ADHERENCE, "judge": p5js_cookbook.code_judge_contract(renderer)}


def bind_sampling_manifest(path, config):
    if not path.exists():
        atomic_json(path, config)
        return None
    previous = read_json(path)
    legacy_fields = {"image", "judge_prompt_sha256", "judge_attempts"}
    legacy_image = None
    if legacy_fields <= previous.keys() and not previous.keys() & LEGACY_POLICY_INPUT.keys():
        legacy_image = previous["image"]
        previous = {**{key: value for key, value in previous.items() if key not in legacy_fields},
                    **LEGACY_POLICY_INPUT}
    if previous != config:
        changed = sorted(key for key in config.keys() | previous.keys()
                         if config.get(key) != previous.get(key))
        raise ValueError(f"Incompatible sampling settings: {', '.join(changed)}")
    return legacy_image


def activate_reward_contract(run_dir, contract):
    path = run_dir / "reward-contract.json"
    identity = fingerprint(contract)
    record = {"reward_fingerprint": identity, "contract": contract}
    if not path.exists() or read_json(path) != record:
        (run_dir / "summary.json").unlink(missing_ok=True)
        atomic_json(path, record)
    return identity


def validate_logprobs(logprobs, count):
    if logprobs is None or len(logprobs) != count or any(
        lp is None or not math.isfinite(lp) or lp > 0 for lp in logprobs
    ):
        raise ValueError("Missing or invalid log probabilities for sampled tokens")


async def rollout(args, factory, sampler, policy_gate, group, draw, row, contract, legacy_image):
    directory = args.run_dir / "rollouts" / f"{group:03d}-{draw:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    sample_path = directory / "sample.json"
    result_path = directory / "result.json"
    source_path = directory / "sketch.js"
    frame_path = directory / "frame.png"
    frame_manifest = directory / "frame.json"
    # The paired evaluation supplies its frozen per-brief seed. Training rows
    # from load_prompts omit it and use independent draws within each group.
    render_seed = row.get("seed", args.seed + group)
    sample_seed = row.get("seed", args.seed + group * args.group_size + draw)

    async def cached_render(source, seed):
        source_bytes = source.encode("utf-8")
        render_config = contract["render"]
        key = {"render": render_config, "seed": seed, "source_sha256": sha256(source_bytes).hexdigest()}
        if frame_path.exists():
            png = frame_path.read_bytes()
            expected = {**key, "image_sha256": sha256(png).hexdigest()}
            if frame_manifest.exists():
                if read_json(frame_manifest) == expected:
                    return png
            elif (legacy_image == render_config["image"]
                  and render_config["host_sha256"] == LEGACY_HOST_RENDERER
                  and source_path.exists() and source_path.read_bytes() == source_bytes):
                atomic_json(frame_manifest, expected)
                return png
        if not source_path.exists() or source_path.read_bytes() != source_bytes:
            if frame_path.exists() and not frame_manifest.exists():
                atomic_json(frame_manifest, {})
            atomic_text(source_path, source)
        png = await factory.render(source, seed)
        temporary = frame_path.with_suffix(".tmp")
        temporary.write_bytes(png)
        atomic_json(frame_manifest, {**key, "image_sha256": sha256(png).hexdigest()})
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
    metadata = {"id": row["id"], "brief": row["prompt"], "render_seed": render_seed,
                "sample_seed": sample_seed}
    if any(sample.get(key) != value for key, value in metadata.items()):
        raise ValueError(f"Cached sample metadata differs at {sample_path}")
    validate_logprobs(sample["logprobs"], len(sample["tokens"]))
    if not sample_path.exists():
        atomic_json(sample_path, sample)
    grade_key = {"reward_fingerprint": fingerprint(contract), "sample_fingerprint": fingerprint(sample)}
    result = read_json(result_path) if result_path.exists() else None
    if result is None or any(result.get(key) != value for key, value in grade_key.items()):
        (args.run_dir / "summary.json").unlink(missing_ok=True)
        result_path.unlink(missing_ok=True)
        grade = await env.step(sample["tokens"], extra={"stop_reason": sample["stop_reason"]})
        allowed_rewards = (-1, 1) if contract["version"] == p5js_env.RUNTIME_REWARD_VERSION else (-1, 0, 1)
        if not grade.episode_done or grade.reward not in allowed_rewards:
            raise ValueError(f"Invalid terminal result: {row['id']}")
        result = {**grade_key, "reward": grade.reward, "metrics": grade.metrics, "logs": grade.logs}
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


async def collect(args, factory, sampler, rows, contract, legacy_image=None):
    started = time.monotonic()
    policy_gate = asyncio.Semaphore(args.concurrency)
    # Keep the number of full episodes and renderer processes bounded independently.
    episode_gate = asyncio.Semaphore(2 * args.concurrency)
    total = len(rows) * args.group_size
    done = 0
    summary_path = args.run_dir / "summary.json"

    async def collect_one(group, draw, row):
        nonlocal done
        async with episode_gate:
            try:
                return await rollout(args, factory, sampler, policy_gate, group, draw, row,
                                     contract, legacy_image)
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
        summary_path.unlink(missing_ok=True)
        raise RuntimeError(f"{len(failures)} rollouts remain pending. See pending.json and retry this run")
    summary_key = {
        "reward_fingerprint": fingerprint(contract),
        "results_fingerprint": fingerprint([result for _, result in outcomes]),
    }
    summary = read_json(summary_path) if summary_path.exists() else None
    if summary is None or any(summary.get(key) != value for key, value in summary_key.items()):
        summary = {
            **summarize(outcomes, args.group_size, time.monotonic() - started),
            **summary_key,
        }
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


def committed_update(run_dir):
    for name in ("final.json", "update.json"):
        path = run_dir / name
        if path.exists():
            return path, read_json(path)
    return None


def validate_committed_update(committed, identity):
    if committed.get("reward_fingerprint") != identity and "reward_fingerprint" in committed:
        raise ValueError("This directory has a committed optimizer update for a different reward contract. "
                         "Use a new run directory for an update under the current contract.")


async def update(args, service, parent, reference, outcomes, identity):
    final_path = args.run_dir / "final.json"
    step_path = args.run_dir / "update.json"
    settings_path = args.run_dir / "update-settings.json"
    existing = committed_update(args.run_dir)
    checkpoint = None
    if existing is not None:
        _, checkpoint = existing
        validate_committed_update(checkpoint, identity)
    elif (identity is None or outcomes is None or len(outcomes) != args.groups * args.group_size or any(
        result.get("reward_fingerprint") != identity
        or result.get("sample_fingerprint") != fingerprint(sample)
        for sample, result in outcomes
    )):
        raise ValueError("Optimizer update requires rollouts graded under the active reward contract")

    microbatch_tokens = args.microbatch_tokens
    if microbatch_tokens is None and settings_path.exists():
        microbatch_tokens = read_json(settings_path)["microbatch_tokens"]
    # A historical export may omit its settings. Leave its provenance intact.
    if settings_path.exists() or not final_path.exists():
        bind_manifest(settings_path, {
            "groups": args.update_groups, "learning_rate": args.learning_rate,
            "kl_beta": args.kl_beta, "microbatch_tokens": microbatch_tokens,
        })
    if final_path.exists():
        print(final_path.read_text(), flush=True)
        return
    if checkpoint is not None:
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
                      "optimizer_metrics": optim.metrics, "reward_fingerprint": identity}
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
        packages = {name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers")}
        legacy_image = bind_sampling_manifest(args.run_dir / "manifest.json", {
            "parent": parent, "sft_manifest": manifest,
            "prompts_sha256": sha256(prompts_data).hexdigest(),
            "groups": args.groups, "group_size": args.group_size, "seed": args.seed,
            "model": POLICY_MODEL, "renderer": POLICY_RENDERER, "effort": POLICY_EFFORT,
            "temperature": POLICY_TEMPERATURE, "max_tokens": POLICY_MAX_TOKENS,
            "tokenizer": POLICY_TOKENIZER, "policy_suffix_sha256": sha256(POLICY_SUFFIX.encode()).hexdigest(),
            "packages": packages,
        })
        committed = committed_update(args.run_dir)
        if committed and "reward_fingerprint" not in committed[1] and legacy_image is None:
            raise ValueError("Committed optimizer update is missing its reward fingerprint")
        if committed and "reward_fingerprint" not in committed[1] and args.reward != "code":
            raise ValueError("Historical optimizer update used code grading. Use a new runtime run directory.")
        # Historical commits predate reward fingerprints. Keep their grades and summary intact.
        renderer = contract = identity = None
        if not committed or "reward_fingerprint" in committed[1]:
            renderer = make_policy_renderer()
            contract = reward_contract(args.image, renderer, packages, args.reward)
            identity = fingerprint(contract)
        if committed:
            path, checkpoint = committed
            if contract is not None and args.reward == "code":
                historical = {**contract, "implementation_sha256": {
                    **contract["implementation_sha256"], **PRE_RUNTIME_IMPLEMENTATION}}
                if checkpoint.get("reward_fingerprint") == fingerprint(historical):
                    identity = checkpoint["reward_fingerprint"]
            validate_committed_update(checkpoint, identity)
            if args.no_update:
                print(path.read_text(), flush=True)
                return
            if path.name == "final.json":
                await update(args, None, parent, None, None, identity)
                return
            load_dotenv(".env")
            await update(args, tinker.ServiceClient(), parent, None, None, identity)
            return

        activate_reward_contract(args.run_dir, contract)
        load_dotenv(".env")
        service = tinker.ServiceClient()
        reference = await service.create_sampling_client(model_path=parent["sampler_path"], base_model=POLICY_MODEL)
        render_gate = asyncio.Semaphore(args.render_concurrency)

        async def render(source, seed):
            async with render_gate:
                return await render_sketch(source, seed, image=args.image)

        if args.reward == "runtime":
            factory = P5EnvFactory(renderer, render, runtime_only=True)
        else:
            factory = await P5EnvFactory.create(
                service, render, policy_renderer=renderer, judge_concurrency=args.concurrency,
            )
        outcomes = await collect(args, factory, reference, rows, contract, legacy_image)
        if not args.no_update:
            await update(args, service, parent, reference, outcomes, identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--parent-final", required=True, type=Path)
    parser.add_argument("--parent-manifest", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--reward", choices=("code", "runtime"), default="code")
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
