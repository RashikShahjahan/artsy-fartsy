"""Evaluate a native Inkling policy with one write and interactive Pi."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from inspect_ai import eval_async
from inspect_ai.model import GenerateConfig, get_model
import tinker

from evaluation.p5js_interactive import p5js_interactive, p5js_interactive_200
from training.p5js_cookbook import POLICY_MODEL, make_policy_renderer
from training.p5js_pi_grpo import DEFAULT_TOKEN_LIMIT, GRADER, ROLLOUT_MODES
from training.p5js_pi_policy import POLICY_EFFORT, make_pi_policy
from training.run_store import atomic_json, run_lock

TEMPERATURE = 0.7


def build_task(args, mode):
    settings = {"image": args.image, "mode": mode, "token_limit": DEFAULT_TOKEN_LIMIT,
                "temperature": TEMPERATURE}
    if args.frozen_200:
        task = p5js_interactive_200(**settings)
    else:
        task = p5js_interactive(str(args.prompts.resolve()), **settings)
    if not 0 <= args.seed <= 2**31 - len(task.dataset):
        raise ValueError("Sampling seeds must fit in 31 bits")
    for offset, sample in enumerate(task.dataset):
        sample.metadata.update(rollout_id=sample.id, sampling_seed=args.seed + offset)
    return task


def sampler_path(checkpoint: Path | None) -> str | None:
    if checkpoint is None:
        return None
    final = json.loads(checkpoint.read_bytes())
    path = final.get("sampler_path") if isinstance(final, dict) else None
    if not isinstance(path, str) or not path.strip():
        raise ValueError("--checkpoint must be a final.json with a sampler_path")
    return path


async def run(args):
    path = sampler_path(args.checkpoint)
    tasks = {mode: build_task(args, mode) for mode in ROLLOUT_MODES}
    load_dotenv(".env")
    with run_lock(args.output_dir):
        if any((args.output_dir / f"{mode}.json").exists() for mode in tasks):
            raise ValueError(f"Evaluation results already exist in {args.output_dir}")
        service = tinker.ServiceClient()
        sampler = await service.create_sampling_client(base_model=POLICY_MODEL, model_path=path)
        renderer = make_policy_renderer()
        grader = get_model(GRADER, config=GenerateConfig(extra_body={"separate_reasoning": True}))
        failures = []
        for mode, task in tasks.items():
            artist = make_pi_policy(sampler, renderer, captures=None, temperature=TEMPERATURE)
            task.metadata.update(policy_model=POLICY_MODEL, sampler_path=path, sampler_temperature=TEMPERATURE,
                                 sampler_effort=POLICY_EFFORT, sampling_seed=args.seed, grader=GRADER)
            log, = await eval_async(
                task, model=artist, model_roles={"grader": grader}, sandbox_prebuilt=True,
                max_samples=args.concurrency, fail_on_error=False, retry_on_error=0,
                log_dir=str(args.output_dir / "inspect"),
            )
            results = []
            for sample in log.samples or ():
                score = (sample.scores or {}).get("revision_reward")
                usage = (sample.model_usage or {}).get(str(artist))
                results.append({
                    "id": sample.id, "render_seed": sample.metadata["seed"],
                    "sampling_seed": sample.metadata["sampling_seed"],
                    "status": (sample.store.get("final") or {}).get("status"),
                    "reward": score.value if score is not None else None,
                    "visible_adherence": (score.metadata or {}).get("visible_adherence") if score else None,
                    "artist_output_tokens": usage.output_tokens if usage else None,
                    "wall_time_seconds": sample.total_time,
                    "error": sample.error.message if sample.error is not None else None,
                })
            rewards = [row["reward"] for row in results if row["reward"] is not None and row["error"] is None]
            complete = len(rewards) == len(task.dataset) and log.status == "success"
            atomic_json(args.output_dir / f"{mode}.json", {
                **task.metadata, "token_limit": DEFAULT_TOKEN_LIMIT, "status": log.status,
                "complete": complete, "inspect_log": log.location,
                "mean_reward": mean(rewards) if complete else None, "samples": results,
            })
            if not complete:
                failures.append(mode)
        if failures:
            raise RuntimeError(f"Incomplete evaluation for {', '.join(failures)}. See {args.output_dir / 'inspect'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompts", type=Path, help="JSONL briefs with id, prompt and optional seed")
    prompts.add_argument("--frozen-200", action="store_true", help="Use the frozen abstract-p5js-target-v1 set")
    parser.add_argument("--checkpoint", type=Path, help="Training final.json. Omit for the base policy")
    parser.add_argument("--image", required=True, help="Verified renderer overlay image ID")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261204, help="First sampler seed")
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("Require positive concurrency")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
