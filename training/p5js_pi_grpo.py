"""Collect on-policy Pi p5.js episodes and apply a group-relative LoRA update."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from inspect_ai import eval_async
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, GenerateConfig, get_model
import tinker

from evaluation.p5js_interactive import _interactive_task, interactive_input
from training.p5js_cookbook import POLICY_MODEL, make_policy_renderer
from training.p5js_grpo import bind_manifest, load_prompts
from training.p5js_pi_policy import POLICY_EFFORT, POLICY_TEMPERATURE, PolicyCall, make_pi_policy
from training.p5js_pi_update import optim_update
from training.run_store import atomic_json, run_lock


ROOT = Path(__file__).resolve().parents[1]
GRADER = f"openai-api/tinker/{POLICY_MODEL}"
DEFAULT_TOKEN_LIMIT = 24_576
ROLLOUT_MODES = ("one-write", "interactive")


def episode_samples(rows, group_size, seed, mode="interactive"):
    groups = []
    for index, row in enumerate(rows):
        render_seed = seed + index
        draws = []
        for draw in range(group_size):
            ident = f"g{index:05d}-d{draw:03d}"
            draws.append(Sample(id=ident, input=interactive_input(row["prompt"], render_seed, mode=mode), metadata={
                "brief": row["prompt"], "brief_id": row["id"], "seed": render_seed,
                "rollout_id": ident, "sampling_seed": seed + index * group_size + draw,
            }))
        groups.append(draws)
    return groups


def episode_diagnostics(result, calls):
    previews = reads = edits = 0
    for message in result.messages:
        if not isinstance(message, ChatMessageAssistant):
            continue
        for call in message.tool_calls or ():
            path = call.arguments.get("path")
            command = call.arguments.get("command")
            if call.function == "bash" and isinstance(command, str) and "/opt/artsy/render.py" in command:
                previews += 1
            if call.function == "read" and isinstance(path, str) and Path(path).suffix.lower() == ".png":
                reads += 1
            if call.function in {"write", "edit"} and isinstance(path, str) and Path(path).name == "sketch.js":
                edits += 1
    return {
        "sampled_tokens": sum(len(call.tokens) for call in calls),
        "policy_calls": len(calls),
        "renderer_preview_calls": previews,
        "image_reads": reads,
        "sketch_tool_calls": edits,
        "wall_time_seconds": result.total_time,
    }


async def collect(args, groups, sampler, renderer, grader):
    episodes = args.run_dir / "episodes"
    episodes.mkdir(exist_ok=True)
    pending = [sample for group in groups for sample in group if not (episodes / f"{sample.id}.json").exists()]
    for start in range(0, len(pending), args.concurrency):
        batch = pending[start:start + args.concurrency]
        captures = {sample.id: [] for sample in batch}
        artist = make_pi_policy(sampler, renderer, captures)
        task = _interactive_task(
            batch, args.image, args.token_limit, {"purpose": "on-policy GRPO"},
            mode=args.mode, temperature=POLICY_TEMPERATURE,
        )
        log, = await eval_async(task, model=artist, model_roles={"grader": grader},
                                temperature=POLICY_TEMPERATURE,
                                sandbox_prebuilt=True, max_samples=args.concurrency,
                                fail_on_error=False, retry_on_error=0, log_dir=str(args.run_dir / "inspect"))
        written = set()
        for result in log.samples or []:
            if result.error or not result.scores:
                continue
            calls = captures[result.id]
            if not calls:
                raise RuntimeError(f"Missing policy tokens for scored episode {result.id}")
            score = result.scores["revision_reward"]
            atomic_json(episodes / f"{result.id}.json", {
                "id": result.id, "brief_id": result.metadata["brief_id"], "seed": result.metadata["seed"],
                "sampling_seed": result.metadata["sampling_seed"],
                "reward": score.value, "status": result.store["final"]["status"], "eval_log": log.location,
                "visible_adherence": (score.metadata or {}).get("visible_adherence"),
                "mode": args.mode, **episode_diagnostics(result, calls),
                "calls": [{"prompt": call.prompt.model_dump(mode="json"), "tokens": call.tokens,
                           "logprobs": call.logprobs} for call in calls],
            })
            written.add(result.id)
        if missing := captures.keys() - written:
            raise RuntimeError(f"Incomplete Pi episodes {sorted(missing)}. See {log.location}. "
                               "Rerun with the same settings to retry missing episodes.")


def load_episode_records(run_dir, groups):
    for group in groups:
        draws = []
        for sample in group:
            record = json.loads((run_dir / "episodes" / f"{sample.id}.json").read_bytes())
            if (record["id"], record["brief_id"], record["seed"]) != (
                    sample.id, sample.metadata["brief_id"], sample.metadata["seed"]):
                raise ValueError(f"Saved episode disagrees with training brief {sample.id}")
            draws.append(record)
        yield draws


def policy_groups(records):
    groups = []
    for group in records:
        draws = []
        for record in group:
            calls = [
                PolicyCall(prompt=tinker.ModelInput.model_validate(call["prompt"]),
                           tokens=tuple(call["tokens"]), logprobs=tuple(call["logprobs"]))
                for call in record["calls"]
            ]
            draws.append((calls, record["reward"]))
        groups.append(draws)
    return groups


def load_groups(run_dir, groups):
    return policy_groups(load_episode_records(run_dir, groups))


def summarize(records, mode):
    metrics = ("sampled_tokens", "policy_calls", "renderer_preview_calls", "image_reads", "sketch_tool_calls")
    statuses = Counter()
    totals = Counter()
    rewards, adherence, times = [], [], []
    groups = varied_groups = 0
    for group in records:
        groups += 1
        group_rewards = set()
        for record in group:
            reward = record["reward"]
            rewards.append(reward)
            group_rewards.add(reward)
            statuses[record["status"]] += 1
            if record["visible_adherence"] is not None:
                adherence.append(record["visible_adherence"])
            if record["wall_time_seconds"] is not None:
                times.append(record["wall_time_seconds"])
            totals.update({key: record[key] for key in metrics})
        varied_groups += len(group_rewards) > 1
    episodes = len(rewards)
    summary = {
        "mode": mode, "groups": groups, "episodes": episodes,
        "mean_reward": mean(rewards),
        "groups_with_reward_variation": varied_groups,
        "status_counts": dict(statuses),
        "rendered_episodes": statuses["rendered"],
        "blank_episodes": statuses["blank"],
        "failed_episodes": episodes - statuses["rendered"] - statuses["blank"],
        "graded_episodes": len(adherence),
        "mean_visible_adherence": mean(adherence) if adherence else None,
        "mean_wall_time_seconds": mean(times) if times else None,
    }
    for key in metrics:
        summary[key] = totals[key]
        summary[f"mean_{key}"] = totals[key] / episodes
    return summary


async def run(args):
    load_dotenv(".env")
    prompts = args.prompts.read_bytes()
    rows = load_prompts(prompts, args.groups)
    groups = episode_samples(rows, args.group_size, args.seed, mode=args.mode)
    parent = json.loads(args.parent_final.read_bytes()) if args.parent_final else {}
    if args.parent_final and not all(parent.get(k) for k in ("state_path", "sampler_path")):
        raise ValueError("--parent-final must identify both training and sampler weights")
    with run_lock(args.run_dir):
        implementation = ["evaluation/pi_agent.py", "evaluation/p5js_interactive.py", "training/p5js_pi_policy.py",
                          "training/p5js_pi_update.py", "training/p5js_pi_grpo.py", "training/p5js_grpo.py",
                          "training/p5js_cookbook.py", "training/p5js_revision.py", "training/p5js_adherence.py"]
        bind_manifest(args.run_dir / "manifest.json", {
            "prompts_sha256": sha256(prompts).hexdigest(), "groups": args.groups,
            "group_size": args.group_size, "seed": args.seed, "parent": parent, "model": POLICY_MODEL,
            "rank": args.rank, "image": args.image, "token_limit": args.token_limit, "mode": args.mode,
            "temperature": POLICY_TEMPERATURE, "effort": POLICY_EFFORT,
            "harness": "inspect-one-write" if args.mode == "one-write" else "pi-1.8.0",
            "grader": GRADER, "reward": "final-visible-adherence-v1",
            "packages": {name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers", "inspect-ai", "inspect-swe")},
            "implementation": {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in implementation},
        })
        final = args.run_dir / "final.json"
        checkpoint = args.run_dir / "update.json"
        if final.exists():
            print(final.read_text())
            return
        service = tinker.ServiceClient()
        if not args.no_update:
            bind_manifest(args.run_dir / "optimizer-settings.json", {
                "learning_rate": args.learning_rate, "kl_beta": args.kl_beta,
                "batch_size": args.batch_size, "microbatch_tokens": args.microbatch_tokens,
            })
        if checkpoint.exists():
            if args.no_update:
                return
            update = json.loads(checkpoint.read_bytes())
            client = await service.create_training_client_from_state_with_optimizer(
                update["state_path"], base_model=POLICY_MODEL)
        else:
            policy = await service.create_sampling_client(base_model=POLICY_MODEL, model_path=parent.get("sampler_path"))
            grader = get_model(GRADER, config=GenerateConfig(extra_body={"separate_reasoning": True}))
            await collect(args, groups, policy, make_policy_renderer(), grader)
            summary = summarize(load_episode_records(args.run_dir, groups), args.mode)
            atomic_json(args.run_dir / "summary.json", summary)
            if args.no_update:
                print(json.dumps(summary))
                return
            if not summary["groups_with_reward_variation"]:
                raise ValueError("All groups have identical terminal rewards; there is no GRPO task signal.")
            episodes = load_groups(args.run_dir, groups)
            if parent:
                client = await service.create_training_client_from_state_with_optimizer(
                    parent["state_path"], base_model=POLICY_MODEL)
            else:
                client = await service.create_lora_training_client(base_model=POLICY_MODEL, rank=args.rank, seed=args.seed)
            metrics = await optim_update(client, policy, episodes, learning_rate=args.learning_rate,
                                         kl_beta=args.kl_beta, concurrency=args.concurrency,
                                         microbatch_tokens=args.microbatch_tokens,
                                         batch_size=args.batch_size, seed=args.seed)
            state = await client.save_state("p5js-pi-grpo-step")
            update = {"state_path": state.path, "parent": parent, "metrics": metrics}
            atomic_json(checkpoint, update)
        sampler = await client.save_weights_for_sampler("p5js-pi-grpo-step")
        atomic_json(final, {**update, "sampler_path": sampler.path})
        print(final.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--image", required=True, help="Verified renderer overlay image ID")
    parser.add_argument("--parent-final", type=Path, help="Resume policy weights and optimizer from this checkpoint")
    parser.add_argument("--mode", choices=ROLLOUT_MODES, default="interactive", help="Artist rollout mode")
    parser.add_argument("--rank", type=int, default=32, help="LoRA rank when starting from base")
    parser.add_argument("--groups", type=int, default=128, help="Prompt groups per rollout round")
    parser.add_argument("--group-size", type=int, default=4, help="Episodes sampled per prompt group")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--token-limit", type=int, default=DEFAULT_TOKEN_LIMIT,
                        help="Total artist output token budget per episode")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="Adam learning rate")
    parser.add_argument("--kl-beta", type=float, default=0.0, help="Rollout-policy KL coefficient")
    parser.add_argument("--batch-size", type=int, default=32, help="Episodes per optimizer step")
    parser.add_argument("--microbatch-tokens", type=int, default=65536, help="Tokens per forward/backward microbatch")
    parser.add_argument("--no-update", action="store_true")
    args = parser.parse_args()
    counts = (args.groups, args.rank, args.concurrency, args.batch_size, args.microbatch_tokens, args.token_limit)
    if min(counts) < 1 or args.group_size < 2:
        parser.error("Require positive counts and budgets and at least two episodes per brief")
    if not 0 <= args.seed <= 2**31 - args.groups * args.group_size:
        parser.error("Sampling seeds must fit in 31 bits")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.kl_beta) or args.kl_beta < 0:
        parser.error("Require a positive learning rate and a nonnegative KL coefficient")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
