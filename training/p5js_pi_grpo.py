"""Collect on-policy Pi p5.js episodes and apply a group-relative LoRA update."""
import argparse
import asyncio
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai import eval_async
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig, get_model
import tinker

from evaluation.p5js_interactive import DEFAULT_TOKEN_LIMIT, _interactive_task, interactive_input
from training.p5js_cookbook import POLICY_MODEL, make_policy_renderer
from training.p5js_grpo import bind_manifest, load_prompts
from training.p5js_pi_policy import PolicyCall, make_pi_policy
from training.p5js_pi_update import optim_update
from training.run_store import atomic_json, run_lock


ROOT = Path(__file__).resolve().parents[1]
GRADER = f"openai-api/tinker/{POLICY_MODEL}"


def episode_samples(rows, group_size, seed):
    groups = []
    for index, row in enumerate(rows):
        render_seed = seed + index
        draws = []
        for draw in range(group_size):
            ident = f"g{index:05d}-d{draw:03d}"
            draws.append(Sample(id=ident, input=interactive_input(row["prompt"], render_seed), metadata={
                "brief": row["prompt"], "brief_id": row["id"], "seed": render_seed,
                "rollout_id": ident, "sampling_seed": seed + index * group_size + draw,
            }))
        groups.append(draws)
    return groups


async def collect(args, groups, sampler, renderer, grader):
    episodes = args.run_dir / "episodes"
    episodes.mkdir(exist_ok=True)
    pending = [sample for group in groups for sample in group if not (episodes / f"{sample.id}.json").exists()]
    for start in range(0, len(pending), args.concurrency):
        batch = pending[start:start + args.concurrency]
        captures = {sample.id: [] for sample in batch}
        artist = make_pi_policy(sampler, renderer, captures)
        task = _interactive_task(batch, args.image, args.token_limit, {"purpose": "on-policy GRPO"})
        log, = await eval_async(task, model=artist, model_roles={"grader": grader},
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
                "reward": score.value, "status": result.store["final"]["status"], "eval_log": log.location,
                "calls": [{"prompt": call.prompt.model_dump(mode="json"), "tokens": call.tokens,
                           "logprobs": call.logprobs} for call in calls],
            })
            written.add(result.id)
        if missing := captures.keys() - written:
            raise RuntimeError(f"Incomplete Pi episodes {sorted(missing)}. See {log.location}. "
                               "Rerun with the same settings to retry missing episodes.")


def load_groups(run_dir, groups):
    episodes = []
    for group in groups:
        draws = []
        for sample in group:
            record = json.loads((run_dir / "episodes" / f"{sample.id}.json").read_bytes())
            if (record["id"], record["brief_id"], record["seed"]) != (
                    sample.id, sample.metadata["brief_id"], sample.metadata["seed"]):
                raise ValueError(f"Saved episode disagrees with training brief {sample.id}")
            calls = [PolicyCall(prompt=tinker.ModelInput.model_validate(c["prompt"]),
                                tokens=tuple(c["tokens"]), logprobs=tuple(c["logprobs"])) for c in record["calls"]]
            draws.append((calls, record["reward"]))
        episodes.append(draws)
    return episodes


async def run(args):
    load_dotenv(".env")
    prompts = args.prompts.read_bytes()
    rows = load_prompts(prompts, args.groups)
    groups = episode_samples(rows, args.group_size, args.seed)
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
            "rank": args.rank, "image": args.image, "token_limit": args.token_limit,
            "harness": "pi-1.8.0", "grader": GRADER, "reward": "final-visible-adherence-v1",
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
                "learning_rate": args.learning_rate, "kl_beta": args.kl_beta, "microbatch_tokens": args.microbatch_tokens,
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
            episodes = load_groups(args.run_dir, groups)
            rewards = [reward for group in episodes for _, reward in group]
            summary = {"episodes": len(rewards), "mean_reward": sum(rewards) / len(rewards),
                       "groups_with_reward_variation": sum(len({reward for _, reward in group}) > 1 for group in episodes)}
            atomic_json(args.run_dir / "summary.json", summary)
            if args.no_update:
                print(json.dumps(summary))
                return
            if not summary["groups_with_reward_variation"]:
                raise ValueError("All groups have identical terminal rewards; there is no GRPO task signal.")
            if parent:
                client = await service.create_training_client_from_state(parent["state_path"], base_model=POLICY_MODEL)
            else:
                client = await service.create_lora_training_client(base_model=POLICY_MODEL, rank=args.rank, seed=args.seed)
            metrics = await optim_update(client, policy, episodes, learning_rate=args.learning_rate,
                                         kl_beta=args.kl_beta, concurrency=args.concurrency,
                                         microbatch_tokens=args.microbatch_tokens)
            state = await client.save_state("p5js-pi-grpo-step")
            update = {"state_path": state.path, "parent": parent, "metrics": metrics}
            atomic_json(checkpoint, update)
        sampler = await client.save_weights_for_sampler("p5js-pi-grpo-step")
        atomic_json(final, {**update, "sampler_path": sampler.path})
        print(final.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--image", required=True, help="Verified renderer overlay image ID")
    parser.add_argument("--parent-final", type=Path, help="Start from this checkpoint instead of base Inkling 2 Mini")
    parser.add_argument("--rank", type=int, default=64, help="LoRA rank when starting from base")
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--token-limit", type=int, default=DEFAULT_TOKEN_LIMIT)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--kl-beta", type=float, default=.02)
    parser.add_argument("--microbatch-tokens", type=int, default=65536)
    parser.add_argument("--no-update", action="store_true")
    args = parser.parse_args()
    if min(args.groups, args.rank, args.concurrency, args.microbatch_tokens, args.token_limit) < 1 or args.group_size < 2:
        parser.error("Require positive counts and budgets and at least two episodes per brief")
    if not 0 <= args.seed <= 2**31 - args.groups * args.group_size:
        parser.error("Sampling seeds must fit in 31 bits")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.kl_beta) or args.kl_beta < 0:
        parser.error("Require a positive learning rate and a nonnegative KL coefficient")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
