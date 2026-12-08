"""Compare a runtime-GRPO step and its parent on the frozen 200 first attempts."""
import argparse
import asyncio
from hashlib import sha256
from importlib.metadata import version
from inspect import getsource
import json
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
import tinker

from training import p5js_cookbook as cookbook, p5js_env, p5js_grpo as grpo
from training.p5js_render import IMAGE_ID, render_sketch
from training.run_store import atomic_json, run_lock


def compare(rows, arms):
    cases = []
    for row, (_, parent), (_, step) in zip(rows, arms["parent"], arms["step1"], strict=True):
        case = {"id": row["id"]}
        for name, result in (("parent", parent), ("step1", step)):
            metrics = result["metrics"]
            case[name] = {
                "rendered": metrics["p5js/rendered"],
                "visible_4": int(result["reward"] == 1),
                "blank": metrics["p5js/status/blank"],
                "browser_exception": metrics["p5js/status/browser_exception"],
                "status": result["logs"]["status"],
            }
        cases.append(case)
    summary = {"attempts_per_arm": len(cases)}
    for metric in ("rendered", "visible_4", "blank", "browser_exception"):
        pairs = [(case["parent"][metric], case["step1"][metric]) for case in cases]
        summary[metric] = {
            "parent": sum(a for a, _ in pairs), "step1": sum(b for _, b in pairs),
            "gains": pairs.count((0, 1)), "losses": pairs.count((1, 0)),
        }
    joint = [case for case in cases if case["parent"]["rendered"] and case["step1"]["rendered"]]
    summary["both_rendered"] = {"n": len(joint), **{
        arm + "_visible_4": sum(case[arm]["visible_4"] for case in joint) for arm in arms
    }}
    return summary, cases


async def run(args):
    data = grpo.BENCHMARK.read_bytes()
    digest = sha256(data).hexdigest()
    if digest != grpo.read_json(grpo.BENCHMARK.with_name("manifest.json"))["eval_prompts_sha256"]:
        raise ValueError("Frozen benchmark hash differs")
    rows = [json.loads(line) for line in data.splitlines()]
    if len({row["id"] for row in rows}) != 200 or len(rows) != 200 or any(
        cookbook.user_prompt_for(row["prompt"]) != row["user_prompt"] for row in rows
    ):
        raise ValueError("Expected the 200 frozen evaluation briefs with their original user prompts")
    checkpoint = grpo.read_json(args.pilot / "final.json")
    parent = checkpoint["parent"]
    manifest = grpo.read_json(args.pilot / "manifest.json")
    grpo.validate_parent(parent, manifest["sft_manifest"])
    saved = grpo.read_json(args.pilot / "reward-contract.json")
    if (checkpoint["step"] != 1 or parent != manifest["parent"]
            or grpo.fingerprint(saved["contract"]) != checkpoint["reward_fingerprint"]
            or saved["contract"]["version"] != p5js_env.RUNTIME_REWARD_VERSION
            or saved["contract"]["render"]["image"] != args.image):
        raise ValueError("Expected a verified runtime-only pilot and its pinned renderer")
    renderer = cookbook.make_policy_renderer()
    service = tinker.ServiceClient()
    judge = await cookbook.InklingAdherenceJudge.create(service, renderer=renderer, concurrency=args.concurrency)
    packages = {name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers")}
    contract = grpo.reward_contract(args.image, renderer, packages, "runtime")
    contract.update(version=p5js_env.REWARD_VERSION, judge=judge.config, min_adherence=p5js_env.MIN_ADHERENCE)
    contract["implementation_sha256"]["judge"] = sha256(getsource(type(judge)).encode()).hexdigest()
    gate = asyncio.Semaphore(args.render_concurrency)

    async def render(source, seed):
        async with gate:
            return await render_sketch(source, seed, image=args.image)

    factory = cookbook.P5EnvFactory(renderer, render, judge=judge.grade)
    arms = {}
    for arm, model in (("parent", parent), ("step1", checkpoint)):
        directory = args.output / arm
        directory.mkdir(exist_ok=True)
        grpo.bind_manifest(directory / "manifest.json", {
            "checkpoint": model, "benchmark_sha256": digest, "sampler_base": cookbook.POLICY_MODEL,
            "temperature": cookbook.POLICY_TEMPERATURE, "max_tokens": cookbook.POLICY_MAX_TOKENS,
            "effort": cookbook.POLICY_EFFORT, "renderer": cookbook.POLICY_RENDERER, "packages": packages,
        })
        grpo.activate_reward_contract(directory, contract)
        sampler = await service.create_sampling_client(model_path=model["sampler_path"], base_model=cookbook.POLICY_MODEL)
        settings = SimpleNamespace(run_dir=directory, group_size=1, seed=0, concurrency=args.concurrency)
        arms[arm] = await grpo.collect(settings, factory, sampler, rows, contract)
    summary, cases = compare(rows, arms)
    atomic_json(args.output / "paired-cases.json", cases)
    atomic_json(args.output / "comparison.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--render-concurrency", type=int, default=2)
    args = parser.parse_args()
    if not IMAGE_ID.fullmatch(args.image) or min(args.concurrency, args.render_concurrency) < 1:
        parser.error("Expected an immutable renderer image ID and positive concurrency")
    load_dotenv(".env")
    with run_lock(args.output):
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
