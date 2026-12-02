"""Audit the saved p5.js SFT examples with the selected code judge."""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import re

from dotenv import load_dotenv
import tinker

from evaluation.replay_p5js_rl import digest, encoded, json_lines, write_atomic
from training.p5js_cookbook import (
    CODE_JUDGE_ATTEMPT_TIMEOUT_SECONDS, CODE_JUDGE_PROMPT, JUDGE_ATTEMPTS,
    JUDGE_MODEL, PendingJudgment, grade_code, make_policy_renderer,
)
from training.p5js_env import MIN_ADHERENCE, P5Episode


VARIANTS = ("reasoning-and-code", "code-only")


def load_examples(dataset, checkpoints):
    exports = []
    inputs = {}
    packages = {name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers")}
    for variant in VARIANTS:
        manifest_path = checkpoints / f"inkling-mini-abstract-1k-{variant}-r64-20261201" / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        data = (dataset / "huggingface" / "sft" / f"{variant}.jsonl").read_bytes()
        inputs[variant] = digest(data)
        if (inputs[variant] != manifest["dataset_sha256"] or manifest["examples"] != 1000
                or manifest["variant"] != variant or manifest["packages"] != packages
                or manifest["model"] != JUDGE_MODEL):
            raise ValueError(f"Training data or runtime differs from {variant} checkpoint")
        exports.append(json_lines(data))
    prompts = (dataset / "huggingface" / "prompts.jsonl").read_bytes()
    samples = (dataset / "samples.jsonl").read_bytes()
    inputs.update(prompts=digest(prompts), samples=digest(samples))
    examples = {}
    for ordinal, (prompt, row, reasoning, code) in enumerate(
            zip(json_lines(prompts), json_lines(samples), *exports, strict=True), 1):
        ident, source = row["id"], row["code"]
        user = {"role": "user", "content": row["user_prompt"]}
        assistant = {"role": "assistant", "content": source}
        if (not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", ident) or ident in examples
                or prompt["id"] != ident or code["id"] != ident or reasoning["id"] != ident
                or prompt["prompt"] != row["brief"]
                or code["messages"] != [user, assistant]
                or reasoning["messages"] != [user, {**assistant, "reasoning_content": row["reasoning_content"]}]):
            raise ValueError(f"Training inputs disagree at row {ordinal}")
        frame = dataset / ".collection" / ident / "render.png"
        if digest(frame.read_bytes()) != row["render_sha256"]:
            raise ValueError(f"Archived render differs for {ident}")
        record = {"id": ident, "ordinal": ordinal, "prompt": row["brief"],
                  "visual_family": prompt["visual_family"], "prompt_mode": prompt["prompt_mode"],
                  "image_sha256": row["render_sha256"], "source_sha256": digest(source.encode()),
                  "seed": row["seed"]}
        examples[ident] = (record, row["user_prompt"], source, frame)
    if len(examples) != 1000 or MIN_ADHERENCE != 4:
        raise ValueError("Expected 1000 shared training examples and a 4/4 cutoff")
    return examples, inputs, packages


async def run(args):
    examples, inputs, packages = load_examples(args.dataset, args.checkpoints)
    print(f"Verified {len(examples)} shared SFT rows and archived PNG hashes", flush=True)
    if args.verify_only:
        return 0
    config = {"dataset_sha256": inputs, "packages": packages, "judge_model": JUDGE_MODEL,
              "judge_input": "code", "minimum_adherence_0_4": MIN_ADHERENCE, "prompt": CODE_JUDGE_PROMPT,
              "attempts": [list(a) for a in JUDGE_ATTEMPTS],
              "attempt_timeout_seconds": CODE_JUDGE_ATTEMPT_TIMEOUT_SECONDS}
    config_path = args.output / "rescore-config.json"
    if config_path.exists() and json.loads(config_path.read_bytes()) != config:
        raise ValueError("Output belongs to a different SFT audit")
    write_atomic(config_path, encoded(config))
    cache = args.output / "cases"
    cache.mkdir(exist_ok=True)
    renderer = make_policy_renderer()
    load_dotenv(Path.cwd() / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client_async(base_model=JUDGE_MODEL)
    gate = asyncio.Semaphore(args.concurrency)

    async def score(record, user_prompt, source, frame):
        path = cache / f"{record['id']}.json"
        if path.exists():
            return json.loads(path.read_bytes())

        async def render(code, seed):
            return frame.read_bytes()

        async def judge(brief, code):
            return await grade_code(sampler, renderer, brief, code)

        async with gate:
            episode = P5Episode(record["prompt"], user_prompt, record["seed"],
                                render=render, code_judge=judge)
            try:
                result = asdict(await episode.step(source))
            except PendingJudgment as error:
                print(f"{record['id']} pending", flush=True)
                return {**record, "reward": None, "adherence_score": None, "status": "pending",
                        "detail": str(error), "adherence_evidence": None}
            result = {**record, **result}
            write_atomic(path, encoded(result))
            print(f"{record['id']} {result['status']} {result['adherence_score']}", flush=True)
            return result

    first = next(iter(examples.values()))
    if (await score(*first))["reward"] is None:
        raise PendingJudgment("The initial SFT audit example could not be scored")
    results = await asyncio.gather(*(score(*example) for example in examples.values()))
    failures = [row for row in results if row["reward"] is not None and row["reward"] < 1]
    pending = [row for row in results if row["reward"] is None]
    summary = {"examples": len(results), "pass": sum(row["reward"] == 1 for row in results),
               "fail": len(failures), "pending": len(pending),
               "status_counts": dict(Counter(row["status"] for row in results)),
               "adherence_counts": dict(Counter(str(row["adherence_score"]) for row in results
                                              if row["adherence_score"] is not None))}
    for name, rows in (("cases", results), ("failures", failures), ("pending", pending)):
        write_atomic(args.output / f"{name}.jsonl", b"".join(map(encoded, rows)))
    write_atomic(args.output / "summary.json", encoded(summary))
    print(json.dumps(summary), flush=True)
    return int(bool(pending))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "checkpoints", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.concurrency < 1 or any(args.output.resolve().is_relative_to(path.resolve())
                                  for path in (args.dataset, args.checkpoints)):
        parser.error("Use positive concurrency and an output directory outside the inputs")
    if args.verify_only:
        raise SystemExit(asyncio.run(run(args)))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
