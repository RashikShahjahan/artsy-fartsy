"""Compare code-only adherence with the saved image-only p5.js judgments."""

import argparse
import asyncio
from dataclasses import asdict
import fcntl
from importlib.metadata import version
from inspect import getsourcefile
import json
from pathlib import Path

from dotenv import load_dotenv
import tinker

from evaluation.inkling_pilot.artist_keeper_sample import extract_code
from evaluation.replay_p5js_rl import ARMS, digest, encoded, json_lines, load_inputs, report, write_atomic
from training.p5js_cookbook import (
    CODE_JUDGE_ATTEMPT_TIMEOUT_SECONDS, CODE_JUDGE_PROMPT, JUDGE_ATTEMPTS, JUDGE_MODEL,
    PendingJudgment, grade_code, make_policy_renderer, parse_judgment,
)


def compare(records, cutoff):
    comparisons = {}
    for arm in ARMS:
        pairs = [(row["image_adherence_score"], row["adherence_score"]) for row in records
                 if row["arm"] == arm and row["adherence_score"] is not None]
        comparisons[arm] = {
            "paired": len(pairs),
            "image_mean": sum(image for image, _ in pairs) / len(pairs) if pairs else None,
            "code_mean": sum(code for _, code in pairs) / len(pairs) if pairs else None,
            "same_score": sum(image == code for image, code in pairs),
            "mean_absolute_difference": (sum(abs(image - code) for image, code in pairs) / len(pairs)
                                         if pairs else None),
            "both_pass": sum(image >= cutoff and code >= cutoff for image, code in pairs),
            "image_only_pass": sum(image >= cutoff > code for image, code in pairs),
            "code_only_pass": sum(code >= cutoff > image for image, code in pairs),
            "neither_pass": sum(image < cutoff and code < cutoff for image, code in pairs),
        }
    return comparisons


async def run(args):
    _, image_judge, cases = load_inputs(args.run)
    baseline_bytes = (args.baseline / "cases.jsonl").read_bytes()
    baseline = json_lines(baseline_bytes)
    baseline_config = json.loads((args.baseline / "rescore-config.json").read_bytes())
    replay = json.loads((args.replay / "replay-config.json").read_bytes())
    cutoff = baseline_config["minimum_adherence_0_4"]
    if (cutoff != 4 or digest(encoded(replay)) != baseline_config["source_replay_identity_sha256"]
            or replay["samples"] != {case.stem: case.sample_hash for case in cases}):
        raise ValueError("Expected the 4/4 image rescore of the same frozen replay")
    packages = {name: version(name) for name in image_judge["packages"]}
    if packages != image_judge["packages"] or JUDGE_MODEL != image_judge["judge"]:
        raise ValueError("Code and image judges require the same Inkling model and package versions")
    extractor = digest(Path(getsourcefile(extract_code)).read_bytes())
    if extractor != replay["scripts"]["evaluation/inkling_pilot/artist_keeper_sample.py"]:
        raise ValueError("Code extraction differs from the saved replay")

    renderer = make_policy_renderer()
    sources = {}
    for case, row in zip(cases, baseline, strict=True):
        if ((row["id"], row["arm"], row["prompt"], row["seed"]) != (
                case.row["id"], case.original["arm"], case.row["prompt"], case.row["seed"])
                or row["reward"] is None):
            raise ValueError(f"Unexpected image result for {case.stem}")
        if row["adherence_score"] is None:
            if row["status"] in {"usable", "off_brief"}:
                raise ValueError(f"Missing image score for {case.stem}")
            continue
        source, error = extract_code(renderer, case.sample)
        fingerprint = digest(encoded([baseline_config["source_replay_identity_sha256"],
                                      case.stem, row["source_sha256"], None]))
        if (error or digest(source.encode()) != row["source_sha256"]
                or fingerprint != row["source_replay_fingerprint"]
                or not row["image_sha256"] or row["reward"] != int(row["adherence_score"] >= cutoff)):
            raise ValueError(f"Source or reward differs from saved replay for {case.stem}")
        sources[case.stem] = source

    print(f"Verified {len(cases)} cases and {len(sources)} exact judge inputs", flush=True)
    if args.verify_only:
        return 0

    config = {
        "judge_input": "code", "minimum_adherence_0_4": cutoff, "judge_model": JUDGE_MODEL,
        "prompt": CODE_JUDGE_PROMPT, "attempts": [list(attempt) for attempt in JUDGE_ATTEMPTS], "packages": packages,
        "baseline_sha256": digest(baseline_bytes), "source_replay_identity_sha256": digest(encoded(replay)),
        "scripts": {"extractor": extractor},
    }
    config_path = args.output / "rescore-config.json"
    runner_limits = {}
    if config_path.exists():
        prior_config = json.loads(config_path.read_bytes())
        runner_limits = prior_config.pop("runner_attempt_timeout_seconds", {})
        prior_runner = prior_config["scripts"].pop("runner", None)
        if prior_runner is not None:
            runner_limits[prior_runner] = None
        if prior_config != config:
            raise ValueError("Output directory belongs to a different run")
    runner_limits[digest(Path(__file__).read_bytes())] = CODE_JUDGE_ATTEMPT_TIMEOUT_SECONDS
    config["runner_attempt_timeout_seconds"] = runner_limits
    write_atomic(config_path, encoded(config))
    cache = args.output / "judgments"
    cache.mkdir(exist_ok=True)

    load_dotenv(Path.cwd() / ".env")
    sampler = await tinker.ServiceClient().create_sampling_client_async(base_model=JUDGE_MODEL)
    gate = asyncio.Semaphore(args.concurrency)

    async def grade_case(case, original):
        row = {**original, "image_adherence_score": original["adherence_score"],
               "image_adherence_evidence": original["adherence_evidence"], "image_reward": original["reward"]}
        source = sources.get(case.stem)
        if source is None:
            return row
        path = cache / f"{case.stem}.json"
        async with gate:
            try:
                if path.exists():
                    judgment = parse_judgment(path.read_text())
                else:
                    judgment = await grade_code(sampler, renderer, row["prompt"], source)
                    write_atomic(path, encoded(asdict(judgment)))
                    print(case.stem, judgment.adherence_score, flush=True)
            except PendingJudgment as error:
                print(case.stem, str(error), flush=True)
                row.update(reward=None, status="pending", detail=str(error), adherence_score=None,
                           visible_text=None, recognizable_subject=None, adherence_evidence=None,
                           judge_source="code_v1")
                return row
        reward = int(judgment.adherence_score >= cutoff)
        row.update(reward=reward, status="usable" if reward else "off_brief",
                   detail=f"Code-inferred adherence {judgment.adherence_score}/4",
                   judge_source="code_v1", adherence_score=judgment.adherence_score,
                   visible_text=judgment.visible_text, recognizable_subject=judgment.recognizable_subject,
                   adherence_evidence=judgment.evidence)
        return row

    inputs = list(zip(cases, baseline, strict=True))
    first = next(index for index, (case, _) in enumerate(inputs) if case.stem in sources)
    smoke = await grade_case(*inputs[first])
    if smoke["reward"] is None:
        raise PendingJudgment("The first code-only judge call did not yield a valid score")
    records = await asyncio.gather(*(grade_case(*item) for item in inputs))
    summary = report(records)
    summary["paired_image_comparison"] = compare(records, cutoff)
    write_atomic(args.output / "cases.jsonl", b"".join(map(encoded, records)))
    write_atomic(args.output / "summary.json", encoded(summary))
    print(json.dumps(summary["paired_image_comparison"], indent=2), flush=True)
    return int(bool(summary["pending"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "replay", "baseline", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--verify-only", action="store_true", help="Verify saved inputs without calling the judge")
    args = parser.parse_args()
    if args.concurrency < 1 or any(args.output.resolve().is_relative_to(path.resolve())
                                  for path in (args.run, args.replay, args.baseline)):
        parser.error("Use positive concurrency and an output directory outside all inputs")
    if args.verify_only:
        raise SystemExit(asyncio.run(run(args)))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
