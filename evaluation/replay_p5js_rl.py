"""Replay the frozen 600 saved p5.js completions through the RL reward.

Run on rashik-dev with python -m evaluation.replay_p5js_rl. Rerendered
PNGs and completed results are reusable with the same replay inputs.
"""
import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
from time import monotonic

from evaluation.inkling_pilot.artist_keeper_sample import TOKENIZER, extract_code
from training.p5js_env import REWARD_VERSION, AdherenceJudgment, P5Episode, uniform_frame
from training.p5js_render import render_sketch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "evaluation/abstract-p5js-target-v1"
ARMS = ("base", "code-only", "reasoning-and-code")
PINNED = {
    "config.json": "302b61e789bd78f307f86b9c9ed9bc2f647e5e4ff3ff537eebf1f98a807de67c",
    "results.jsonl": "47047f363431097325089d394dda4600d4d0c678984cd9900072ca3a6f635966",
    "adherence-v3/judge-config.json": "b20c3d890697895726eca03c25b903ed259ea1592856b0eaac71914a10f9a383",
    "adherence-v3/judge-rubric.md": "c7a407de37a9524c572ce045cdea8ea535f83be53bc2a128b451af237351d06c",
    "adherence-v3/judgments.jsonl": "306804429edc0187d8671c6ea0ecfbaa3b116c3ee7a2e2af476e13296fee1f57",
}
KNOWN_BLANKS = {
    "target-v1-39ed09ceda1515ef--reasoning-and-code": 35,
    "target-v1-37f793b0ad72a89e--reasoning-and-code": 40,
    "target-v1-961e9c7ea6299645--reasoning-and-code": 55,
    "target-v1-0261fcdd44328c1e--base": 85,
}


def digest(data):
    return sha256(data).hexdigest()


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def json_lines(data):
    return [json.loads(line) for line in data.splitlines()]


def write_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


@dataclass(frozen=True)
class Case:
    row: dict
    original: dict
    stem: str
    sample: dict
    sample_hash: str
    archived_image_hash: str | None
    archived_judgment: AdherenceJudgment | None


def load_inputs(run):
    archive = {name: (run / name).read_bytes() for name in PINNED}
    for name, expected in PINNED.items():
        if digest(archive[name]) != expected:
            raise ValueError(f"Unexpected archived input: {run / name}")
    config = json.loads(archive["config.json"])
    judge_config = json.loads(archive["adherence-v3/judge-config.json"])
    benchmark_manifest = json.loads((BENCHMARK / "manifest.json").read_bytes())
    prompts = (BENCHMARK / "prompts.jsonl").read_bytes()
    rows = json_lines(prompts)
    if (digest(prompts) != config["benchmark_sha256"]
            or digest(prompts) != benchmark_manifest["eval_prompts_sha256"]
            or rows != json.loads((run / "manifest.json").read_bytes())
            or len(rows) != benchmark_manifest["rows"]
            or len(rows) != 200
            or len({row["id"] for row in rows}) != 200):
        raise ValueError("Run manifest differs from the frozen benchmark")
    if (judge_config["run_config_sha256"] != PINNED["config.json"]
            or judge_config["rubric_sha256"] != PINNED["adherence-v3/judge-rubric.md"]
            or digest((BENCHMARK / "judge-rubric.md").read_bytes()) != judge_config["rubric_sha256"]):
        raise ValueError("Archived v3 judge configuration does not match the frozen rubric and run")
    originals = json_lines(archive["results.jsonl"])
    by_key = {(item["id"], item["arm"]): item for item in originals}
    visible = [result for result in json_lines(archive["adherence-v3/judgments.jsonl"])
               if result["kind"] == "visible"]
    judgments = {(item["id"], item["arm"]): item for item in visible}
    keys = {(row["id"], arm) for row in rows for arm in ARMS}
    rendered = {key for key, item in by_key.items() if item["status"] == "rendered"}
    if (len(originals) != len(keys) or by_key.keys() != keys
            or len(visible) != len(judgments) or judgments.keys() != rendered):
        raise ValueError("Original results and v3 scores do not cover the expected cases")

    cases = []
    for row in rows:
        if row["user_prompt"] != row["prompt"] + config["suffix"]:
            raise ValueError(f"Original prompt contract differs for {row['id']}")
        for arm in ARMS:
            key = (row["id"], arm)
            original = by_key[key]
            stem = "--".join(key)
            folder = run / stem
            sample_data = (folder / "sample.json").read_bytes()
            sample = json.loads(sample_data)
            result = json.loads((folder / "result.json").read_bytes())
            if (result["status"] != original["status"]
                    or result["completion_tokens"] != original["completion_tokens"]
                    or len(sample["tokens"]) != original["completion_tokens"]
                    or result["stop_reason"] != sample["stop_reason"]
                    or sample["seed"] != row["seed"]
                    or original["prompt_mode"] != row["prompt_mode"]):
                raise ValueError(f"Original result, summary and sample disagree for {stem}")
            archived = judgments.get(key)
            image_hash = judgment = None
            if archived:
                image_hash = archived["image_sha256"]
                judgment = AdherenceJudgment(**archived["answer"])
                if (archived["mode"] != row["prompt_mode"]
                        or not re.fullmatch(r"[0-9a-f]{64}", image_hash)):
                    raise ValueError(f"Invalid archived visible score for {stem}")
            cases.append(Case(row, original, stem, sample, digest(sample_data), image_hash, judgment))
    return config, judge_config, cases


def report(records):
    arms = {}
    for arm in ARMS:
        items = [row for row in records if row["arm"] == arm]
        complete = [row for row in items if row["reward"] is not None]
        counts = Counter(row["status"] for row in items)
        original_counts = Counter(row["original_status"] for row in items)
        rewards = Counter(str(row["reward"]) for row in complete)
        matrix = {
            status: dict(Counter(row["status"] for row in items if row["original_status"] == status))
            for status in sorted(original_counts)
        }
        arms[arm] = {
            "attempted": len(items),
            "complete": len(complete),
            "pending": counts["pending"],
            "reward_counts": dict(rewards),
            "status_counts": dict(counts),
            "original_status_counts": dict(original_counts),
            "original_to_replay": matrix,
            "replay_verified_frames": sum(row["image_sha256"] is not None for row in items),
            "usable_frames": rewards["1"],
            "usable_frame_rate": rewards["1"] / len(items) if len(complete) == len(items) else None,
            "confirmed_usable_fraction": rewards["1"] / len(items),
            "judge_sources": dict(Counter(row["judge_source"] for row in items if row["judge_source"])),
            "adherence_counts": dict(Counter(str(row["adherence_score"]) for row in complete
                                            if row["adherence_score"] is not None)),
        }
    return {
        "arms": arms,
        "known_blank_cases": sorted(
            (row for row in records if row["known_blank_position"] is not None),
            key=lambda row: row["known_blank_position"],
        ),
        "pending": sum(row["reward"] is None for row in records),
    }


async def replay(args, config, judge_config, cases):
    import tinker
    from dotenv import load_dotenv
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from training.p5js_cookbook import InklingAdherenceJudge

    load_dotenv(ROOT / ".env")
    packages = {name: version(name) for name in (*judge_config["packages"], "Pillow")}
    if packages["tml-renderers"] != judge_config["packages"]["tml-renderers"]:
        raise ValueError("Installed TML renderer differs from the original v3 environment")
    renderer = get_renderer(config["renderer"], get_tokenizer(TOKENIZER))
    live_config = InklingAdherenceJudge(None, renderer).config
    if (live_config["model"] != judge_config["judge"]
            or live_config["rubric_sha256"] != judge_config["rubric_sha256"]
            or live_config["prompt"] != judge_config["prompts"]["visible"]):
        raise ValueError("Live judge differs from the frozen v3 model and rubric")
    live_judge = None
    judge_lock = asyncio.Lock()

    async def grade_live(brief, png):
        nonlocal live_judge
        async with judge_lock:
            if live_judge is None:
                live_judge = await InklingAdherenceJudge.create(tinker.ServiceClient(), renderer=renderer)
        return await live_judge.grade(brief, png)

    scripts = (
        Path(__file__), ROOT / "training/p5js_env.py", ROOT / "training/p5js_render.py",
        ROOT / "training/p5js_cookbook.py", ROOT / "training/p5js_adherence.py",
        ROOT / "evaluation/inkling_pilot/artist_keeper_sample.py",
    )
    identity = {
        "image": args.image,
        "reward_version": REWARD_VERSION,
        "inputs": PINNED,
        "packages": packages,
        "live_judge": live_config,
        "tokenizer": TOKENIZER,
        "scripts": {str(path.relative_to(ROOT)): digest(path.read_bytes()) for path in scripts},
        "samples": {case.stem: case.sample_hash for case in cases},
    }
    identity_file = args.output / "replay-config.json"
    if identity_file.exists():
        if json.loads(identity_file.read_bytes()) != identity:
            raise ValueError("Output belongs to a different replay")
    else:
        write_atomic(identity_file, encoded(identity))
    identity_hash = digest(encoded(identity))

    limit = asyncio.Semaphore(args.concurrency)
    async def run_case(case):
        row = case.row
        dest = args.output / "cases" / case.stem
        dest.mkdir(parents=True, exist_ok=True)
        result_path = dest / "result.json"
        png_path = dest / "render.png"
        frame_path = dest / "frame.json"
        source, extraction_error = extract_code(renderer, case.sample)
        source_hash = digest(source.encode("utf-8")) if source else None
        key = digest(encoded([identity_hash, case.stem, source_hash, extraction_error]))
        image_hash = None
        judge_source = None

        def frame():
            data = png_path.read_bytes()
            metadata = json.loads(frame_path.read_bytes())
            if metadata != {"fingerprint": key, "image_sha256": digest(data)}:
                raise ValueError(f"Stale or corrupt replay frame for {case.stem}")
            return data

        if result_path.exists():
            result = json.loads(result_path.read_bytes())
            if result["fingerprint"] != key:
                raise ValueError(f"Stale replay result for {case.stem}")
            if result["status"] != "pending":
                if result["image_sha256"] is not None and digest(frame()) != result["image_sha256"]:
                    raise ValueError(f"Replay result image mismatch for {case.stem}")
                return result

        async def render(code, seed):
            nonlocal image_hash
            if frame_path.exists():
                png = frame()
            else:
                png = await render_sketch(code, seed, image=args.image)
                uniform_frame(png)
                write_atomic(png_path, png)
                write_atomic(frame_path, encoded({"fingerprint": key, "image_sha256": digest(png)}))
            image_hash = digest(png)
            return png

        async def judge(brief, png):
            nonlocal judge_source
            if brief == row["prompt"] and digest(png) == case.archived_image_hash:
                judge_source = "archived_v3"
                return case.archived_judgment
            judge_source = "live_v3"
            return await grade_live(brief, png)

        async with limit:
            start = monotonic()
            episode = P5Episode(row["prompt"], row["user_prompt"], row["seed"], render=render, judge=judge)
            try:
                outcome = asdict(await episode.step(source, extraction_error=extraction_error))
            except (OSError, RuntimeError, ValueError, tinker.TinkerError) as error:
                if frame_path.exists():
                    frame()  # Stop on cache corruption rather than treating it as an outage.
                outcome = {
                    "status": "pending", "reward": None, "seed": row["seed"],
                    "source_sha256": source_hash, "image_sha256": image_hash,
                    "adherence_score": None, "elapsed_seconds": monotonic() - start,
                    "visible_text": None, "recognizable_subject": None, "adherence_evidence": None,
                    "sketch_line": None, "stack": None,
                    "detail": f"{type(error).__name__}: {error}",
                }
            result = {
                **outcome, "fingerprint": key,
                "id": row["id"], "arm": case.original["arm"], "prompt_mode": row["prompt_mode"],
                "prompt": row["prompt"], "judge_source": judge_source,
                "original_status": case.original["status"], "original_error": case.original["error"],
                "original_adherence_score": (case.archived_judgment.adherence_score
                                             if case.archived_judgment else None),
                "original_image_sha256": case.archived_image_hash,
                "known_blank_position": KNOWN_BLANKS.get(case.stem),
            }
            write_atomic(result_path, encoded(result))
            print(case.stem, result["status"], flush=True)
            return result

    records = await asyncio.gather(*(run_case(case) for case in cases))
    summary = report(records)
    write_atomic(args.output / "cases.jsonl", b"".join(encoded(row) for row in records))
    write_atomic(args.output / "summary.json", encoded(summary))
    print(json.dumps(summary["arms"], indent=2), flush=True)
    return 1 if summary["pending"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Complete original eval archive")
    parser.add_argument("--output", required=True, type=Path, help="Directory for the replay and its cache")
    parser.add_argument("--image", required=True, help="Immutable Docker image ID for the RL verifier")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    args.run = args.run.resolve()
    args.output = args.output.resolve()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image) or args.concurrency < 1:
        parser.error("Use an immutable sha256 Docker image ID and positive concurrency")
    if args.run == args.output or args.output.is_relative_to(args.run):
        parser.error("Place the replay outside the original run archive")
    config, judge_config, cases = load_inputs(args.run)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".replay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(asyncio.run(replay(args, config, judge_config, cases)))


if __name__ == "__main__":
    main()
