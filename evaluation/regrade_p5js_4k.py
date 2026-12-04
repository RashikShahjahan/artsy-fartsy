"""Regrade the archived balanced 4k sketches and publish the intersection of 4/4 grades."""
import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time

from dotenv import load_dotenv
import pyarrow.parquet as pq
import tinker
from training import p5js_cookbook as judges
from training.p5js_env import AdherenceJudgment


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n")
    temp.replace(path)


def load_inputs(dataset, work):
    for line in (dataset / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        require(sha(dataset / name) == expected, f"Checksum mismatch: {name}")
    info = json.loads((dataset / "summary.json").read_bytes())
    selection = read_rows(dataset / "selection.jsonl")
    require(len(selection) == len({r["id"] for r in selection}) == 4000, "Expected 4,000 unique IDs")
    prior = Path(info["parent"])
    require(sha(prior / "SHA256SUMS") == info["parent_inventory_sha256"], "Changed parent inventory")
    frames = {}
    frame_dir = work / "prior-png"
    frame_dir.mkdir(exist_ok=True)
    for shard in sorted((prior / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8, columns=["id", "prompt", "image"]):
            for row in batch.to_pylist():
                ident = row["id"]
                require(re.fullmatch(r"[a-zA-Z0-9_-]+", ident) and ident not in frames, "Invalid archived ID")
                frame = frame_dir / f"{ident}.png"
                data = row["image"]["bytes"]
                if not frame.is_file() or sha256(data).hexdigest() != sha(frame):
                    frame.write_bytes(data)
                frames[ident] = (row["prompt"], frame)
    for row in read_rows(dataset / "new-provenance.jsonl"):
        ident = row["id"]
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", ident) and ident not in frames, "Invalid expansion ID")
        frame = Path(info["source_work"]) / "candidates" / ident / "render.png"
        frames[ident] = (row["prompt"], frame)
    require(set(frames) == {s["id"] for s in selection}, "PNG and SFT inventories differ")
    tasks = {}
    code_rows = read_rows(dataset / "sft/code-only.jsonl")
    native_rows = read_rows(dataset / "sft/reasoning-and-code.jsonl")
    for record, code, native in zip(selection, code_rows, native_rows, strict=True):
        ident = record["id"]
        brief, frame = frames[ident]
        user, assistant = code["messages"]
        source = assistant["content"]
        require(ident == code["id"] == native["id"] and
                native["messages"][0] == user and native["messages"][1]["content"] == source and
                user["content"].startswith(brief + "\n\n") and brief.strip() and
                sha256(source.encode()).hexdigest() == record["source_sha256"] and
                sha(frame) == record["render_sha256"], f"Input mismatch: {ident}")
        tasks[ident] = (brief, frame, source)
    return tasks, selection


def package(args, inputs, selection, family_quota=None):
    grades = {}
    counts = Counter()
    for ident in inputs:
        pair = {}
        for kind in ("code", "image"):
            result = json.loads((args.work / kind / f"{ident}.json").read_bytes())
            pair[kind] = asdict(AdherenceJudgment(**result))
        grades[ident] = pair
        counts[(pair["code"]["adherence_score"], pair["image"]["adherence_score"])] += 1
    eligible = {i for i, p in grades.items() if all(s["adherence_score"] == 4 for s in p.values())}
    kept = eligible
    policy = {}
    if family_quota is not None:
        families = {}
        for row in selection:
            if row["id"] in eligible:
                families.setdefault(row["visual_family"], []).append(row["id"])
        require(len(families) == 10 and min(map(len, families.values())) >= family_quota, "Family quota not met")
        def rank(ident):
            return sha256(f"20261204/{ident}".encode()).hexdigest(), ident
        kept = {i for ids in families.values() for i in sorted(ids, key=rank)[:family_quota]}
        policy = {"source_size": 4000, "family_quota": family_quota, "seed": 20261204,
                  "selection_rule": "Lowest SHA-256 of 20261204/<id> within each visual family among available double passes",
                  "eligible_by_family": {name: len(ids) for name, ids in families.items()}}
        save(args.work / "balanced-2k-eligible-at-selection.json", sorted(eligible))
    summary = {"graded_on_both": len(grades), "double_pass": len(eligible), "kept": len(kept),
               "below_cutoff": len(grades) - len(eligible), "surplus_double_pass": len(eligible) - len(kept), **policy,
               "code_4": sum(n for (c, _), n in counts.items() if c == 4),
               "image_4": sum(n for (_, v), n in counts.items() if v == 4),
               "counts_by_code_image": {f"{c},{v}": n for (c, v), n in sorted(counts.items())},
               "families_kept": dict(Counter(s["visual_family"] for s in selection if s["id"] in kept))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".double-pass-") as tmp:
        dest = Path(tmp) / "dataset"
        (dest / "sft").mkdir(parents=True)
        (dest / "images").mkdir()
        for variant in ("reasoning-and-code", "code-only"):
            name = Path("sft") / f"{variant}.jsonl"
            with (args.dataset / name).open("rb") as incoming, (dest / name).open("wb") as outgoing:
                for line in incoming:
                    if json.loads(line)["id"] in kept:
                        outgoing.write(line)
        with (dest / "selection.jsonl").open("w") as stream:
            for record in selection:
                ident = record["id"]
                if ident in kept:
                    frame = Path("images") / f"{ident}.png"
                    shutil.copyfile(inputs[ident][1], dest / frame)
                    require(sha(dest / frame) == record["render_sha256"], f"Exported PNG mismatch: {ident}")
                    stream.write(json.dumps(record | {"image_path": str(frame), "regrade": grades[ident]}) + "\n")
        for path in [dest / "selection.jsonl", *(dest / "sft").glob("*.jsonl")]:
            require([r["id"] for r in read_rows(path)] == [i for i in inputs if i in kept], "Export membership mismatch")
        require(len(list((dest / "images").glob("*.png"))) == len(kept), "Export image count mismatch")
        shutil.copyfile(args.work / "config.json", dest / "config.json")
        shutil.copyfile(args.work / "transport.json", dest / "transport.json")
        save(dest / "summary.json", summary)
        (dest / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(dest)}\n" for p in sorted(dest.rglob("*")) if p.is_file()))
        if args.output.exists():
            raise FileExistsError(args.output)
        dest.rename(args.output)
    print(json.dumps(summary), flush=True)


def export_when_balanced(args, inputs, selection):
    scores = {"code": {}, "image": {}}
    family = {r["id"]: r["visual_family"] for r in selection}
    while True:
        for kind, cached in scores.items():
            for path in (args.work / kind).glob("*.json"):
                if path.stem not in cached:
                    cached[path.stem] = AdherenceJudgment(**json.loads(path.read_bytes())).adherence_score
        paired = scores["code"].keys() & scores["image"].keys()
        counts = Counter(family[i] for i in paired if scores["code"][i] == scores["image"][i] == 4)
        if len(counts) == 10 and min(counts.values()) >= args.balanced_from_cache:
            selected_inputs = {i: x for i, x in inputs.items() if i in paired}
            package(args, selected_inputs, selection, args.balanced_from_cache)
            return
        require(len(paired) < len(inputs), f"Exhausted dataset before reaching quotas: {dict(counts)}")
        time.sleep(10)


async def run(args):
    args.work.mkdir(parents=True, exist_ok=True)
    inputs, selection = load_inputs(args.dataset, args.work)
    config = {"parent_inventory": sha(args.dataset / "SHA256SUMS"), "judge_module": sha(Path(judges.__file__)),
              "model": judges.JUDGE_MODEL, "image_prompt": judges.JUDGE_PROMPT, "code_prompt": judges.CODE_JUDGE_PROMPT,
              "attempts": [list(a) for a in judges.JUDGE_ATTEMPTS], "code_timeout": judges.CODE_JUDGE_ATTEMPT_TIMEOUT_SECONDS,
              "packages": {n: version(n) for n in ("tinker", "tinker-cookbook", "tml-renderers", "Pillow")}}
    config_path = args.work / "config.json"
    if config_path.exists():
        require(json.loads(config_path.read_bytes()) == config, "Changed judge or input configuration")
    else:
        save(config_path, config)
    print("Verified 4,000 briefs, source hashes, and archived PNG hashes.", flush=True)
    if args.verify_only:
        return
    require(not args.output.exists(), f"Output already exists: {args.output}")
    if args.balanced_from_cache:
        export_when_balanced(args, inputs, selection)
        return
    # Keep completed grades when transport timeouts change. Slow queue dispatch
    # should not force a different rubric, seed, or decoding attempt.
    transport_path = args.work / "transport.json"
    transport = {"code_attempt_seconds": args.queue_timeout, "image_case_seconds": args.queue_timeout,
                 "original_code_attempt_seconds": judges.CODE_JUDGE_ATTEMPT_TIMEOUT_SECONDS,
                 "code_concurrency": args.code_concurrency, "image_concurrency": args.image_concurrency}
    if not transport_path.exists():
        for kind in ("code", "image"):
            transport[f"prior_{kind}_ids"] = sorted(p.stem for p in (args.work / kind).glob("*.json"))
        save(transport_path, transport)
    else:
        previous = json.loads(transport_path.read_bytes())
        require(all(previous[k] == v for k, v in transport.items()), "Changed transport configuration")
    judges.CODE_JUDGE_ATTEMPT_TIMEOUT_SECONDS = args.queue_timeout
    load_dotenv(Path.cwd() / ".env")
    renderer = judges.make_policy_renderer()
    sampler = await tinker.ServiceClient().create_sampling_client_async(base_model=judges.JUDGE_MODEL)
    image_judge = judges.InklingAdherenceJudge(sampler, renderer, concurrency=args.image_concurrency)
    gates = {"code": asyncio.Semaphore(args.code_concurrency), "image": asyncio.Semaphore(args.image_concurrency)}
    for kind in gates:
        (args.work / kind).mkdir(exist_ok=True)
    completed = Counter()
    async def score(ident, kind):
        path = args.work / kind / f"{ident}.json"
        if path.is_file():
            AdherenceJudgment(**json.loads(path.read_bytes()))
            return True
        brief, frame, source = inputs[ident]
        async with gates[kind]:
            try:
                if kind == "image":
                    async with asyncio.timeout(args.queue_timeout):
                        judgment = await image_judge.grade(brief, frame.read_bytes())
                else:
                    judgment = await judges.grade_code(sampler, renderer, brief, source)
            except (judges.PendingJudgment, TimeoutError) as exc:
                print(f"Pending {kind} {ident}: {type(exc).__name__}", flush=True)
                return False
            save(path, asdict(judgment))
            completed[kind] += 1
            if sum(completed.values()) % 100 == 0:
                print("New judgments", dict(completed), flush=True)
            return True
    outcomes = await asyncio.gather(*(score(i, k) for i in inputs for k in gates))
    if not all(outcomes):
        raise RuntimeError(f"{outcomes.count(False)} judgments pending; resume from the same work directory")
    package(args, inputs, selection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-concurrency", type=int, default=32)
    parser.add_argument("--code-concurrency", type=int, default=48)
    parser.add_argument("--queue-timeout", type=int, default=1800)
    parser.add_argument("--balanced-from-cache", type=int, metavar="ROWS_PER_FAMILY",
                        help="Watch existing grades, then export this many double passes per visual family.")
    parser.add_argument("--verify-only", action="store_true")
    asyncio.run(run(parser.parse_args()))
