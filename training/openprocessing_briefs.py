"""Describe saved OpenProcessing renders and pair the briefs with original sketches."""

import argparse
import asyncio
import base64
from collections import Counter
from contextlib import closing
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile

from dotenv import load_dotenv
import httpx
from PIL import Image

from evaluation.inkling_pilot.generate import BASE, TINKER, completion
from training.openprocessing_clean import PNG_SIGNATURE, SHA256, read_object, read_results
from training.run_store import atomic_json, run_lock


PROMPT = """Write an art brief to recreate the visual content of this canvas. Describe only what is
visibly present. Start with an imperative verb such as Create, Draw, Design, or Render. Describe
the subject or shapes, arrangement, palette, and visually important details. Describe any
visible text as part of the design when appropriate. If the canvas is uniform, sparse, or
near-blank, give a brief, faithful direction for that appearance. Every canvas needs a brief.
Use at most 100 words. Exclude implementation details, CSS or JavaScript, references to this
image, and preambles. Respond with exactly one JSON object of the form {"brief":"Create ..."}."""
OPTIONS = dict(model=BASE, temperature=0.2, max_tokens=1536, reasoning_effort="low",
               separate_reasoning=True)
MAX_ATTEMPTS = 3
IMAGE_SIZE = 384
CONFIG = {"prompt": PROMPT, "endpoint": TINKER, "sampling": OPTIONS, "image_size": IMAGE_SIZE,
          "resize": "contain-lanczos-png-v1"}
CACHE_NAMESPACE = sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()
FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)


def parse_brief(text):
    if not isinstance(text, str):
        raise ValueError("Missing visual brief")
    text = text.strip()
    fenced = FENCE.fullmatch(text)
    item = json.loads(fenced.group(1) if fenced else text)
    if not isinstance(item, dict) or set(item) != {"brief"} or not isinstance(item["brief"], str):
        raise ValueError("Expected a JSON object with one text brief")
    brief = " ".join(item["brief"].split())
    if not brief or len(brief.split()) > 120 or len(brief) > 1200:
        raise ValueError("Visual brief is empty or too long")
    return brief


def cache_file(cache, result):
    digest = result.get("png_sha256")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError(f"Invalid PNG hash for source line {result['dataset_line']}")
    return cache / CACHE_NAMESPACE / f"{digest}.json"


def read_cache(path):
    record = read_object(path.read_bytes(), path)
    if record.get("model") != BASE or record.get("png_sha256") != path.stem:
        raise ValueError(f"{path}: cached response does not match its PNG hash and model")
    return parse_brief(json.dumps({"brief": record.get("brief")}))


def load_preview(root, result, expected_hash):
    relative_path = result.get("png")
    if not isinstance(relative_path, str) or not relative_path or Path(relative_path).is_absolute():
        raise ValueError(f"Invalid PNG path for source line {result['dataset_line']}")
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"PNG path escapes {root}: {path}")
    raw = path.read_bytes()
    if not raw.startswith(PNG_SIGNATURE) or sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"Invalid PNG or hash mismatch: {path}")
    with Image.open(BytesIO(raw)) as image:
        if image.format != "PNG":
            raise ValueError(f"Expected a PNG: {path}")
        image.thumbnail((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
        # Retain alpha where present. Encoding a fresh preview omits source metadata.
        mode = "RGBA" if image.has_transparency_data else "RGB"
        preview = Image.new(mode, image.size)
        preview.paste(image.convert(mode))
    with BytesIO() as encoded:
        preview.save(encoded, format="PNG")
        return "data:image/png;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")


def passing_snapshot(root):
    database = (root / "progress.sqlite").as_uri() + "?mode=ro"
    passing = []
    with closing(sqlite3.connect(database, uri=True, timeout=30)) as db:
        for dataset_line, raw in db.execute("SELECT dataset_line, payload FROM results ORDER BY dataset_line"):
            row = read_object(raw, f"progress.sqlite: source line {dataset_line}")
            if row.get("dataset_line") != dataset_line:
                raise ValueError(f"progress.sqlite: payload line does not match key {dataset_line}")
            if row.get("status") == "passed":
                passing.append(row)
    return passing


async def caption_one(client, key, root, row, path, semaphore):
    async with semaphore:
        if path.exists():
            read_cache(path)
            return "cached"
        preview = await asyncio.to_thread(load_preview, root, row, path.stem)
        payload = {
            **OPTIONS,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": preview}},
            ]}],
        }
        for attempt in range(1, MAX_ATTEMPTS + 1):
            response = await completion(client, TINKER, key, payload)
            if response.get("model") != BASE or not response.get("choices"):
                raise RuntimeError("Unexpected brief model or missing completion choice")
            choice = response["choices"][0]
            if choice.get("finish_reason") == "length":
                continue
            try:
                brief = parse_brief(choice["message"].get("content"))
            except ValueError:
                continue
            atomic_json(path, {"model": BASE, "png_sha256": path.stem, "brief": brief,
                               "request_id": response.get("id"), "attempts": attempt})
            return "captioned"
    raise RuntimeError(f"No valid brief for source line {row['dataset_line']} after {MAX_ATTEMPTS} attempts")


async def caption(renders, cache, jobs, limit):
    root = renders.resolve()
    passing = passing_snapshot(root)
    counts = Counter()
    seen = set()
    pending = []
    for row in passing:
        path = cache_file(cache, row)
        if path in seen:
            counts["shared_png"] += 1
            continue
        seen.add(path)
        if path.exists():
            read_cache(path)
            counts["cached"] += 1
        elif limit is None or len(pending) < limit:
            pending.append((row, path))
        else:
            counts["over_limit"] += 1
    print(json.dumps({"passing_snapshot": len(passing), "scheduled": len(pending), **counts}), flush=True)
    if not pending:
        return
    key = os.environ.get("TINKER_API_KEY")
    if not key:
        raise RuntimeError("TINKER_API_KEY is required to write missing visual briefs")
    pending[0][1].parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(jobs)
    chunk_size = 4 * jobs
    async with httpx.AsyncClient(timeout=300) as client:
        for start in range(0, len(pending), chunk_size):
            results = await asyncio.gather(*(
                caption_one(client, key, root, row, path, semaphore)
                for row, path in pending[start:start + chunk_size]
            ))
            counts.update(results)
            print(json.dumps(dict(counts)), flush=True)


def manifest_for(dataset, results_path):
    path = dataset.with_name(f"{dataset.name}.manifest.json")
    manifest = read_object(path.read_bytes(), path)
    results, counts, results_digest = read_results(results_path)
    if manifest.get("results_sha256") != results_digest:
        raise ValueError("Render results hash does not match the clean dataset manifest")
    passing = [row for _, (row, _) in sorted(results.items()) if row["status"] == "passed"]
    if not passing or len(passing) != manifest.get("output_rows") or len(passing) != counts["passed"]:
        raise ValueError("Render results do not match the clean dataset's passing row count")
    return manifest, passing


def materialize(dataset, results_path, output, cache):
    if len({path.resolve() for path in (dataset, results_path, output)}) != 3:
        raise ValueError("Dataset, render results, and output must be different files")
    manifest, passing = manifest_for(dataset, results_path)
    input_hash = sha256()
    output_hash = sha256()
    with run_lock(output.parent):
        temporary = None
        try:
            with dataset.open("rb") as source, NamedTemporaryFile(
                dir=output.parent, prefix=f".{output.name}.", delete=False,
            ) as target:
                temporary = Path(target.name)
                for raw, result in zip(source, passing, strict=True):
                    input_hash.update(raw)
                    source_line = result["dataset_line"]
                    row = read_object(raw, f"{dataset}: original source line {source_line}")
                    sketch_id = row.get("id")
                    if ("id" not in row or row.get("mode") != "p5js" or type(sketch_id) is not type(result["id"])
                            or sketch_id != result["id"]):
                        raise ValueError(f"Clean dataset and render result differ at source line {source_line}")
                    if "image_brief" in row:
                        raise ValueError(f"Original row already has an image_brief at source line {source_line}")
                    row["image_brief"] = read_cache(cache_file(cache, result))
                    encoded = (json.dumps(row, sort_keys=True) + "\n").encode()
                    target.write(encoded)
                    output_hash.update(encoded)
                if input_hash.hexdigest() != manifest.get("output_sha256"):
                    raise ValueError("Clean dataset hash does not match its manifest")
                target.flush()
                os.fsync(target.fileno())
            temporary.replace(output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print(json.dumps({"output": str(output), "output_rows": len(passing),
                      "output_sha256": output_hash.hexdigest(), "caption_model": BASE,
                      "caption_cache_namespace": CACHE_NAMESPACE}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--renders", type=Path, help="Runner directory containing progress.sqlite and PNGs")
    mode.add_argument("--dataset", type=Path, help="Render-passing JSONL and its adjacent manifest")
    parser.add_argument("--cache", required=True, type=Path, help="Directory for reusable visual briefs")
    parser.add_argument("--jobs", type=int, default=8, help="Concurrent vision requests")
    parser.add_argument("--limit", type=int, help="Maximum new vision requests in this snapshot")
    parser.add_argument("--manifest-results", type=Path, help="Verified runner results.jsonl")
    parser.add_argument("--output", type=Path, help="Paired dataset JSONL")
    args = parser.parse_args()
    if args.jobs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--jobs and --limit must be positive")
    if args.renders is not None:
        if args.manifest_results or args.output:
            parser.error("--manifest-results and --output are for --dataset")
        load_dotenv(".env")
        asyncio.run(caption(args.renders, args.cache, args.jobs, args.limit))
    else:
        if args.manifest_results is None or args.output is None:
            parser.error("--dataset requires --manifest-results and --output")
        materialize(args.dataset, args.manifest_results, args.output, args.cache)


if __name__ == "__main__":
    main()
