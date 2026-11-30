"""Materialize the original OpenProcessing rows that passed the render runner."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

if __package__:
    from .run_store import atomic_json, run_lock
else:
    from run_store import atomic_json, run_lock


SHA256 = re.compile(r"[a-f0-9]{64}")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
VALID_STATUSES = {
    "passed", "empty_source", "invalid_source", "hard_timeout", "javascript_error",
    "frame_timeout", "canvas_error", "capture_error",
}


def read_object(raw, location):
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ValueError(f"{location}: invalid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{location}: expected a JSON object")
    return value


def verify_png(results_dir, relative_path, expected_hash, location):
    if not isinstance(relative_path, str) or not relative_path or Path(relative_path).is_absolute():
        raise ValueError(f"{location}: missing or invalid relative PNG path")
    if not isinstance(expected_hash, str) or not SHA256.fullmatch(expected_hash):
        raise ValueError(f"{location}: missing or invalid PNG SHA-256")
    path = (results_dir / relative_path).resolve()
    if not path.is_relative_to(results_dir):
        raise ValueError(f"{location}: PNG path escapes {results_dir}")
    with path.open("rb") as handle:
        if handle.read(len(PNG_SIGNATURE)) != PNG_SIGNATURE:
            raise ValueError(f"{location}: invalid PNG file {path}")
        handle.seek(0)
        actual_hash = file_digest(handle, "sha256").hexdigest()
    if actual_hash != expected_hash:
        raise ValueError(f"{location}: PNG SHA-256 mismatch for {path}")


def read_results(path):
    results = {}
    digest = sha256()
    counts = Counter()
    with path.open("rb") as handle:
        for number, raw in enumerate(handle, 1):
            digest.update(raw)
            location = f"{path}:{number}"
            row = read_object(raw, location)
            dataset_line = row.get("dataset_line")
            if type(dataset_line) is not int or dataset_line < 1 or dataset_line in results:
                raise ValueError(f"{location}: invalid or duplicate dataset_line {dataset_line!r}")
            status = row.get("status")
            if not isinstance(status, str) or status not in VALID_STATUSES:
                raise ValueError(f"{location}: invalid or unhealthy runner status {status!r}")
            if "id" not in row:
                raise ValueError(f"{location}: missing sketch id")
            results[dataset_line] = row, location
            counts[status] += 1
    return results, counts, digest.hexdigest()


def check_summary(summary, image, counts):
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image) or summary.get("image") != image:
        raise ValueError("Runner summary does not match the expected pinned renderer image")
    if (summary.get("engine"), summary.get("frame"), summary.get("network")) != ("p5.js 1.11.3", 1, "disabled"):
        raise ValueError("Runner summary does not match the expected offline p5.js first-frame render")
    statuses = summary.get("statuses")
    if not isinstance(statuses, dict) or any(
        status not in VALID_STATUSES or type(total) is not int or total < 0
        for status, total in statuses.items()
    ):
        raise ValueError("Runner summary has invalid render statuses")
    if Counter(statuses) != counts:
        raise ValueError("Runner summary status counts do not match the result rows")
    for key in ("p5js_rows", "selected_p5js_rows", "completed"):
        if type(summary.get(key)) is not int or summary[key] != sum(counts.values()):
            raise ValueError(f"Runner summary has incomplete or inconsistent {key}")
    if not counts["passed"]:
        raise ValueError("Runner has no passing rows")


def materialize(source_path, results_path, summary_path, output_path, image):
    manifest_path = output_path.with_name(f"{output_path.name}.manifest.json")
    paths = (source_path, results_path, summary_path, output_path, manifest_path)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Source, results, summary, output, and manifest paths must differ")
    summary_raw = summary_path.read_bytes()
    summary = read_object(summary_raw, summary_path)
    results, counts, results_sha256 = read_results(results_path)
    check_summary(summary, image, counts)
    results_dir = results_path.parent.resolve()
    source_hash = sha256()
    output_hash = sha256()
    source_rows = 0
    p5js_rows = 0
    written = 0
    with run_lock(output_path.parent):
        temporary = None
        try:
            with source_path.open("rb") as source, NamedTemporaryFile(
                dir=output_path.parent, prefix=f".{output_path.name}.", delete=False,
            ) as output:
                temporary = Path(output.name)
                for source_rows, raw in enumerate(source, 1):
                    source_hash.update(raw)
                    location = f"{source_path}:{source_rows}"
                    source_row = read_object(raw, location)
                    if source_row.get("mode") != "p5js":
                        if source_rows in results:
                            raise ValueError(f"{location}: result exists for a non-p5.js row")
                        continue
                    p5js_rows += 1
                    if source_rows not in results:
                        raise ValueError(f"{location}: missing render result")
                    result, result_location = results.pop(source_rows)
                    sketch_id = source_row.get("id")
                    if "id" not in source_row or type(sketch_id) is not type(result["id"]) or sketch_id != result["id"]:
                        raise ValueError(f"{result_location}: sketch ID mismatch at {location}")
                    if result["status"] == "passed":
                        verify_png(results_dir, result.get("png"), result.get("png_sha256"), result_location)
                        output.write(raw)
                        output_hash.update(raw)
                        written += 1
                if source_hash.hexdigest() != summary.get("dataset_sha256"):
                    raise ValueError("Full source SHA-256 does not match the runner summary")
                if results or p5js_rows != summary["p5js_rows"] or written != counts["passed"]:
                    raise ValueError("Runner result coverage does not match the full source")
                output.flush()
                os.fsync(output.fileno())
            manifest = {
                "input": str(source_path),
                "input_sha256": source_hash.hexdigest(),
                "input_rows": source_rows,
                "p5js_rows": p5js_rows,
                "results": str(results_path),
                "results_sha256": results_sha256,
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_raw).hexdigest(),
                "image": image,
                "frame": summary["frame"],
                "seed": summary.get("seed"),
                "statuses": dict(sorted(counts.items())),
                "output": str(output_path),
                "output_sha256": output_hash.hexdigest(),
                "output_rows": written,
            }
            temporary.replace(output_path)
            atomic_json(manifest_path, manifest)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Original mixed-mode training JSONL")
    parser.add_argument("--results", type=Path, required=True, help="Render runner results.jsonl")
    parser.add_argument("--summary", type=Path, required=True, help="Render runner summary.json")
    parser.add_argument("--image", required=True, help="Expected pinned renderer image ID (sha256:...)")
    parser.add_argument("--output", type=Path, required=True, help="Filtered p5.js JSONL")
    args = parser.parse_args()
    try:
        manifest = materialize(args.input, args.results, args.summary, args.output, args.image)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
