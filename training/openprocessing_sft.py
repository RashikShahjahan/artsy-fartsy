"""Train an independent native Inkling p5.js artist from an OpenProcessing JSONL export."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import random

if __package__:
    from .run_store import atomic_json, atomic_text, contents, run_lock
else:
    from run_store import atomic_json, atomic_text, contents, run_lock


TOKENIZER = "thinkingmachines/Inkling-2-Mini"
CONTEXT_WINDOW = 65536
BASE = f"{TOKENIZER}:peft:{CONTEXT_WINDOW}:free"
RENDERER = "tml_v0"
EFFORT = 0.0
SEED = 20261129
RANK = 16
BATCH_SIZE = 32
BATCH_TOKENS = 131072
LEARNING_RATE = 1e-4
CHECKPOINT_INTERVAL = 25
TAB_BOUNDARY = "\n\n// --- OpenProcessing tab ---\n\n"
CONTRACT = (
    "Create a p5.js sketch for this brief. Return only the JavaScript source for the sketch, "
    "without Markdown fences or an explanation."
)


@dataclass(frozen=True)
class Source:
    offset: int
    line: int
    length: int
    supervised_tokens: int
    digest: str


def parse_source(raw, image_briefs=False):
    try:
        row = json.loads(raw)
        if not isinstance(row, dict):
            return None, "invalid_row"
        if row.get("mode") != "p5js":
            return None, "wrong_mode"
        if image_briefs:
            image_brief = row.get("image_brief")
            if not isinstance(image_brief, str) or not image_brief.strip():
                return None, "missing_image_brief"
            brief = [image_brief.strip()]
        else:
            brief = [
                value.strip() for key in ("title", "description", "instructions")
                if isinstance(value := row.get(key), str) and value.strip()
            ]
        tabs = row.get("code")
        if not isinstance(tabs, list) or any(not isinstance(tab, str) for tab in tabs):
            return None, "invalid_code"
        if not any(tab.strip() for tab in tabs):
            return None, "empty_code"
        messages = [
            {"role": "user", "content": "\n\n".join([*brief, CONTRACT])},
            {"role": "assistant", "content": TAB_BOUNDARY.join(tabs)},
        ]
        for message in messages:
            message["content"].encode("utf-8")
    except (ValueError, UnicodeError, RecursionError):
        return None, "invalid_row"
    return (row, messages), None


def render_example(renderer, messages):
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    model_input, weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=EFFORT,
    )
    length = model_input.length
    if length > CONTEXT_WINDOW:
        return None, length, 0
    datum = datum_from_model_input_weights(model_input, weights)
    return datum, length, int(sum(datum.loss_fn_inputs["weights"].data))


def scan(dataset, renderer, expected_sha256, image_briefs=False):
    digest = sha256()
    counts = Counter()
    licenses = Counter()
    examples = []
    with dataset.open("rb") as file:
        line = 0
        while raw := file.readline():
            line += 1
            offset = file.tell() - len(raw)
            digest.update(raw)
            parsed, reason = parse_source(raw, image_briefs)
            if reason == "missing_image_brief":
                raise ValueError(f"{dataset}:{line}: --image-briefs requires a nonempty image_brief")
            if reason is None:
                row, messages = parsed
                _, length, supervised = render_example(renderer, messages)
                if length > CONTEXT_WINDOW:
                    reason = "over_context"
                elif not supervised:
                    reason = "no_supervised_tokens"
                else:
                    examples.append(Source(offset, line, length, supervised, sha256(raw).hexdigest()))
                    licenses[json.dumps(row.get("license"), sort_keys=True)] += 1
                    reason = "accepted"
            counts[reason] += 1
            if line % 2000 == 0:
                print(json.dumps({"preflight_rows": line, "counts": dict(counts)}), flush=True)
    fingerprint = digest.hexdigest()
    if expected_sha256 and fingerprint != expected_sha256:
        raise ValueError(f"Dataset SHA-256 mismatch. Expected {expected_sha256}, found {fingerprint}")
    if not examples:
        raise ValueError(f"No viable p5.js examples. Counts: {dict(counts)}")
    return examples, {
        "path": str(dataset.resolve()), "sha256": fingerprint,
        "rows": sum(counts.values()), "counts": dict(counts), "licenses": dict(licenses),
    }


def batch_plan(examples):
    order = examples.copy()
    random.Random(SEED).shuffle(order)
    batches = []
    batch = []
    length = 0
    for source in order:
        if len(batch) == BATCH_SIZE or length + source.length > BATCH_TOKENS:
            batches.append(batch)
            batch = []
            length = 0
        batch.append(source)
        length += source.length
    if batch:
        batches.append(batch)
    return batches


def batch_data(file, renderer, sources, tinker, image_briefs=False):
    token_count = sum(source.supervised_tokens for source in sources)
    batch = []
    for source in sources:
        file.seek(source.offset)
        raw = file.readline()
        if sha256(raw).hexdigest() != source.digest:
            raise ValueError(f"Dataset changed after preflight at line {source.line}")
        parsed, reason = parse_source(raw, image_briefs)
        if reason is not None:
            raise ValueError(f"Could not reconstruct training data at line {source.line}: {reason}")
        _, messages = parsed
        datum, length, supervised = render_example(renderer, messages)
        if length != source.length or supervised != source.supervised_tokens:
            raise ValueError(f"Tokenization changed after preflight at line {source.line}")
        inputs = dict(datum.loss_fn_inputs)
        weights = inputs["weights"]
        inputs["weights"] = tinker.TensorData(
            data=[weight / token_count for weight in weights.data],
            dtype="float32", shape=weights.shape,
        )
        batch.append(tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
    return batch, token_count


def restore_metrics(path, step):
    """Keep only the metrics that correspond to the committed optimizer state."""
    if not path.exists():
        return
    committed = []
    for line in path.read_text().splitlines(keepends=True):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if not line.endswith("\n"):
                break
            raise
        if row["step"] <= step:
            committed.append(line if line.endswith("\n") else line + "\n")
    atomic_text(path, "".join(committed))


def train(args, renderer, batches, manifest):
    import tinker

    output = args.output_dir
    with run_lock(output):
        manifest_path = output / "manifest.json"
        checkpoint_path = output / "checkpoint.json"
        final_path = output / "final.json"
        metrics_path = output / "metrics.jsonl"
        if args.resume:
            if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Resume requires the same dataset, script, packages, and training settings")
        else:
            if contents(output):
                raise ValueError("Output already contains a run. Choose a fresh directory or use --resume")
            atomic_json(manifest_path, manifest)
        if final_path.exists():
            print(final_path.read_text(), flush=True)
            return

        checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {"step": 0}
        start_step = checkpoint["step"]
        if not 0 <= start_step <= len(batches):
            raise ValueError("Checkpoint step lies outside the training plan")
        restore_metrics(metrics_path, start_step)
        service = tinker.ServiceClient()
        if start_step:
            client = service.create_training_client_from_state_with_optimizer(checkpoint["state_path"])
        else:
            client = service.create_lora_training_client(base_model=BASE, rank=args.rank, seed=SEED)
        if isinstance(client, tinker.APIFuture):
            client = client.result()
        print(json.dumps({"training_client_ready": True, "start_step": start_step}), flush=True)

        adam = tinker.AdamParams(learning_rate=LEARNING_RATE)
        with args.dataset.open("rb") as dataset, metrics_path.open("a") as metrics:
            for step, sources in enumerate(batches[start_step:], start_step + 1):
                batch, token_count = batch_data(dataset, renderer, sources, tinker, args.image_briefs)
                result = client.forward_backward(batch, "cross_entropy").result()
                client.optim_step(adam).result()
                row = {
                    "step": step, "supervised_tokens": token_count, "examples": len(batch),
                    "sequence_tokens": sum(source.length for source in sources),
                    "learning_rate": LEARNING_RATE, "metrics": result.metrics,
                }
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                print(json.dumps(row), flush=True)
                if step == 1 or step % CHECKPOINT_INTERVAL == 0 or step == len(batches):
                    # The previous slot stays available until the new cursor is committed.
                    slot = 1 - checkpoint.get("slot", 1)
                    state = client.save_state(f"openprocessing-p5js-rolling-{slot}", overwrite=True).result()
                    checkpoint = {"step": step, "state_path": state.path, "slot": slot}
                    atomic_json(checkpoint_path, checkpoint)
                    print(json.dumps({"checkpoint": checkpoint}), flush=True)

        sampler = client.save_weights_for_sampler("openprocessing-p5js-final").result()
        final = {**checkpoint, "sampler_path": sampler.path}
        atomic_json(final_path, final)
        print(json.dumps(final), flush=True)


def main():
    from dotenv import load_dotenv
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-sha256", help="Require this SHA-256 for the input JSONL")
    parser.add_argument("--rank", type=int, default=RANK, help="LoRA rank")
    parser.add_argument("--image-briefs", action="store_true", help="Use only image_brief as the sketch brief")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Validate data and native token counts")
    mode.add_argument("--resume", action="store_true", help="Continue from the committed optimizer state")
    args = parser.parse_args()
    if args.rank < 1:
        parser.error("--rank must be positive")

    load_dotenv(".env")
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(TOKENIZER))
    examples, source = scan(args.dataset, renderer, args.expected_sha256, args.image_briefs)
    batches = batch_plan(examples)
    manifest = {
        "dataset": source, "model": BASE, "tokenizer": TOKENIZER, "renderer": RENDERER,
        "effort": EFFORT, "rank": args.rank, "epochs": 1, "seed": SEED,
        "max_batch_examples": BATCH_SIZE, "max_batch_sequence_tokens": BATCH_TOKENS,
        "learning_rate": LEARNING_RATE, "checkpoint_interval": CHECKPOINT_INTERVAL,
        "generation_contract": CONTRACT, "tab_boundary": TAB_BOUNDARY,
        "training_examples": len(examples), "total_steps": len(batches),
        "max_sequence_tokens": max(example.length for example in examples),
        "sequence_tokens": sum(example.length for example in examples),
        "supervised_tokens": sum(example.supervised_tokens for example in examples),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "packages": {name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers")},
    }
    if args.image_briefs:
        manifest["image_briefs"] = True
    print(json.dumps({"manifest": manifest}), flush=True)
    if not args.check_only:
        train(args, renderer, batches, manifest)


if __name__ == "__main__":
    main()
