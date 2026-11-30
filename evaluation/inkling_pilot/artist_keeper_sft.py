"""Train an Inkling artist on JavaScript from human-kept prints."""
import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import random
import sqlite3

from dotenv import load_dotenv
from PIL import Image

from .generate import BASE, CONTRACT, save

TOKENIZER = "thinkingmachines/Inkling-2-Mini"
RENDERER = "tml_v0"
EFFORT = 0.0
SEED = 20261128
BATCH = 16
RANK = 32
LR = 0.0002


def keeper_examples(root, name, expected_splits, expected_keepers):
    manifest_bytes = (root / "manifest.json").read_bytes()
    rows = json.loads(manifest_bytes)
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows) or Counter(row["split"] for row in rows) != expected_splits:
        raise ValueError(f"Unexpected brief IDs or split counts in {root}")
    db_path = (root / "votes.sqlite").resolve().as_uri()
    with sqlite3.connect(f"{db_path}?mode=ro", uri=True) as db:
        if not db.execute("SELECT 1 FROM lock WHERE id=1").fetchone():
            raise ValueError(f"Human review is still open in {root}")
        votes = dict(db.execute("SELECT id, value FROM votes"))
    if set(votes) != ids:
        raise ValueError(f"Incomplete or mismatched votes in {root}")

    examples = []
    for row in rows:
        if row["split"] in ("development", "test"):
            continue
        brief_id = row["id"]
        allowed = set(row["display"])
        kept = json.loads(votes[brief_id])["keep"]
        if len(allowed) != 4 or len(set(kept)) != len(kept) or not set(kept) <= allowed:
            raise ValueError(f"Invalid keeper vote in {root} for {brief_id}")
        for candidate in kept:
            directory = root / candidate
            accepted = [path for path in directory.glob("*.js")
                        if path.stem.isdecimal() and not path.with_suffix(".error").exists()]
            if len(accepted) != 1:
                raise ValueError(f"Missing or ambiguous accepted source for {directory}")
            source = accepted[0]
            code = source.read_bytes()
            metadata_path = source.with_suffix(".json")
            metadata = json.loads(metadata_path.read_bytes())
            if not code.strip() or metadata["model"] != BASE:
                raise ValueError(f"Unexpected generating model or empty source for {directory}")
            image = directory / "render.png"
            with Image.open(image) as im:
                if im.format != "PNG" or not all(v > 0 for v in im.size):
                    raise ValueError(f"Unexpected render for {directory}")
                im.verify()
            examples.append({
                "collection": name,
                "brief_id": brief_id,
                "brief_split": row["split"],
                "candidate": candidate,
                "attempt": int(source.stem),
                "request_id": metadata.get("request_id"),
                "source_sha256": sha256(code).hexdigest(),
                "render_sha256": sha256(image.read_bytes()).hexdigest(),
                "messages": [
                    {"role": "user", "content": row["brief"] + "\n\n" + CONTRACT},
                    {"role": "assistant", "content": code.decode("utf-8")},
                ],
            })
    if len(examples) != expected_keepers:
        raise ValueError(f"Expected {expected_keepers} keepers in {root}, found {len(examples)}")
    return examples, sha256(manifest_bytes).hexdigest()


def encode_examples(examples):
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = renderers.get_renderer(RENDERER, get_tokenizer(TOKENIZER))
    data = []
    for example in examples:
        model_input, weights = renderer.build_supervised_example(
            example["messages"], train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
            effort=EFFORT,
        )
        datum = datum_from_model_input_weights(model_input, weights)
        if not any(datum.loss_fn_inputs["weights"].data):
            raise ValueError(f"No supervised tokens for {example['candidate']}")
        data.append(datum)
    return data


def train(output, examples_text, manifest, data):
    import tinker

    output.mkdir(parents=True, exist_ok=True)
    with (output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Training inputs or settings differ from the saved run")
        save(manifest_path, manifest)
        examples_path = output / "examples.jsonl"
        pending_examples = examples_path.with_suffix(".tmp")
        pending_examples.write_text(examples_text, encoding="utf-8")
        pending_examples.replace(examples_path)

        final_path = output / "final.json"
        if final_path.exists():
            print(final_path.read_text(), flush=True)
            return
        service = tinker.ServiceClient()
        checkpoint_path = output / "checkpoint.json"
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text())
            client = service.create_training_client_from_state_with_optimizer(
                checkpoint["state_path"])
        else:
            checkpoint = {"step": 0}
            client = service.create_lora_training_client(base_model=BASE, rank=RANK, seed=SEED)
        if isinstance(client, tinker.APIFuture):
            client = client.result()

        random.Random(SEED).shuffle(data)
        for start in range(checkpoint["step"] * BATCH, len(data), BATCH):
            batch = data[start:start + BATCH]
            token_count = sum(sum(datum.loss_fn_inputs["weights"].data) for datum in batch)
            normalized = []
            for datum in batch:
                inputs = dict(datum.loss_fn_inputs)
                weights = inputs["weights"]
                inputs["weights"] = tinker.TensorData(
                    data=[weight / token_count for weight in weights.data],
                    dtype="float32", shape=weights.shape,
                )
                normalized.append(tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
            result = client.forward_backward(normalized, "cross_entropy").result()
            client.optim_step(tinker.AdamParams(learning_rate=LR)).result()

            step = start // BATCH + 1
            print(json.dumps({
                "step": step, "supervised_tokens": token_count,
                "batch_size": len(batch), "metrics": result.metrics,
            }), flush=True)
            if step % 10 == 0 or start + BATCH >= len(data):
                state = client.save_state("artist-keeper-latest", overwrite=True).result()
                checkpoint = {"step": step, "state_path": state.path}
                save(checkpoint_path, checkpoint)

        sampler = client.save_weights_for_sampler("artist-keeper-final").result()
        final = {**checkpoint, "sampler_path": sampler.path}
        save(final_path, final)
        print(json.dumps(final), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "collection", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--check-only", action="store_true",
                        help="Validate the locked inputs and native tokenization without training")
    args = parser.parse_args()
    load_dotenv(".env")
    pilot, pilot_hash = keeper_examples(
        args.pilot, "blind-pilot", {"calibration": 20, "heldout": 40}, 82)
    geometry, geometry_hash = keeper_examples(
        args.collection, "geometry-400", {"train": 240, "development": 60, "test": 100}, 385)
    examples = pilot + geometry
    if len({example["candidate"] for example in examples}) != len(examples):
        raise ValueError("Duplicate candidate across training examples")
    examples_text = "".join(json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n"
                            for example in examples)
    data = encode_examples(examples)
    manifest = {
        "base": BASE, "tokenizer": TOKENIZER, "renderer": RENDERER, "effort": EFFORT,
        "generation_contract": CONTRACT,
        "rank": RANK, "batch_size": BATCH, "learning_rate": LR, "epochs": 1, "seed": SEED,
        "examples_sha256": sha256(examples_text.encode("utf-8")).hexdigest(),
        "sources": {
            "blind-pilot": {"manifest_sha256": pilot_hash, "keepers": len(pilot)},
            "geometry-400": {"manifest_sha256": geometry_hash, "keepers": len(geometry)},
        },
        "training_examples": len(examples),
        "supervised_tokens": sum(sum(datum.loss_fn_inputs["weights"].data) for datum in data),
        "packages": {name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers")},
    }
    print(json.dumps(manifest), flush=True)
    if not args.check_only:
        train(args.output, examples_text, manifest, data)


if __name__ == "__main__":
    main()
