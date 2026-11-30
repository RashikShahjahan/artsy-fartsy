"""Train a personal keep/pass judge after the blind collection is locked."""
import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import random
import sqlite3
import time

from dotenv import load_dotenv
from PIL import Image

from generate import BASE, save

SEED = 20261128
BATCH = 16
RANK = 16
LR = 0.00005
QUESTION = ("Would this reviewer keep the rendered print for the following brief? "
            "Reply with K for keep or P for pass.\n\nBrief: ")


def is_locked(root):
    with sqlite3.connect(f"file:{root}/votes.sqlite?mode=ro", uri=True) as db:
        return bool(db.execute("SELECT 1 FROM lock").fetchone())


def examples(root, pilot=False):
    if not is_locked(root):
        raise ValueError(f"Human review is still open: {root}")
    rows = json.loads((root / "manifest.json").read_text())
    with sqlite3.connect(f"file:{root}/votes.sqlite?mode=ro", uri=True) as db:
        votes = {key: json.loads(v) for key, v in db.execute("SELECT id,value FROM votes")}
    if len(rows) != (60 if pilot else 400) or set(votes) != {r["id"] for r in rows}:
        raise ValueError("Incomplete or mismatched human review")
    records = []
    for r in rows:
        split = "train" if pilot else r["split"]
        if split == "test":
            continue
        if split not in ("train", "development"):
            raise ValueError("Unexpected split")
        vote = votes[r["id"]]
        if len(set(r["display"])) != 4 or not set(vote["keep"]).issubset(r["display"]):
            raise ValueError("Invalid reviewed set")
        for cid in r["display"]:
            image = (root / cid / "render.png").resolve()
            with Image.open(image) as im:
                if im.format != "PNG" or not all(v > 0 for v in im.size):
                    raise ValueError(f"Unexpected render: {image}")
                im.verify()
            records.append(dict(split=split, brief=r["brief"], brief_id=r["id"],
                                candidate=cid, image=str(image), sha256=sha256(image.read_bytes()).hexdigest(),
                                keep=cid in vote["keep"]))
    return records


class Encoder:
    def __init__(self):
        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        tokenizer = get_tokenizer("thinkingmachines/Inkling-2-Mini")
        self.renderer = renderers.get_renderer("tml_v0", tokenizer)
        self.labels = {}
        for value, text in ((True, "K"), (False, "P")):
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(f"Expected one token for {text}")
            self.labels[value] = tokens[0]

    def encode(self, record, keep, scale=1):
        import tinker
        from tinker_cookbook.renderers import TrainOnWhat
        from tinker_cookbook.supervised.common import datum_from_model_input_weights
        answer = "K" if keep else "P"
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": QUESTION + record["brief"]},
                {"type": "image", "image": record["image"]}]},
            {"role": "assistant", "content": answer}]
        model_input, weights = self.renderer.build_supervised_example(
            messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=0.0)
        datum = datum_from_model_input_weights(model_input, weights)
        orig = datum.loss_fn_inputs
        positions = [i for i, (token, w) in enumerate(zip(orig["target_tokens"].data, orig["weights"].data))
                     if w > 0 and token == self.labels[keep]]
        if len(positions) != 1:
            raise ValueError("Class token missing or ambiguous in supervised answer")
        index = positions[0]
        mask = [0.] * len(orig["weights"].data)
        mask[index] = scale
        inputs = dict(orig, weights=tinker.TensorData(data=mask, dtype="float32", shape=[len(mask)]))
        return tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs), index


def development(client, encoder, rows):
    scores = []
    for start in range(0, len(rows), BATCH // 2):
        batch = rows[start:start + BATCH // 2]
        encoded = [encoder.encode(row, label) for row in batch for label in (True, False)]
        out = client.forward([d for d, _ in encoded], "cross_entropy").result()
        logps = [v["logprobs"].data[i] for v, (_, i) in zip(out.loss_fn_outputs, encoded, strict=True)]
        for i, row in enumerate(batch):
            scores.append(dict(candidate=row["candidate"], brief_id=row["brief_id"],
                               keep=row["keep"], margin=logps[2*i]-logps[2*i+1]))
    by_brief = defaultdict(list)
    for row in scores:
        by_brief[row["brief_id"]].append(row)
    top = [max(group, key=lambda r: r["margin"]) for group in by_brief.values()]
    return dict(briefs=len(top), top_pick_kept=sum(r["keep"] for r in top)/len(top),
                random_pick_kept=sum(r["keep"] for r in scores)/len(scores),
                class_accuracy=sum((r["margin"]>0)==r["keep"] for r in scores)/len(scores),
                predictions=scores)


def train(pilot, collection, output):
    import tinker
    records = examples(pilot, pilot=True) + examples(collection)
    train_rows = [r for r in records if r["split"] == "train"]
    dev_rows = [r for r in records if r["split"] == "development"]
    if (len(train_rows),len(dev_rows)) != (1200,240):
        raise ValueError("Unexpected training/development split")
    text = "".join(json.dumps(row, sort_keys=True)+"\n" for row in records)
    manifest = dict(base=BASE, rank=RANK, batch=BATCH, lr=LR, epochs=1, seed=SEED,
                    question=QUESTION, sha256=sha256(text.encode()).hexdigest(),
                    training=len(train_rows), development=len(dev_rows), reserved_test_briefs=100,
                    training_labels=dict(Counter("keep" if r["keep"] else "pass" for r in train_rows)))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = output / "manifest.json"
        if old.exists() and json.loads(old.read_text()) != manifest:
            raise ValueError("Training inputs differ from the saved run")
        save(old, manifest)
        (output / "labeled-examples.jsonl").write_text(text)
        final = output / "final.json"
        if final.exists():
            print("Completed run already present", flush=True)
            return
        encoder = Encoder()
        service = tinker.ServiceClient()
        progress = output / "checkpoint.json"
        step = 0
        if progress.exists():
            ckpt = json.loads(progress.read_text())
            client = service.create_training_client_from_state_with_optimizer(ckpt["state_path"])
            step = ckpt["step"]
        else:
            client = service.create_lora_training_client(base_model=BASE, rank=RANK, seed=SEED)
        if isinstance(client, tinker.APIFuture):
            client = client.result()
        random.Random(SEED).shuffle(train_rows)
        for offset in range(step * BATCH, len(train_rows), BATCH):
            batch = train_rows[offset:offset+BATCH]
            data = [encoder.encode(r, r["keep"], 1 / len(batch))[0] for r in batch]
            loss = client.forward_backward(data, "cross_entropy").result()
            client.optim_step(tinker.AdamParams(learning_rate=LR)).result()
            step += 1
            print(json.dumps(dict(step=step, metrics=loss.metrics)), flush=True)
            if step % 10 == 0 or offset + BATCH >= len(train_rows):
                path = client.save_state(f"judge-step-{step}", overwrite=True).result().path
                save(progress, dict(step=step, state_path=path))
        sampler_file = output / "sampler.json"
        if not sampler_file.exists():
            sampler_path = client.save_weights_for_sampler("judge-final").result().path
            save(sampler_file, dict(path=sampler_path))
        sampler = json.loads(sampler_file.read_text())["path"]
        report = development(client, encoder, dev_rows)
        save(output / "development.json", report)
        save(final, dict(step=step, sampler_path=sampler, state_path=json.loads(progress.read_text())["state_path"]))
        print("Completed keep/pass judge SFT", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "collection", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--wait-for-lock", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    load_dotenv(".env")
    if args.preflight:
        sample = examples(args.pilot, pilot=True)[0]
        enc = Encoder()
        for keep in (True, False):
            datum, _ = enc.encode(sample, keep)
            assert sum(datum.loss_fn_inputs["weights"].data) == 1
        print("Verified pilot human labels and both native image/class-token encodings")
    else:
        if args.wait_for_lock:
            print("Waiting for the reviewer to lock all 400 new briefs.", flush=True)
            while not is_locked(args.collection):
                time.sleep(30)
        train(args.pilot, args.collection, args.output)
