"""Train a Bradley–Terry Inkling judge and compare three scorers on the same four-print reviews."""
import argparse
from collections import defaultdict
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import time

from dotenv import load_dotenv
import numpy as np
import tinker
import torch

from generate import BASE, save
from judge_sft import Encoder, LR, QUESTION, RANK, SEED

BRIEFS_PER_STEP = 4


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inputs(dataset, previous):
    manifest = read(dataset / "manifest.json")
    old = read(previous / "manifest.json")
    if old["base"] != BASE or old["question"] != QUESTION or old["sha256"] != manifest["source_examples_sha256"]:
        raise ValueError("Keep/pass checkpoint does not match the reviewed examples")
    fingerprint = {}
    groups = {}
    seen = set()
    images = {}
    for split in ("train", "development"):
        pairfile = dataset / f"{split}.jsonl"
        reviews = dataset / f"{split}.reviews.jsonl"
        for path in (pairfile, reviews):
            fingerprint[path.name] = sha256(path.read_bytes()).hexdigest()
        groups[split] = {}
        for r in lines(reviews):
            brief = r["brief_id"]
            if brief in seen:
                raise ValueError("Duplicate brief")
            seen.add(brief)
            candidates = {}
            for c in r["candidates"]:
                path = dataset / c["image"]
                images[path] = path.stem
                candidates[c["candidate"]] = dict(brief_id=brief, brief=r["prompt"], image=str(path),
                                                   candidate=c["candidate"], keep=c["tier"] != "pass")
            if len(candidates) != 4:
                raise ValueError("Expected four candidates")
            groups[split][brief] = dict(candidates=candidates, pairs=[])
        for p in lines(pairfile):
            g = groups[split][p["brief_id"]]
            for side in ("chosen", "rejected"):
                c = g["candidates"][p[side + "_id"]]
                if c["image"] != str(dataset / p[side]) or c["brief"] != p["prompt"]:
                    raise ValueError("Invalid comparison")
            g["pairs"].append(p)
        for g in groups[split].values():
            if g["pairs"] and not math.isclose(sum(p["weight"] for p in g["pairs"]), 1.0):
                raise ValueError("Invalid per-brief weights")
        counts = manifest["splits"][split]
        if len(groups[split]) != counts["briefs"] or sum(len(g["pairs"]) for g in groups[split].values()) != counts["pairs"]:
            raise ValueError("Split counts do not match manifest")
    for path, digest in images.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Image mismatch: {path}")
    return groups, fingerprint


def encode(encoder, rows):
    return [encoder.encode(r, label) for r in rows for label in (True, False)]


def fit_batch(client, encoder, batch):
    rows = []
    edges = []
    for group in batch:
        # Excluded and unpaired candidates must not contribute gradients.
        used = {p[side] for p in group["pairs"] for side in ("chosen_id", "rejected_id")}
        indices = {}
        for cid, row in group["candidates"].items():
            if cid in used:
                indices[cid] = len(rows)
                rows.append(row)
        for p in group["pairs"]:
            edges.append((indices[p["chosen_id"]], indices[p["rejected_id"]], p["weight"]))
    encoded = encode(encoder, rows)
    winner, loser, weights = zip(*edges)

    def objective(_, logprobs):
        cls = torch.stack([lp[index] for lp, (_, index) in zip(logprobs, encoded, strict=True)])
        margins = cls[::2] - cls[1::2]
        gaps = margins[list(winner)] - margins[list(loser)]
        loss = (torch.nn.functional.softplus(-gaps) * gaps.new_tensor(weights)).sum() / len(batch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite pairwise loss")
        return loss, {"pair_loss": loss.item(), "pairs": len(edges)}

    result = client.forward_backward_custom([d for d, _ in encoded], objective).result()
    client.optim_step(tinker.AdamParams(learning_rate=LR)).result()
    return result.metrics["pair_loss"]


def score(client, encoder, groups, path):
    predictions = read(path) if path.exists() else {}
    rows = [c for g in groups.values() for c in g["candidates"].values() if c["candidate"] not in predictions]
    for start in range(0, len(rows), 12):
        batch = rows[start:start+12]
        encoded = encode(encoder, batch)
        result = client.forward([d for d, _ in encoded], "cross_entropy").result()
        lp = [out["logprobs"].data[pos] for out, (_, pos) in zip(result.loss_fn_outputs, encoded, strict=True)]
        for i, row in enumerate(batch):
            predictions[row["candidate"]] = lp[2*i] - lp[2*i+1]
        save(path, predictions)
        if len(predictions) % 60 == 0:
            print(f"{path.stem}: {len(predictions)} candidates", flush=True)
    return predictions


def metrics(groups, scores):
    details = []
    for brief, g in groups.items():
        prints = list(g["candidates"].values())
        best = max(scores[c["candidate"]] for c in prints)
        top = [c for c in prints if scores[c["candidate"]] == best]
        pairs = []
        for p in g["pairs"]:
            diff = scores[p["chosen_id"]] - scores[p["rejected_id"]]
            pairs.append((p["preference_source"], float(diff > 0) + .5 * (diff == 0)))
        details.append(dict(brief_id=brief, top_kept=sum(c["keep"] for c in top)/len(top),
                            pairs=len(pairs), correct=sum(v for _, v in pairs),
                            original=[v for source,v in pairs if source=="original_tier"],
                            added=[v for source,v in pairs if source=="tie_break"]))
    def accuracy(key):
        vals = [v for d in details for v in d[key]]
        return sum(vals)/len(vals)
    return dict(top_pick_kept=float(np.mean([d["top_kept"] for d in details])),
                pair_accuracy=sum(d["correct"] for d in details)/sum(d["pairs"] for d in details),
                brief_mean_pair_accuracy=float(np.mean([d["correct"]/d["pairs"] for d in details])),
                original_pair_accuracy=accuracy("original"), tie_break_accuracy=accuracy("added")), details


def compare(groups, models):
    ids = {cid for g in groups.values() for cid in g["candidates"]}
    results, per_brief = {}, {}
    for name, scores in models.items():
        if set(scores) != ids or not all(math.isfinite(s) for s in scores.values()):
            raise ValueError("Invalid or incomplete scores")
        results[name], per_brief[name] = metrics(groups, scores)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(groups), size=(10000, len(groups)))
    differences = {}
    for other in ("base", "keep_pass"):
        differences[other] = {}
        for metric in ("top_pick_kept", "pair_accuracy"):
            def sampled(model):
                rows = per_brief[model]
                if metric == "top_pick_kept":
                    return np.array([r["top_kept"] for r in rows])[indices].mean(axis=1)
                return (np.array([r["correct"] for r in rows])[indices].sum(axis=1) /
                        np.array([r["pairs"] for r in rows])[indices].sum(axis=1))
            differences[other][metric] = dict(delta=results["pairwise"][metric]-results[other][metric],
                paired_bootstrap_95=np.quantile(sampled("pairwise")-sampled(other), [.025,.975]).tolist())
    return dict(briefs=len(groups), strict_pairs=sum(len(g["pairs"]) for g in groups.values()),
                random_top_pick_kept=float(np.mean([c["keep"] for g in groups.values() for c in g["candidates"].values()])),
                models=results, pairwise_minus=differences, per_brief=per_brief)


def run(dataset, previous, out):
    groups, data_hashes = inputs(dataset.resolve(), previous)
    dev = groups["development"]
    old = read(previous / "development.json")["predictions"]
    for r in old:
        if r["keep"] != dev[r["brief_id"]]["candidates"][r["candidate"]]["keep"]:
            raise ValueError("Keep/pass cached prediction differs from development label")
    cached = {r["candidate"]:r["margin"] for r in old}
    candidates = {cid for group in dev.values() for cid in group["candidates"]}
    if len(old) != len(candidates) or set(cached) != candidates:
        raise ValueError("Missing keep/pass development predictions")
    cfg = dict(dataset=data_hashes, base=BASE, rank=RANK, lr=LR, seed=SEED, epochs=1,
               briefs_per_step=BRIEFS_PER_STEP, question=QUESTION, keep_pass=read(previous/"final.json"),
               loss="brief-weighted Bradley-Terry on log P(K) minus log P(P)")
    if (out/"config.json").exists() and read(out/"config.json") != cfg:
        raise ValueError("Different inputs for an existing experiment")
    save(out/"config.json", cfg)
    save(out/"keep_pass.json", cached)
    encoder = Encoder()
    service = tinker.ServiceClient()
    checkpoint = out/"checkpoint.json"
    step = 0
    if checkpoint.exists():
        ckpt = read(checkpoint)
        client = service.create_training_client_from_state_with_optimizer(ckpt["state_path"])
        step = ckpt["step"]
    else:
        client = service.create_lora_training_client(base_model=BASE, rank=RANK, seed=SEED)
    if isinstance(client, tinker.APIFuture):
        client = client.result()
    if step and (not (out/"base.json").exists() or set(read(out/"base.json")) != candidates):
        raise ValueError("Missing step-zero base scores")
    base_scores = score(client, encoder, dev, out/"base.json")
    batches = [g for g in groups["train"].values() if g["pairs"]]
    random.Random(SEED).shuffle(batches)
    for start in range(step*BRIEFS_PER_STEP,len(batches),BRIEFS_PER_STEP):
        begin = time.monotonic()
        loss = fit_batch(client,encoder,batches[start:start+BRIEFS_PER_STEP])
        step += 1
        print(json.dumps(dict(step=step, loss=loss, seconds=round(time.monotonic()-begin,1))), flush=True)
        if step % 5 == 0 or start+BRIEFS_PER_STEP >= len(batches):
            state = client.save_state(f"pairwise-{step}", overwrite=True).result().path
            save(checkpoint, dict(step=step,state_path=state))
    if not (out/"sampler.json").exists():
        save(out/"sampler.json",dict(path=client.save_weights_for_sampler("pairwise-final").result().path))
    scores = score(client, encoder, dev, out/"pairwise.json")
    report = compare(dev, dict(base=base_scores, keep_pass=cached, pairwise=scores))
    save(out/"comparison.json", report)
    print(json.dumps(report["models"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset","previous","output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    load_dotenv(".env")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.dataset,args.previous,args.output)
