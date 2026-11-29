"""Build a new ordered dataset from a completed human tie-break review."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from evaluation.inkling_pilot.export_ordered import write_jsonl
from ui.parti_preferences import ROOT, read_tied_pairs


def merge(source, output):
    queue = read_tied_pairs(source)
    uri = (source / "tie-review/decisions.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        votes = dict(db.execute("SELECT pair_key, decision FROM decisions"))
    if votes.keys() != queue.keys():
        raise ValueError("Saved decisions do not match the complete review queue")
    if output.exists():
        raise FileExistsError(output)
    feedback = defaultdict(list)
    for key, pair in queue.items():
        feedback[pair.spec["split"], pair.spec["brief_id"]].append((key, pair, votes[key]))
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["parent_manifest_sha256"] = sha256((source / "manifest.json").read_bytes()).hexdigest()
    manifest["version"] = 2
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir()
        shutil.copytree(source / "images", stage / "images", copy_function=os.link)
        for split, summary in manifest["splits"].items():
            pairs = [json.loads(s) for s in (source / f"{split}.jsonl").read_text().splitlines()]
            original = len(pairs)
            by_brief = defaultdict(list)
            for row in pairs:
                row["preference_source"] = "original_tier"
                by_brief[row["brief_id"]].append(row)
            reviews = []
            explicit_ties = 0
            cyclic = []
            for line in (source / f"{split}.reviews.jsonl").read_text().splitlines():
                review = json.loads(line)
                brief = review["brief_id"]
                review["tie_breaks"] = []
                for key, pair, vote in feedback[split, brief]:
                    a, b = pair.artworks["a"], pair.artworks["b"]
                    review["tie_breaks"].append(dict(pair_key=key, a=a["candidate"],
                                                     b=b["candidate"], decision=vote))
                    if vote == "tie":
                        explicit_ties += 1
                        continue
                    win, lose = (a, b) if vote == "a" else (b, a)
                    row = dict(brief_id=brief, prompt=review["prompt"],
                               chosen=str((ROOT / win["image"]).relative_to(source)),
                               rejected=str((ROOT / lose["image"]).relative_to(source)),
                               chosen_id=win["candidate"], rejected_id=lose["candidate"],
                               chosen_tier=win["tier"], rejected_tier=lose["tier"],
                               preference_source="tie_break")
                    by_brief[brief].append(row)
                    pairs.append(row)
                group = by_brief[brief]
                for row in group:
                    row["weight"] = 1 / len(group)
                edges = {(r["chosen"], r["rejected"]) for r in group}
                images = sorted({image for edge in edges for image in edge})
                if any(all(edge in edges for edge in zip(order, order[1:] + order[:1]))
                       for length in range(3, len(images) + 1) for order in permutations(images, length)):
                    cyclic.append(brief)
                reviews.append(review)
            write_jsonl(stage / f"{split}.reviews.jsonl", reviews)
            write_jsonl(stage / f"{split}.jsonl", pairs)
            summary.update(original_pairs=original, pairs=len(pairs), added_pairs=len(pairs)-original,
                           explicit_ties=explicit_ties, briefs_with_pairs=sum(map(bool, by_brief.values())),
                           briefs_with_strict_cycles=cyclic)
        manifest["review_decisions"] = dict(Counter(votes.values()))
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(merge(args.source.resolve(), args.output.resolve())["splits"], indent=2))
