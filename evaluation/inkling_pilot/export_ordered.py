"""Export strict within-brief preferences from the frozen keep/pass run and locked votes."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sqlite3
import tempfile


TIERS = {"pass": 0, "keep": 1, "favorite": 2}


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def export(run, output):
    source = (run / "labeled-examples.jsonl").read_bytes()
    digest = sha256(source).hexdigest()
    config = json.loads((run / "manifest.json").read_text())
    if digest != config["sha256"]:
        raise ValueError("Frozen training manifest checksum mismatch")
    groups = defaultdict(list)
    split_sizes = Counter()
    hashes = defaultdict(set)
    for line in source.splitlines():
        row = json.loads(line)
        split = row["split"]
        if split not in ("train", "development"):
            raise ValueError(f"Unexpected split {split}")
        groups[row["brief_id"]].append(row)
        split_sizes[split] += 1
        hashes[split].add(row["sha256"])
    if split_sizes != {"train": config["training"], "development": config["development"]}:
        raise ValueError("Split size mismatch")
    overlap = hashes["train"] & hashes["development"]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp, ExitStack() as stack:
        package = Path(temp) / output.name
        images = package / "images"
        images.mkdir(parents=True)
        databases = {}
        summaries = {}
        all_reviews = defaultdict(list)
        all_pairs = defaultdict(list)
        exclusions = defaultdict(Counter)
        for brief_id, rows in groups.items():
            first = rows[0]
            brief, split = first["brief"], first["split"]
            root = Path(first["image"]).parent.parent
            candidates = {r["candidate"] for r in rows}
            if len(rows) != 4 or len(candidates) != 4:
                raise ValueError(f"Incomplete review {brief_id}")
            if root not in databases:
                uri = (root / "votes.sqlite").as_uri() + "?mode=ro"
                db = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
                if not db.execute("SELECT 1 FROM lock").fetchone():
                    raise ValueError(f"Review still open in {root}")
                databases[root] = db
            vote_row = databases[root].execute(
                "SELECT value FROM votes WHERE id = ?", (brief_id,)
            ).fetchone()
            if vote_row is None:
                raise ValueError(f"Missing vote for {brief_id}")
            vote = json.loads(vote_row[0])
            kept, favorite = set(vote["keep"]), vote["favorite"]
            if not kept <= candidates or (favorite is not None and favorite not in kept):
                raise ValueError(f"Invalid vote for {brief_id}")
            prints = []
            for row in rows:
                cid = row["candidate"]
                image = Path(row["image"])
                if (image != root / cid / "render.png" or row["brief"] != brief
                        or row["split"] != split or row["keep"] != (cid in kept)):
                    raise ValueError(f"Review disagrees with frozen training record for {cid}")
                content = image.read_bytes()
                image_hash = sha256(content).hexdigest()
                if image_hash != row["sha256"]:
                    raise ValueError(f"Image checksum mismatch for {cid}")
                target = images / (image_hash + ".png")
                if not target.exists():
                    target.write_bytes(content)
                tier = "favorite" if cid == favorite else "keep" if cid in kept else "pass"
                prints.append(dict(candidate=cid, tier=tier, image=str(target.relative_to(package))))
            all_reviews[split].append(dict(brief_id=brief_id, prompt=brief, source=root.name,
                                           candidates=prints))
            pairs = []
            seen = set()
            for a, b in combinations(prints, 2):
                if a["tier"] == b["tier"]:
                    continue
                winner, loser = sorted((a, b), key=lambda p: TIERS[p["tier"]], reverse=True)
                key = (winner["image"], loser["image"])
                if key[0] == key[1]:
                    raise ValueError(f"Identical images with different tiers in {brief_id}")
                if split == "train" and any(Path(img).stem in overlap for img in key):
                    exclusions[split]["shared_with_development"] += 1
                    continue
                if key in seen:
                    exclusions[split]["duplicate_visual_pair_in_brief"] += 1
                    continue
                seen.add(key)
                pairs.append(dict(brief_id=brief_id, prompt=brief, chosen=winner["image"],
                                  rejected=loser["image"], chosen_id=winner["candidate"],
                                  rejected_id=loser["candidate"], chosen_tier=winner["tier"],
                                  rejected_tier=loser["tier"]))
            for pair in pairs:
                pair["weight"] = 1 / len(pairs)
            all_pairs[split].extend(pairs)
        for split in ("train", "development"):
            pairs, reviews = all_pairs[split], all_reviews[split]
            write_jsonl(package / f"{split}.jsonl", pairs)
            write_jsonl(package / f"{split}.reviews.jsonl", reviews)
            summaries[split] = dict(briefs=len(reviews), pairs=len(pairs),
                                    briefs_with_pairs=len({p["brief_id"] for p in pairs}),
                                    exclusions=dict(exclusions[split]))
        manifest = dict(source_examples_sha256=digest, reserved_test_briefs=config["reserved_test_briefs"],
                        tiers_low_to_high=list(TIERS), splits=summaries,
                        shared_image_hashes_excluded_from_train_pairs=sorted(overlap),
                        unique_images=len(hashes["train"] | hashes["development"]))
        (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        package.rename(output)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Frozen keep/pass judge checkpoint directory")
    parser.add_argument("output", type=Path, help="New self-contained dataset directory")
    args = parser.parse_args()
    print(json.dumps(export(args.run, args.output), indent=2))
