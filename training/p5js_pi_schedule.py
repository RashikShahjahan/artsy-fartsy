"""Freeze paired random and enriched Pi prompt schedules from base screening."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from training.p5js_grpo import BENCHMARK, POLICY_MODEL, load_prompts
from training.run_store import atomic_json, atomic_text, run_lock


DRAWS = 4
MAX_SEED = 2**31 - 1


def digest(data):
    return sha256(data).hexdigest()


def object_json(data, label):
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {label}")
    return value


def normalized(brief):
    return " ".join(brief.split()).casefold()


def load_candidates(data, held_out):
    rows = [object_json(line, "candidate pool") for line in data.splitlines()]
    if not rows:
        raise ValueError("The candidate pool is empty")
    for row in rows:
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ("id", "prompt", "visual_family", "prompt_mode")):
            raise ValueError("Candidates require an ID, prompt, visual_family, and prompt_mode")
    load_prompts(data, len(rows))
    for path, split in held_out.items():
        reserved = [object_json(line, path) for line in split.splitlines()]
        if not reserved or any(not isinstance(row.get("id"), str) or not row["id"].strip()
                               or not isinstance(row.get("prompt"), str) or not row["prompt"].strip()
                               for row in reserved):
            raise ValueError(f"Expected nonempty held-out IDs and prompts in {path}")
        ids = {row["id"] for row in reserved}
        briefs = {normalized(row["prompt"]) for row in reserved}
        for row in rows:
            if row["id"] in ids or normalized(row["prompt"]) in briefs:
                raise ValueError(f"Candidate {row['id']} overlaps held-out file {path}")
    return rows


def seed_range(first, count):
    if type(first) is not int or not 0 <= first <= MAX_SEED - count + 1:
        raise ValueError("Sampling seeds must fit in 31 bits")
    return range(first, first + count)


def screening_results(run, data, rows):
    manifest_bytes = (run / "manifest.json").read_bytes()
    manifest = object_json(manifest_bytes, "screening manifest")
    required = {
        "prompts_sha256": digest(data), "groups": len(rows), "group_size": DRAWS,
        "parent": {}, "model": POLICY_MODEL, "mode": "interactive",
        "reward": "final-visible-adherence-v1",
    }
    for key, value in required.items():
        if manifest.get(key) != value:
            raise ValueError(f"Screening manifest differs on {key}")
    count = len(rows) * DRAWS
    seeds = seed_range(manifest.get("seed"), count)
    if any((run / name).exists() for name in ("optimizer-settings.json", "update.json", "final.json")):
        raise ValueError("Expected a screening run collected with --no-update")
    summary = object_json((run / "summary.json").read_bytes(), "screening summary")
    if (summary.get("mode"), summary.get("groups"), summary.get("episodes")) != ("interactive", len(rows), count):
        raise ValueError("Screening summary does not cover all candidate draws")
    episodes = run / "episodes"
    actual = {path.stem for path in episodes.glob("*.json")}
    scores = {}
    records = sha256()
    for index, row in enumerate(rows):
        draws = []
        for draw in range(DRAWS):
            ident = f"g{index:05d}-d{draw:03d}"
            if ident not in actual:
                raise ValueError(f"Missing screening episode {ident}")
            actual.remove(ident)
            raw = (episodes / f"{ident}.json").read_bytes()
            record = object_json(raw, ident)
            if (record.get("id"), record.get("brief_id"), record.get("seed")) != (
                ident, row["id"], seeds.start + index
            ):
                raise ValueError(f"Screening episode {ident} disagrees with candidate or render seed")
            expected_sampling = seeds.start + index * DRAWS + draw
            if record.get("sampling_seed") != expected_sampling:
                raise ValueError(f"Screening episode {ident} has a mismatched sampling seed")
            if record.get("mode") != "interactive":
                raise ValueError(f"Screening episode {ident} has a mismatched rollout mode")
            adherence = record.get("visible_adherence")
            status = record.get("status")
            if not isinstance(status, str) or not status or "visible_adherence" not in record:
                raise ValueError(f"Screening episode {ident} is missing render status or visible adherence")
            if status == "rendered":
                if type(adherence) is not int or not 0 <= adherence <= 4:
                    raise ValueError(f"Screening episode {ident} needs visible adherence on the 0–4 scale")
            elif adherence is not None:
                raise ValueError(f"Screening episode {ident} has adherence without a nonuniform render")
            draws.append({"status": status, "visible_adherence": adherence})
            records.update(sha256(raw).digest())
        scores[row["id"]] = draws
    if actual:
        raise ValueError(f"Unexpected screening episodes: {', '.join(sorted(actual)[:5])}")
    return scores, seeds, {
        "manifest_sha256": digest(manifest_bytes), "episodes_sha256": records.hexdigest(),
        "sampling_seed_start": seeds.start, "sampling_seed_end": seeds.stop - 1,
        "episodes": count, "summary": summary,
    }


def is_flagged(draws):
    scores = [draw["visible_adherence"] for draw in draws if draw["status"] == "rendered"]
    return len(scores) >= 2 and max(scores) - min(scores) >= 2


def grouped_schedules(rows, flagged, rounds, groups, seed):
    strata = defaultdict(list)
    for row in rows:
        strata[row["visual_family"], row["prompt_mode"]].append(row["id"])
    rng = Random(seed)
    order = sorted(strata)
    rng.shuffle(order)
    width = len(order)
    base, remainder = divmod(groups, width)
    quotas = []
    totals = Counter()
    for index in range(rounds):
        extra = {(index * remainder + offset) % width for offset in range(remainder)}
        counts = {key: base + (position in extra) for position, key in enumerate(order)}
        quotas.append(counts)
        totals.update(counts)
    for key, ids in strata.items():
        if len(ids) < totals[key]:
            raise ValueError(f"Stratum {key} needs {totals[key]} distinct candidates and has {len(ids)}")

    random_pool = {key: sorted(ids) for key, ids in strata.items()}
    enriched_pool = {key: sorted(ids) for key, ids in strata.items()}
    for ids in random_pool.values():
        rng.shuffle(ids)
    used = Counter()
    for counts in quotas:
        random_ids, enriched_ids, audit = [], [], []
        for key, count in counts.items():
            control = random_pool[key][:count]
            del random_pool[key][:count]
            available = enriched_pool[key]
            # Alternate the rounding of odd quotas within each stratum.
            target = (used[key] + count) // 2 - used[key] // 2
            used[key] += count
            eligible = [ident for ident in available if ident in flagged]
            priority = rng.sample(eligible, min(target, len(eligible)))
            remaining = sorted(set(available) - set(priority))
            selected = priority + rng.sample(remaining, count - len(priority))
            enriched_pool[key] = sorted(set(remaining) - set(selected))
            random_ids.extend(control)
            enriched_ids.extend(selected)
            audit.append({
                "visual_family": key[0], "prompt_mode": key[1], "groups": count,
                "priority_target": target, "priority_selected": priority,
                "priority_shortfall": target - len(priority),
                "random_flagged": sum(ident in flagged for ident in control),
                "enriched_flagged": sum(ident in flagged for ident in selected),
                "random_ids": control, "enriched_ids": selected,
            })
        rng.shuffle(random_ids)
        rng.shuffle(enriched_ids)
        yield random_ids, enriched_ids, audit


def create_schedule(args):
    if args.rounds < 1 or args.groups < 1 or args.selection_seed < 0:
        raise ValueError("Require positive round and group counts and a nonnegative selection seed")
    data = args.candidates.read_bytes()
    held_out = {str(path): path.read_bytes() for path in args.held_out}
    rows = load_candidates(data, held_out)
    scores, screening_seeds, screening = screening_results(args.screening_run, data, rows)
    training_seeds = seed_range(args.training_seed, args.rounds * args.groups * DRAWS)
    if max(training_seeds.start, screening_seeds.start) < min(training_seeds.stop, screening_seeds.stop):
        raise ValueError("Training seeds overlap screening seeds")
    flagged = {ident for ident, draws in scores.items() if is_flagged(draws)}
    by_id = {row["id"]: row for row in rows}
    manifest = {
        "version": 1, "selection_seed": args.selection_seed, "training_seed": args.training_seed,
        "groups_per_round": args.groups, "draws_per_group": DRAWS,
        "candidates_sha256": digest(data),
        "frozen_benchmark_sha256": digest(BENCHMARK.read_bytes()),
        "held_out": {path: digest(raw) for path, raw in held_out.items()},
        "screening": screening,
        "candidates": [{
            "id": row["id"], "visual_family": row["visual_family"], "prompt_mode": row["prompt_mode"],
            "flagged": row["id"] in flagged, "draws": scores[row["id"]],
        } for row in rows],
        "arms": {"A": "random", "B": "random", "C": "enriched"},
        "rounds": [],
    }
    files = {}
    selected_counts = Counter()
    schedules = grouped_schedules(rows, flagged, args.rounds, args.groups, args.selection_seed)
    for index, (control, enriched, audit) in enumerate(schedules):
        round_entry = {
            "round": index + 1, "seed": args.training_seed + index * args.groups * DRAWS,
            "strata": audit, "schedules": {},
        }
        manifest["rounds"].append(round_entry)
        for arm, ids in (("random", control), ("enriched", enriched)):
            path = f"{arm}/round-{index + 1:03d}.jsonl"
            contents = "".join(json.dumps(by_id[ident], ensure_ascii=False, sort_keys=True) + "\n" for ident in ids)
            files[path] = contents
            count = sum(ident in flagged for ident in ids)
            selected_counts[arm] += count
            round_entry["schedules"][arm] = {
                "path": path, "sha256": digest(contents.encode()), "flagged": count,
                "flagged_fraction": count / args.groups,
            }
    manifest["prevalence"] = {
        name: {"flagged": count, "total": total, "flagged_fraction": count / total}
        for name, count, total in (
            ("candidates", len(flagged), len(rows)),
            ("random", selected_counts["random"], args.rounds * args.groups),
            ("enriched", selected_counts["enriched"], args.rounds * args.groups),
        )
    }
    return manifest, files


def publish(output, manifest, files):
    with run_lock(output):
        path = output / "manifest.json"
        frozen = path.exists()
        if frozen and object_json(path.read_bytes(), path) != manifest:
            raise ValueError(f"A different schedule is already frozen at {path}")
        for name, contents in files.items():
            artifact = output / name
            if artifact.exists():
                if artifact.read_bytes() != contents.encode():
                    raise ValueError(f"Schedule file differs from the expected contents: {artifact}")
            elif frozen:
                raise ValueError(f"Frozen schedule file is missing: {artifact}")
        if not frozen:
            for name, contents in files.items():
                artifact = output / name
                artifact.parent.mkdir(exist_ok=True)
                atomic_text(artifact, contents)
            atomic_json(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--screening-run", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, action="append", required=True,
                        help="Reserved development or confirmation JSONL; repeat for all reserved splits")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection-seed", type=int, required=True)
    parser.add_argument("--training-seed", type=int, required=True, help="First training round seed shared by A, B, C")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--groups", type=int, default=128)
    args = parser.parse_args()
    try:
        manifest, files = create_schedule(args)
        publish(args.output_dir, manifest, files)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifest["prevalence"], indent=2))


if __name__ == "__main__":
    main()
