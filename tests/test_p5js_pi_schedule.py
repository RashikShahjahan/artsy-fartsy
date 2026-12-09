from argparse import Namespace
import json

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.p5js_pi_schedule import POLICY_MODEL, create_schedule, digest, publish


def fixture(tmp_path):
    candidates = tmp_path / "candidates.jsonl"
    held_out = tmp_path / "development.jsonl"
    held_out.write_text(json.dumps({"id": "development-1", "prompt": "A reserved prompt"}) + "\n")
    run = tmp_path / "screening"
    (run / "episodes").mkdir(parents=True)
    rows = [
        {"id": f"brief-{i}", "prompt": f"Candidate prompt {i}",
         "visual_family": f"family-{i // 10}", "prompt_mode": "visual"}
        for i in range(20)
    ]
    candidates.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (run / "manifest.json").write_text(json.dumps({
        "prompts_sha256": digest(candidates.read_bytes()), "groups": len(rows), "group_size": 4,
        "parent": {}, "model": POLICY_MODEL, "mode": "interactive", "seed": 100,
        "reward": "final-visible-adherence-v1",
    }))
    (run / "summary.json").write_text(json.dumps({"mode": "interactive", "groups": len(rows), "episodes": 80}))
    for index, row in enumerate(rows):
        draws = [(1, "rendered"), (3, "rendered"), (None, "blank"), (None, "invalid_submission")]
        if index > 3:
            draws[1] = (2, "rendered")
        if index == 4:
            draws[1] = (None, "invalid_submission")
        for draw, (score, status) in enumerate(draws):
            ident = f"g{index:05d}-d{draw:03d}"
            (run / "episodes" / f"{ident}.json").write_text(json.dumps({
                "id": ident, "brief_id": row["id"], "seed": 100 + index,
                "sampling_seed": 100 + index * 4 + draw, "status": status,
                "visible_adherence": score, "mode": "interactive",
            }))
    return Namespace(candidates=candidates, held_out=[held_out], screening_run=run,
                     output_dir=tmp_path / "out", rounds=2, groups=5, selection_seed=8, training_seed=200)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        tmp_dir = self.enterContext(TemporaryDirectory())
        self.schedule = fixture(Path(tmp_dir))

    def test_builds_balanced_disjoint_rounds_and_audits_priority_shortfall(self):
        schedule = self.schedule
        manifest, files = create_schedule(schedule)
        assert create_schedule(schedule) == (manifest, files)
        assert manifest["arms"] == {"A": "random", "B": "random", "C": "enriched"}
        assert {item["id"] for item in manifest["candidates"] if item["flagged"]} == {
            f"brief-{i}" for i in range(4)
        }
        assert [row["seed"] for row in manifest["rounds"]] == [200, 220]
        for arm in ("random", "enriched"):
            seen = set()
            for round_ in manifest["rounds"]:
                entry = round_["schedules"][arm]
                encoded = files[entry["path"]]
                assert entry["sha256"] == digest(encoded.encode())
                rows = [json.loads(line) for line in encoded.splitlines()]
                counts = sorted(sum(row["visual_family"] == family for row in rows)
                                for family in ("family-0", "family-1"))
                assert counts == [2, 3]
                assert len(rows) == 5
                assert all(row["id"] not in seen for row in rows)
                seen.update(row["id"] for row in rows)
            assert len(seen) == 10
        missing_priority = [stratum for row in manifest["rounds"] for stratum in row["strata"]
                            if stratum["visual_family"] == "family-1"]
        assert sum(stratum["priority_shortfall"] for stratum in missing_priority) == 2

        publish(schedule.output_dir, manifest, files)
        publish(schedule.output_dir, manifest, files)
        path = schedule.output_dir / "random/round-001.jsonl"
        path.write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "Schedule file differs"):
            publish(schedule.output_dir, manifest, files)



    def test_rejects_incompatible_inputs(self):
        changes = {
            "seeds": "overlap screening",
            "missing_draw": "Missing screening episode",
            "sampling_seed": "mismatched sampling seed",
            "nonrender_score": "adherence without a nonuniform render",
            "updated_run": "collected with --no-update",
            "other_mode": "differs on mode",
            "prompt_hash": "differs on prompts_sha256",
            "held_out": "overlaps held-out",
            "balance": "distinct candidates",
        }
        for change, message in changes.items():
            with self.subTest(change=change), TemporaryDirectory() as directory:
                schedule = fixture(Path(directory))
                self.change_input(schedule, change)
                with self.assertRaisesRegex(ValueError, message):
                    create_schedule(schedule)

    @staticmethod
    def change_input(schedule, change):
        episode = schedule.screening_run / "episodes/g00000-d003.json"
        manifest = schedule.screening_run / "manifest.json"
        if change == "seeds":
            schedule.training_seed = 175
        elif change == "missing_draw":
            episode.unlink()
        elif change == "sampling_seed":
            episode.write_text(json.dumps({**json.loads(episode.read_text()), "sampling_seed": 100}))
        elif change == "nonrender_score":
            episode.write_text(json.dumps({**json.loads(episode.read_text()), "visible_adherence": 4}))
        elif change == "updated_run":
            (schedule.screening_run / "optimizer-settings.json").write_text("{}")
        elif change == "other_mode":
            manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "mode": "one-write"}))
        elif change == "prompt_hash":
            schedule.candidates.write_bytes(schedule.candidates.read_bytes().replace(b"Candidate", b"Revised"))
        elif change == "held_out":
            schedule.held_out[0].write_text(json.dumps({"id": "another-id", "prompt": " candidate  PROMPT 0 "}))
        elif change == "balance":
            schedule.groups = 21
