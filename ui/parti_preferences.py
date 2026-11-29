"""Serve a local, blind pairwise review of the Parti SFT drawings."""

import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
import json
from pathlib import Path
import sqlite3
from urllib.parse import urlsplit


UI_DIR = Path(__file__).resolve().parent
ROOT = UI_DIR.parent
SOURCE = ROOT / "datasets/parti-sft-artcanvas-full-2026-11-07/training-input-unreviewed.jsonl"
OUTPUT = ROOT / "datasets/parti-sft-manual-preferences"
CHOICES = ("a", "b", "tie")
STATIC_FILES = {
    "/": ("parti_preferences.html", "text/html; charset=utf-8"),
    "/parti-preferences.js": ("parti_preferences.js", "text/javascript; charset=utf-8"),
    "/parti-preferences.css": ("parti_preferences.css", "text/css; charset=utf-8"),
}


@dataclass(frozen=True)
class Pair:
    spec: dict
    artworks: dict
    decision_key: str

    def preference(self, choice):
        return {
            **self.spec,
            "status": "ranked",
            "chosen": self.artworks[choice],
            "rejected": self.artworks["b" if choice == "a" else "a"],
        }


def read_pairs(source):
    groups = defaultdict(list)
    dataset = source.parent
    with source.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            row = json.loads(line)
            spec = row["spec"]
            context = row["miniTrajectory"]["messages"][:2]
            artifacts = {
                name: str((dataset / row["artifacts"][name]).relative_to(ROOT))
                for name in ("image", "trajectory", "source")
            }
            artwork = {
                **artifacts,
                "id": row["id"],
                "candidate": row["candidate"],
                "image_sha256": row["imageHash"],
                "pixel_sha256": row["pixelHash"],
                "trajectory_hash": row["miniTrajectoryHash"],
                "source_hash": row["sourceHash"],
                "dataset_line": line_number,
            }
            groups[spec["id"]].append((spec, context, artwork))

    pairs = {}
    for prompt_id, rows in groups.items():
        if len(rows) == 1:
            continue
        rows.sort(key=lambda row: row[2]["candidate"])
        if [row[2]["candidate"] for row in rows] != [0, 1]:
            raise ValueError(f"Expected candidates 0 and 1 for {prompt_id}")
        (spec, context, first), (other_spec, other_context, second) = rows
        if (
            (spec, context) != (other_spec, other_context)
            or [message["role"] for message in context] != ["system", "user"]
        ):
            raise ValueError(f"Mismatched generation context for {prompt_id}")
        if not (first["pixel_sha256"] and second["pixel_sha256"]):
            raise ValueError(f"Missing pixel hash for {prompt_id}")
        if first["pixel_sha256"] == second["pixel_sha256"]:
            continue
        for artwork in (first, second):
            image = ROOT / artwork["image"]
            if image.suffix.lower() != ".png" or not image.is_file():
                raise ValueError(f"Missing PNG for {artwork['id']}: {image}")
        order = hashlib.sha256(prompt_id.encode()).digest()[0] % 2
        artworks = dict(zip(("a", "b"), (second, first) if order else (first, second)))
        # Bind saved choices to the exact artwork on each side.
        identity = [
            spec,
            [(artwork["id"], artwork["pixel_sha256"], artwork["trajectory_hash"])
             for artwork in artworks.values()],
        ]
        decision_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        pairs[prompt_id] = Pair(spec, artworks, decision_key)
    return pairs


def read_tied_pairs(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    excluded = set(manifest["shared_image_hashes_excluded_from_train_pairs"])
    pairs = {}
    for split in ("train", "development"):
        reviews = dataset / f"{split}.reviews.jsonl"
        for line in reviews.read_text().splitlines():
            review = json.loads(line)
            tiers = defaultdict(dict)
            for candidate in review["candidates"]:
                image = (dataset / candidate["image"]).resolve()
                if not image.is_relative_to(dataset / "images") or not image.is_file():
                    raise ValueError(f"Invalid render for {review['brief_id']}")
                if split == "train" and image.stem in excluded:
                    continue
                tiers[candidate["tier"]].setdefault(image, candidate)
            for tier, unique in tiers.items():
                for first, second in combinations(sorted(unique), 2):
                    identity = [split, review["brief_id"], tier, first.stem, second.stem]
                    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                    order = (first, second) if int(key[0], 16) % 2 else (second, first)
                    artworks = {
                        side: {**unique[path], "image": str(path.relative_to(ROOT))}
                        for side, path in zip(("a", "b"), order)
                    }
                    spec = {"brief_id": review["brief_id"], "prompt": review["prompt"],
                            "split": split, "tier": tier}
                    pairs[key] = Pair(spec, artworks, key)
    return pairs


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, port, pairs, output, title=None):
        self.pairs = pairs
        self.title = title
        self.database = output / "decisions.sqlite3"
        super().__init__(("127.0.0.1", port), ReviewHandler)
        try:
            output.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.database)) as connection, connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS decisions ("
                    "pair_key TEXT PRIMARY KEY, decision TEXT NOT NULL "
                    "CHECK (decision IN ('a', 'b', 'tie')))"
                )
        except BaseException:
            self.server_close()
            raise

    def decisions(self):
        with closing(sqlite3.connect(self.database)) as connection:
            return dict(connection.execute("SELECT pair_key, decision FROM decisions"))

    def save_decision(self, pair, choice):
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "INSERT INTO decisions (pair_key, decision) VALUES (?, ?) "
                "ON CONFLICT(pair_key) DO UPDATE SET decision = excluded.decision",
                (pair.decision_key, choice),
            )


class ReviewHandler(BaseHTTPRequestHandler):
    def respond(self, body, content_type, status=200, *, download=False):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="preferences.jsonl"')
        self.end_headers()
        self.wfile.write(body)

    def respond_json(self, data, status=200):
        self.respond(json.dumps(data, ensure_ascii=False).encode(), "application/json", status)

    def same_origin(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self.respond_json({"error": "Invalid host"}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{host}":
            self.respond_json({"error": "Invalid origin"}, 403)
            return False
        return True

    def do_GET(self):
        if not self.same_origin():
            return
        path = urlsplit(self.path).path
        if path in STATIC_FILES:
            filename, content_type = STATIC_FILES[path]
            self.respond((UI_DIR / filename).read_bytes(), content_type)
            return
        if path == "/api/pairs":
            decisions = self.server.decisions()
            packet = {"pairs": [
                {"id": prompt_id, "prompt": pair.spec["prompt"],
                 "decision": decisions.get(pair.decision_key)}
                for prompt_id, pair in self.server.pairs.items()
            ]}
            if self.server.title:
                packet["title"] = self.server.title
            self.respond_json(packet)
            return
        if path == "/preferences.jsonl":
            decisions = self.server.decisions()
            rows = []
            for pair in self.server.pairs.values():
                choice = decisions.get(pair.decision_key)
                if choice in ("a", "b"):
                    rows.append(json.dumps(pair.preference(choice), ensure_ascii=False) + "\n")
            self.respond("".join(rows).encode(), "application/x-ndjson", download=True)
            return
        parts = path.split("/")
        if len(parts) == 6 and parts[1:3] == ["api", "pairs"] and parts[4] == "image":
            pair = self.server.pairs.get(parts[3])
            if pair and parts[5] in pair.artworks:
                artwork = pair.artworks[parts[5]]
                try:
                    image = (ROOT / artwork["image"]).read_bytes()
                except FileNotFoundError:
                    self.respond_json({"error": "Artwork file is missing"}, 404)
                    return
                self.respond(image, "image/png")
                return
        self.respond_json({"error": "Not found"}, 404)

    def do_POST(self):
        if not self.same_origin():
            return
        if urlsplit(self.path).path != "/api/decision":
            self.respond_json({"error": "Not found"}, 404)
            return
        if self.headers.get_content_type() != "application/json":
            self.respond_json({"error": "Expected application/json"}, 415)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Invalid request length")
            body = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError):
            self.respond_json({"error": "Invalid JSON request"}, 400)
            return
        if not isinstance(body, dict) or not isinstance(body.get("id"), str) or body.get("choice") not in CHOICES:
            self.respond_json({"error": "Expected a pair ID and an a, b, or tie decision"}, 400)
            return
        pair = self.server.pairs.get(body["id"])
        if pair is None:
            self.respond_json({"error": "Pair not found"}, 404)
            return
        choice = body["choice"]
        try:
            self.server.save_decision(pair, choice)
        except sqlite3.Error as error:
            self.log_error("Could not save decision: %s", error)
            self.respond_json({"error": "Could not save decision"}, 500)
            return
        self.respond_json({"decision": choice})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4174)
    parser.add_argument("--ordered-dataset", type=Path, help="Review ties in an ordered print dataset")
    parser.add_argument("--output", type=Path, help="Directory for saved decisions")
    args = parser.parse_args()
    if args.ordered_dataset:
        dataset = args.ordered_dataset.resolve()
        pairs = read_tied_pairs(dataset)
        output = args.output or dataset / "tie-review"
        title = "Geometric print tie-breaks"
    else:
        pairs = read_pairs(SOURCE)
        output = args.output or OUTPUT
        title = None
    with ReviewServer(args.port, pairs, output, title) as server:
        print(f"Review {len(pairs)} pairs at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
