"""Private, single-reviewer calibration gallery. Serve only on the tailnet."""
import argparse
from collections import Counter
from itertools import combinations
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import sqlite3
from urllib.parse import urlsplit

from generate import BASE, HERE


def score(root, rows, votes):
    """Use first order for agreement. Reversed order is an independent stability check."""
    counts = Counter()
    for row in rows:
        judge, reversed_judge = [
            json.loads((root / f"{row['id']}.inkling-judge{i}.json").read_text())
            for i in range(2)]
        if any(j["model"] != BASE for j in (judge, reversed_judge)):
            raise ValueError("Wrong judge in frozen results")
        counts["all_briefs"] += 1
        if judge.get("status") == "unavailable":
            continue
        if reversed_judge.get("status") != "unavailable":
            counts["two_answers"] += 1
            counts["same_after_swap"] += int(judge["favorite"] == reversed_judge["favorite"])
        human = votes[row["id"]]
        actual, predicted = set(human["keep"]), set(judge["keep"])
        counts.update(briefs=1, human_keeps=len(actual), judge_keeps=len(predicted),
                      common=len(predicted & actual), identical=int(actual == predicted),
                      human_favorites=int(human["favorite"] is not None))
        if human["favorite"] is not None and judge["favorite"] is not None:
            counts["both_favorites"] += 1
            counts["same_favorite"] += int(judge["favorite"] == human["favorite"])
        for a, b in combinations(row["display"], 2):
            # Favorite > another keeper > an unkept print. Equal tiers are ties.
            def direction(vote):
                def tier(cid):
                    return int(cid in vote["keep"]) + int(cid == vote["favorite"])
                return (tier(a) > tier(b)) - (tier(a) < tier(b))
            human_choice, machine_choice = direction(human), direction(judge)
            if machine_choice:
                counts["judge_pairs"] += 1
                if machine_choice == human_choice:
                    counts["matching_pairs"] += 1
                if not human_choice:
                    counts["human_tie_pairs"] += 1
        if not actual:
            counts["human_none"] += 1
            counts["false_keep"] += int(bool(predicted))
    def rate(numerator, denominator):
        n, d = counts[numerator], counts[denominator]
        return f"{n}/{d} ({n/d:.0%})" if d else "No eligible cases"
    return {
        "Briefs with a usable primary judge answer": rate("briefs", "all_briefs"),
        "Judge picks you kept": rate("common", "judge_keeps"),
        "Your keepers found by judge": rate("common", "human_keeps"),
        "Judge pair preferences you shared": rate("matching_pairs", "judge_pairs"),
        "Judge pair preferences you marked equal": rate("human_tie_pairs", "judge_pairs"),
        "Exact favorite when both chose one": rate("same_favorite", "both_favorites"),
        "Judge chose a favorite when you did": rate("both_favorites", "human_favorites"),
        "Identical keeper sets": rate("identical", "briefs"),
        "Judge picked something when you kept none": rate("false_keep", "human_none"),
        "Judge favorite stable after order reversal (includes both abstaining)":rate("same_after_swap","two_answers"),
    }


def serve(root, host, port):
    rows = json.loads((root/"manifest.json").read_text())
    collection = all("source_sha256" in row for row in rows)
    indexed = {r["id"]:r for r in rows}
    images = {cid for r in rows for cid in r["display"]}
    secret_file = root/"review-token"
    if not secret_file.exists():
        secret_file.write_text(secrets.token_urlsafe(24))
        secret_file.chmod(0o600)
    prefix = "/"+secret_file.read_text().strip()+"/"
    db_path = root/"votes.sqlite"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS votes (id TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS lock (id INTEGER PRIMARY KEY CHECK (id=1))")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def reply(self, status, value, mime="application/json"):
            data = json.dumps(value).encode() if mime=="application/json" else value
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("X-Content-Type-Options","nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if not path.startswith(prefix):
                return self.reply(404,{})
            route = path[len(prefix):]
            if route == "":
                return self.reply(200,(HERE/"review.html").read_bytes(),"text/html; charset=utf-8")
            if route.startswith("image/") and route[6:] in images:
                png = root/route[6:]/"render.png"
                if png.exists():
                    return self.reply(200,png.read_bytes(),"image/png")
            if route == "state":
                with sqlite3.connect(db_path) as db:
                    votes = {k:json.loads(v) for k,v in db.execute("SELECT id,value FROM votes")}
                    locked = bool(db.execute("SELECT 1 FROM lock").fetchone())
                public = [dict(id=r["id"], brief=r["brief"], images=r["display"]) for r in rows
                          if all((root/i/"render.png").exists() for i in r["display"])]
                report = None
                if locked and not collection and all((root/f"{r['id']}.inkling-judge{i}.json").exists() for r in rows for i in range(2)):
                    report = {split:score(root,[r for r in rows if r["split"]==split],votes)
                              for split in ("heldout","calibration")}
                return self.reply(200,dict(rows=public,total=len(rows),votes=votes,locked=locked,
                                           report=report,collection=collection))
            self.reply(404,{})

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in (prefix+"vote",prefix+"finish"):
                return self.reply(404,{})
            if self.headers.get("Content-Type") != "application/json":
                return self.reply(415,{})
            try:
                size = int(self.headers.get("Content-Length",0))
                if not 0 < size <= 2048:
                    raise ValueError
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError
            except (ValueError, TypeError):
                return self.reply(400,{})
            with sqlite3.connect(db_path) as db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM lock").fetchone():
                    return self.reply(409,{"error":"Review already locked."})
                if path.endswith("/finish"):
                    if db.execute("SELECT COUNT(*) FROM votes").fetchone()[0] != len(rows):
                        return self.reply(400,{"error":"Review all briefs before locking."})
                    db.execute("INSERT INTO lock VALUES (1)")
                else:
                    key, keep, fav = body.get("id"), body.get("keep"), body.get("favorite")
                    row = indexed.get(key) if isinstance(key,str) else None
                    if (row is None or not isinstance(keep,list) or any(i not in row["display"] for i in keep)
                        or len(set(keep))!=len(keep) or (fav is not None and fav not in keep)
                        or not all((root/i/"render.png").exists() for i in row["display"])):
                        return self.reply(400,{"error":"Invalid picks."})
                    db.execute("INSERT OR REPLACE INTO votes VALUES (?,?)",
                               (key,json.dumps(dict(keep=keep,favorite=fav))))
            self.reply(200,{"saved":True})

    ThreadingHTTPServer((host,port),Handler).serve_forever()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--bind",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8769)
    args=parser.parse_args()
    serve(args.directory,args.bind,args.port)
