"""Serve a single-reviewer blind comparison on a private tailnet."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
from urllib.parse import urlsplit


VOTES = ("A", "B", "Tie")
MODELS = ("base", "sft")
ID = re.compile(r"[a-zA-Z0-9_-]+")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def blind_png(path):
    """Keep only PNG chunks needed for display and color rendering."""
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"Invalid PNG: {path}")
    keep = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"sRGB", b"gAMA", b"cHRM", b"iCCP"}
    chunks = [PNG_SIGNATURE]
    offset = len(PNG_SIGNATURE)
    while offset + 12 <= len(data):
        length = int.from_bytes(data[offset:offset + 4], "big")
        kind = data[offset + 4:offset + 8]
        end = offset + length + 12
        if end > len(data):
            break
        if kind in keep:
            chunks.append(data[offset:end])
        if kind == b"IEND":
            return b"".join(chunks)
        offset = end
    raise ValueError(f"Incomplete PNG: {path}")


def load_gallery(root):
    rows = read_json(root / "manifest.json")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must be a nonempty list of brief rows.")
    seen_rows = set()
    used_candidates = set()
    gallery = []
    for row in rows:
        row_id, brief, display, models = (row[key] for key in ("id", "brief", "display", "models"))
        if not isinstance(row_id, str) or not row_id or row_id in seen_rows:
            raise ValueError("Brief IDs must be unique nonempty strings.")
        if not isinstance(brief, str) or not brief.strip():
            raise ValueError(f"Missing brief text for {row_id}.")
        if (not isinstance(display, list) or len(display) != 2
            or any(not isinstance(cid, str) or not ID.fullmatch(cid) for cid in display)
            or len(set(display)) != 2 or used_candidates.intersection(display)):
            raise ValueError(f"Expected two unique candidate IDs for {row_id}.")
        if (not isinstance(models, dict) or set(models) != set(display)
            or sorted(models.values()) != list(MODELS)):
            raise ValueError(f"Expected one base and one SFT candidate for {row_id}.")
        seen_rows.add(row_id)
        used_candidates.update(display)
        images = []
        for cid in display:
            folder = root / cid
            result_path = folder / "result.json"
            if result_path.is_file():
                status = read_json(result_path).get("status")
                if not isinstance(status, str) or not status:
                    raise ValueError(f"Missing render status for {cid}.")
                if status != "rendered":
                    images.append(None)
                    continue
            images.append(blind_png(folder / "render.png"))
        gallery.append({
            "id": row_id, "brief": brief, "display": display,
            "models": [models[cid] for cid in display], "images": images,
        })
    return gallery


def gallery_digest(gallery):
    frozen = [
        {**row, "images": [hashlib.sha256(png).hexdigest() if png else None for png in row["images"]]}
        for row in gallery
    ]
    return hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()


def initialize(db_path, gallery):
    digest = gallery_digest(gallery)
    with sqlite3.connect(db_path) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS gallery (id INTEGER PRIMARY KEY, digest TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS votes (row_number INTEGER PRIMARY KEY, choice TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS review_lock (id INTEGER PRIMARY KEY)")
        db.execute("INSERT OR IGNORE INTO gallery VALUES (1, ?)", (digest,))
        if db.execute("SELECT digest FROM gallery WHERE id = 1").fetchone()[0] != digest:
            raise ValueError("The briefs, candidate assignments, or renders changed since the ballot was created.")


def report(gallery, votes):
    wins = dict.fromkeys(MODELS, 0)
    failures = dict.fromkeys(MODELS, 0)
    ties = 0
    unavailable = 0
    for number, row in enumerate(gallery, 1):
        for model, png in zip(row["models"], row["images"]):
            if png is None:
                failures[model] += 1
        if None in row["images"]:
            unavailable += 1
        elif votes[number] == "Tie":
            ties += 1
        else:
            wins[row["models"][VOTES.index(votes[number])]] += 1
    return {"wins": wins, "ties": ties, "failures": failures, "unavailable": unavailable}


def review_token(root, provided):
    path = root / "artist-keeper-review-token"
    if provided is not None:
        if not ID.fullmatch(provided) or len(provided) < 24:
            raise ValueError("Use a token of at least 24 URL-safe characters.")
        return provided
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return review_token(root, path.read_text(encoding="ascii").strip())
    with os.fdopen(fd, "w") as output:
        token = secrets.token_urlsafe(24)
        output.write(token + "\n")
    return token


def make_handler(gallery, db_path, token):
    eligible = {n for n, row in enumerate(gallery, 1) if None not in row["images"]}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def route(self):
            path = urlsplit(self.path).path
            prefix, _, route = path[1:].partition("/")
            if not secrets.compare_digest(prefix.encode(), token.encode()):
                return None
            return route if "/" in path[1:] else None

        def reply(self, status, value, mime="application/json"):
            body = json.dumps(value).encode() if mime == "application/json" else value
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; img-src 'self'; connect-src 'self'; "
                             "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = self.route()
            if route == "":
                return self.reply(200, HTML.encode(), "text/html; charset=utf-8")
            if route == "state":
                with sqlite3.connect(db_path) as db:
                    db.execute("BEGIN")
                    locked = bool(db.execute("SELECT 1 FROM review_lock").fetchone())
                    votes = dict(db.execute("SELECT row_number, choice FROM votes"))
                public = []
                for number, row in enumerate(gallery, 1):
                    item = {"number": number, "brief": row["brief"],
                            "images": [f"image/{number}/{side}" if png is not None else None
                                       for side, png in zip(VOTES, row["images"])]}
                    if locked:
                        item["models"] = row["models"]
                    public.append(item)
                state = {"rows": public, "votes": votes, "locked": locked, "eligible": len(eligible)}
                if locked:
                    state["report"] = report(gallery, votes)
                return self.reply(200, state)
            match = re.fullmatch(r"image/([1-9][0-9]{0,8})/([AB])", route or "")
            if match and (number := int(match[1])) <= len(gallery):
                png = gallery[number - 1]["images"][VOTES.index(match[2])]
                if png is not None:
                    return self.reply(200, png, "image/png")
            self.reply(404, {})

        def do_POST(self):
            route = self.route()
            if route not in ("vote", "finish"):
                return self.reply(404, {})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "Expected JSON."})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 2048:
                    raise ValueError
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError
            except (ValueError, TypeError):
                return self.reply(400, {"error": "Invalid request."})
            with sqlite3.connect(db_path) as db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT 1 FROM review_lock").fetchone():
                    return self.reply(409, {"error": "This review is locked."})
                if route == "finish":
                    if set(dict(db.execute("SELECT row_number, choice FROM votes"))) != eligible:
                        return self.reply(400, {"error": "Vote on every available pair before locking."})
                    db.execute("INSERT INTO review_lock VALUES (1)")
                else:
                    number, choice = payload.get("number"), payload.get("choice")
                    if type(number) is not int or number not in eligible or choice not in VOTES:
                        return self.reply(400, {"error": "Invalid vote."})
                    db.execute("INSERT OR REPLACE INTO votes VALUES (?, ?)", (number, choice))
            self.reply(200, {"saved": True})

    return Handler


HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inkling print review</title>
<style>
:root{font-family:system-ui,sans-serif;color:#292620;background:#f7f4ee;color-scheme:light}
*{box-sizing:border-box}
body{max-width:1392px;margin:auto;padding:2.4rem clamp(1rem,4vw,4rem) 4rem}
h1,h2,p,figure{margin:0}
h1{font:clamp(2.2rem,5vw,4.3rem)/1 Georgia,serif;letter-spacing:-.045em}
h2{font:clamp(1.25rem,2vw,1.8rem)/1.4 Georgia,serif}
header{display:flex;justify-content:space-between;gap:1rem;align-items:end;padding-bottom:1.35rem;border-bottom:1px solid #cbc3b6;flex-wrap:wrap}
header p{color:#625a50;margin-top:.65rem}
#brief{white-space:pre-wrap;margin:.7rem 0 1.2rem;overflow-wrap:anywhere}
nav,.controls{display:flex;gap:.65rem;align-items:center;flex-wrap:wrap}
nav{margin:1.2rem 0}
button,select{color:inherit;background:#fffdf8;border:1px solid #bfb5a5;border-radius:.35rem;padding:.55rem .75rem;font:inherit}
button:not(:disabled),select{cursor:pointer}
button:disabled{opacity:.48}
button:focus-visible,select:focus-visible{outline:2px solid #8c492c;outline-offset:3px}
button[aria-pressed=true],#finish:not(:disabled){background:#34291f;color:#fffdf8;border-color:#34291f}
#pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:clamp(.7rem,2.5vw,1.9rem)}
figure{border:1px solid #ded6c7;background:#fffdf8;border-radius:.4rem;overflow:hidden}
figcaption{display:flex;justify-content:space-between;align-items:center;gap:.5rem;padding:.7rem .85rem;border-bottom:1px solid #ded6c7}
.art{aspect-ratio:1;display:grid;place-items:center;background:#eeebe4;text-align:center;color:#625a50}
.art img{width:100%;height:100%;object-fit:contain;min-width:0;min-height:0}
.controls{margin-top:1.1rem}
#review-note,#message{margin-top:.85rem;color:#625a50;min-height:1.25em}
#message{color:#87351a}
#report{margin-top:1.2rem;border:1px solid #cbc3b6;background:#fffdf8;border-radius:.4rem;padding:1rem}
#report p{margin-top:.35rem}
[hidden]{display:none !important}
@media(max-width:520px){body{padding-top:1.4rem}figcaption{padding:.5rem;font-size:.9rem}}
</style>
</head>
<body>
<header>
  <div>
    <h1>Inkling print review</h1>
    <p id="subtitle">Choose the print you would rather keep.</p>
  </div>
  <div class="controls">
    <span id="progress" aria-live="polite"></span>
    <button id="finish" disabled>Lock and reveal</button>
  </div>
</header>
<section id="report" hidden aria-label="Review results">
  <h2>Review results</h2>
  <p id="wins"></p>
  <p id="failures"></p>
</section>
<main id="review" hidden>
  <nav aria-label="Browse briefs">
    <button id="prev" aria-label="Previous brief">←</button>
    <select id="brief-picker" aria-label="Jump to brief"></select>
    <button id="next" aria-label="Next brief">→</button>
  </nav>
  <h2 id="brief"></h2>
  <div id="pair"></div>
  <div class="controls" id="choices" aria-label="Vote">
    <button data-choice="A" aria-pressed="false">Keep A</button>
    <button data-choice="B" aria-pressed="false">Keep B</button>
    <button data-choice="Tie" aria-pressed="false">Tie</button>
  </div>
  <p id="review-note" aria-live="polite"></p>
</main>
<p id="message" role="status"></p>
<script>
const el = id => document.getElementById(id);
const buttons = [...el('choices').querySelectorAll('button')];
const modelLabel = model => ({base: 'Base Inkling', sft: 'SFT Inkling'})[model];
let state, index = 0, pending = false;

async function api(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'Could not reach the review server.');
  return payload;
}

function render() {
  const row = state.rows[index];
  const picked = state.votes[row.number];
  const voted = Object.keys(state.votes).length;
  const available = row.images.every(Boolean);
  el('review').hidden = false;
  el('progress').textContent = `${voted} of ${state.eligible} pairs voted`;
  el('finish').hidden = state.locked;
  el('finish').disabled = pending || voted !== state.eligible;
  el('prev').disabled = index === 0;
  el('next').disabled = index === state.rows.length - 1;
  const picker = el('brief-picker');
  picker.replaceChildren(...state.rows.map((item, i) => {
    const option = document.createElement('option');
    const status = !item.images.every(Boolean) ? ' · unavailable' :
      state.votes[item.number] ? ' · voted' : '';
    option.value = i;
    option.textContent = `Brief ${item.number} of ${state.rows.length}${status}`;
    return option;
  }));
  picker.value = index;
  el('brief').textContent = row.brief;
  el('pair').replaceChildren(...row.images.map((url, i) => {
    const figure = document.createElement('figure');
    const caption = document.createElement('figcaption');
    const heading = document.createElement('strong');
    const side = ['A', 'B'][i];
    heading.textContent = side;
    caption.append(heading);
    if (state.locked) {
      const identity = document.createElement('span');
      identity.textContent = modelLabel(row.models[i]);
      caption.append(identity);
    }
    const art = document.createElement('div');
    art.className = 'art';
    if (url) {
      const image = document.createElement('img');
      image.alt = `Print ${side} for brief ${row.number}`;
      image.src = url;
      art.append(image);
    } else {
      art.textContent = 'Render unavailable';
    }
    figure.append(caption, art);
    return figure;
  }));
  for (const button of buttons) {
    button.disabled = pending;
    button.setAttribute('aria-pressed', button.dataset.choice === picked);
  }
  el('choices').hidden = state.locked || !available;
  el('review-note').textContent = !available ? 'This pair is unavailable for voting.' :
    state.locked ? `Your vote · ${picked}` :
      picked ? `Saved · ${picked}.   A / B / T to vote · ← / → to browse` :
        'Votes save automatically.   A / B / T to vote · ← / → to browse';
  if (state.locked) {
    const {wins, ties, failures, unavailable} = state.report;
    el('subtitle').textContent = 'The ballot is locked. Model identities are visible below.';
    el('report').hidden = false;
    el('wins').textContent = `Base wins ${wins.base} · SFT wins ${wins.sft} · Ties ${ties}`;
    el('failures').textContent =
      `Render failures · Base ${failures.base} · SFT ${failures.sft} · Unavailable pairs ${unavailable}`;
  }
}

function browse(i) {
  if (!state || i < 0 || i >= state.rows.length) return;
  index = i;
  render();
}

async function submit(path, body) {
  if (pending || state.locked) return;
  pending = true;
  el('message').textContent = '';
  render();
  try {
    await api(path, body);
    state = await api('state');
  } catch (error) {
    el('message').textContent = error.message;
    try { state = await api('state'); } catch {}
  } finally {
    pending = false;
    render();
  }
}

function vote(choice) {
  const row = state.rows[index];
  if (row.images.every(Boolean)) submit('vote', {number: row.number, choice});
}

for (const button of buttons) button.onclick = () => vote(button.dataset.choice);
el('prev').onclick = () => browse(index - 1);
el('next').onclick = () => browse(index + 1);
el('brief-picker').onchange = event => browse(Number(event.target.value));
el('finish').onclick = () => {
  if (window.confirm('Lock this ballot and reveal the model identities? Your votes will become final.')) {
    submit('finish', {});
  }
};
document.addEventListener('keydown', event => {
  if (!state || event.altKey || event.ctrlKey || event.metaKey || event.repeat ||
      event.target.matches('select, input, textarea')) return;
  const key = event.key.toLowerCase();
  if (key === 'arrowleft' || key === 'arrowright') {
    event.preventDefault();
    browse(index + (key === 'arrowleft' ? -1 : 1));
  } else if (['a', 'b', 't'].includes(key)) {
    vote({a: 'A', b: 'B', t: 'Tie'}[key]);
  }
});

api('state').then(payload => {
  state = payload;
  const firstUnvoted = state.rows.findIndex(row => row.images.every(Boolean) && !state.votes[row.number]);
  if (firstUnvoted >= 0) index = firstUnvoted;
  render();
}).catch(error => { el('message').textContent = error.message; });
</script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Run directory containing manifest.json")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address, such as the server's tailnet IP")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--token", help="Override the persistent random URL token")
    args = parser.parse_args()

    gallery = load_gallery(args.root)
    db_path = args.root / "artist-keeper-votes.sqlite"
    initialize(db_path, gallery)
    token = review_token(args.root, args.token)
    with ThreadingHTTPServer((args.host, args.port), make_handler(gallery, db_path, token)) as server:
        print(f"http://{args.host}:{server.server_port}/{token}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
