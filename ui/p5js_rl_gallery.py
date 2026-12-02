"""Serve the p5.js RL eval ledger alongside the verified first frames."""

import argparse
from hashlib import sha256
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


MODELS = {
    "base": "Base",
    "reasoning-and-code": "Reasoning-and-code SFT",
    "code-only": "Code-only SFT",
}

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>p5.js RL eval · Adherence review</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0 auto; max-width: 1500px; padding: 2rem clamp(1rem, 4vw, 3rem);
         font: 1rem/1.5 system-ui, sans-serif; color: #262622; background: #faf9f5; }
  h1, h2, p, figure { margin: 0; }
  h1 { font-size: clamp(1.6rem, 4vw, 2.4rem); line-height: 1.2; }
  header p, .outcome { color: #54544d; }
  header p { margin-top: .5rem; }
  article { margin-top: 1.75rem; padding-top: 1.25rem; border-top: 1px solid #d2d1ca; }
  h2 { font-size: .85rem; color: #54544d; }
  .brief { margin: .35rem 0 1rem; max-width: 85ch; }
  .models { display: grid; gap: .8rem; grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .failures { margin-top: 1.25rem; align-items: start; }
  .sft-brief { margin-top: .4rem; }
  figure { border: 1px solid #d2d1ca; border-radius: .5rem; overflow: hidden; background: #fff; }
  figcaption, details { padding: .65rem .8rem; }
  .score { display: block; font-weight: 650; }
  .outcome, details { font-size: .875rem; }
  .frame { display: grid; place-items: center; aspect-ratio: 8/5; background: #efeee9; }
  img { display: block; width: 100%; height: auto; }
  summary { cursor: pointer; }
  details p { margin-top: .35rem; }
  @media (max-width: 680px) { .models { grid-template-columns: 1fr; } }
</style>
"""


def gallery_card(row, frame_url, code_judge=False, *, label=None, brief=None):
    label = MODELS[row["arm"]] if label is None else label
    score = row["adherence_score"]
    if score is not None and (type(score) is not int or not 0 <= score <= 4):
        raise ValueError(f"Invalid adherence score for {row['id']}/{row['arm']}")
    adherence = f"Adherence {score}/4" if score is not None else "Adherence unscored"
    baseline = ""
    if code_judge:
        image_score = row["image_adherence_score"]
        if image_score is not None and (type(image_score) is not int or not 0 <= image_score <= 4):
            raise ValueError(f"Invalid image score for {row['id']}/{row['arm']}")
        adherence = f"Code adherence {score}/4" if score is not None else "Code adherence unscored"
        baseline = f"Image adherence {image_score}/4" if image_score is not None else "Image adherence unscored"
        baseline = f'<span class="score">{baseline}</span>'
    reward = row["reward"]
    if reward is None:
        outcome = "Pending"
    else:
        reward_text = f"{reward:+d}" if reward else "0"
        outcome = f"{row['status'].replace('_', ' ').capitalize()} · Reward {reward_text}"
    frame = (
        f'<a class="frame" href="{frame_url}"><img src="{frame_url}" loading="lazy" '
        f'width="1920" height="1200" alt="{escape(label)} first frame"></a>'
        if frame_url else '<p class="frame">No verified frame</p>'
    )
    evidence = row.get("adherence_evidence")
    evidence_label = "Code judge evidence" if code_judge else "Judge evidence"
    explanation = (
        f"<details><summary>{evidence_label}</summary><p>{escape(evidence)}</p></details>"
        if evidence else ""
    )
    image_evidence = row.get("image_adherence_evidence")
    if code_judge and image_evidence:
        explanation += f"<details><summary>Image judge evidence</summary><p>{escape(image_evidence)}</p></details>"
    brief_html = f'<p class="sft-brief">{escape(brief)}</p>' if brief else ""
    return (
        f'<figure><figcaption><strong>{escape(label)}</strong><span class="score">{adherence}</span>'
        f'{baseline}<div class="outcome">{escape(outcome)}</div>{brief_html}</figcaption>{frame}{explanation}</figure>'
    )


def load_gallery(scores, frames):
    config_path = scores / "rescore-config.json"
    config = json.loads(config_path.read_bytes())
    cutoff = config["minimum_adherence_0_4"]
    code_judge = config.get("judge_input") == "code"
    if type(cutoff) is not int or not 0 <= cutoff <= 4:
        raise ValueError("Invalid adherence cutoff")
    prompts = {}
    images = {}
    for line in (scores / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        prompt_id, arm = row["id"], row["arm"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", prompt_id) or arm not in MODELS:
            raise ValueError(f"Unknown case {prompt_id}/{arm}")
        brief, cards = prompts.setdefault(prompt_id, (row["prompt"], {}))
        if arm in cards or brief != row["prompt"]:
            raise ValueError(f"Inconsistent case {prompt_id}/{arm}")
        frame_url = None
        if row["image_sha256"]:
            stem = f"{prompt_id}--{arm}"
            path = frames / "cases" / stem / "render.png"
            if not path.is_file():
                raise FileNotFoundError(path)
            frame_url = f"/frames/{stem}.png"
            images[frame_url] = (path, row["image_sha256"])
        cards[arm] = gallery_card(row, frame_url, code_judge)

    if not prompts or any(cards.keys() != MODELS.keys() for _, cards in prompts.values()):
        raise ValueError("Expected one result per model for every brief")
    sections = []
    for number, (prompt_id, (brief, cards)) in enumerate(prompts.items(), 1):
        sections.append(
            f'<article id="{prompt_id}"><h2>Brief {number}</h2><p class="brief">{escape(brief)}</p>'
            f'<div class="models">{"".join(cards[arm] for arm in MODELS)}</div></article>'
        )
    title = "p5.js RL adherence · Code vs. image" if code_judge else "p5.js RL adherence review"
    reward_rule = f"Code score {cutoff}/4" if code_judge else f"{cutoff}/4"
    page = (
        PAGE.replace("p5.js RL eval · Adherence review", title) + f"<body><header><h1>{title}</h1>"
        f"<p>{len(prompts)} briefs · {len(MODELS)} models · {reward_rule} required for reward +1</p>"
        "</header><main>" + "".join(sections) + "</main></body></html>"
    )
    return page.encode("utf-8"), images


def load_sft_failures(scores, frames):
    config = json.loads((scores / "rescore-config.json").read_bytes())
    cutoff = config["minimum_adherence_0_4"]
    if type(cutoff) is not int or not 0 <= cutoff <= 4:
        raise ValueError("Invalid adherence cutoff")
    summary = scores / "summary.json"
    if summary.exists():
        total = json.loads(summary.read_bytes())
        rows = [json.loads(line) for line in (scores / "failures.jsonl").read_text().splitlines()]
        progress = f'{total["fail"]} failed · {total["pass"]} passed · {total["pending"]} pending'
    else:
        completed = [json.loads(path.read_bytes()) for path in (scores / "cases").glob("*.json")]
        rows = [row for row in completed if row["reward"] < 1]
        progress = f'{len(rows)} failed · {len(completed)} scored so far · <a href="/">Refresh results</a>'

    images = {}
    cards = []
    rows.sort(key=lambda row: (row["adherence_score"] if row["adherence_score"] is not None else -1,
                               row["ordinal"]))
    for row in rows:
        ident = row["id"]
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", ident):
            raise ValueError(f"Invalid SFT example ID {ident}")
        frame_url = None
        if row["image_sha256"]:
            frame_url = f"/frames/{ident}.png"
            images[frame_url] = (frames / ident / "render.png", row["image_sha256"])
        cards.append(gallery_card(row, frame_url, label=f'Example {row["ordinal"]}', brief=row["prompt"]))
    title = "p5.js SFT examples that failed"
    page = (PAGE.replace("p5.js RL eval · Adherence review", title)
            + f"<body><header><h1>{title}</h1><p>Code judge · {cutoff}/4 required · {progress}</p></header>"
            + '<main class="models failures">' + "".join(cards) + "</main></body></html>")
    return page.encode("utf-8"), images


def make_handler(page, images, *, refresh=None):
    snapshot = (page, images)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal snapshot
            route = urlsplit(self.path).path
            available = snapshot[1]
            if route == "/":
                if refresh is not None:
                    snapshot = refresh()
                page, _ = snapshot
                data, content_type = page, "text/html; charset=utf-8"
            elif route in available:
                path, expected = available[route]
                try:
                    data = path.read_bytes()
                except OSError:
                    return self.send_error(404, "Verified frame unavailable")
                if sha256(data).hexdigest() != expected:
                    return self.send_error(409, "Frame differs from the scored image")
                content_type = "image/png"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path, help="Rescore output directory")
    parser.add_argument("--frames", required=True, type=Path, help="Source replay directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8777, type=int)
    parser.add_argument("--sft-failures", action="store_true", help="Show failed examples from an SFT audit")
    args = parser.parse_args()
    refresh = None
    if args.sft_failures:
        def refresh():
            return load_sft_failures(args.scores, args.frames)
        page, images = refresh()
    else:
        page, images = load_gallery(args.scores, args.frames)
    with ThreadingHTTPServer((args.host, args.port), make_handler(page, images, refresh=refresh)) as server:
        print(f"Serving {len(images)} verified frames at http://{args.host}:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
