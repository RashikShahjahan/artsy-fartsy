"""Run from the repository root. Outputs are private to the pilot directory."""
import argparse
import asyncio
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
import secrets
from hashlib import sha256

import httpx
from dotenv import load_dotenv
from PIL import Image

HERE = Path(__file__).resolve().parent
BASE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
JUDGE = BASE
TINKER = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
IMAGE = "sha256:8de52a3d73fa28ec65d1a680d19a941544aa4fe216308f3d23a5104468916e76"
CONTRACT = ("Write a self-contained static p5.js 1.11.3 global-mode sketch. "
            "Use function setup(), createCanvas() with dimensions suited to the artwork, "
            "and pixelDensity(1). Draw the finished "
            "image by the first frame. No external files, captions, or signature. Return only JavaScript.")
RUBRIC = ("Act as a curator of geometric prints. Consider this brief and all four anonymous renders. "
          "Select every piece you would keep on its artistic merits for the brief. Choose one favorite "
          "among your keepers only if you have a clear preference. Any composition or style can succeed. "
          "Return only JSON with keep (array of letters A-D) and favorite (letter or null). "
          "Use an empty list when none is worth keeping.")

def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(path)

def initialize(root, prompts=None):
    path = root / "manifest.json"
    if prompts:
        source = prompts.read_bytes()
        digest = sha256(source).hexdigest()
        records = [json.loads(line) for line in source.splitlines()]
        if len(records) != 400 or len({r["prompt"] for r in records}) != 400:
            raise ValueError("Expected 400 distinct DiffusionDB prompts")
        for record in records:
            if record["id"] != sha256(record["prompt"].encode()).hexdigest()[:16]:
                raise ValueError("Prompt identifier does not match its text")
    if path.exists():
        rows = json.loads(path.read_text())
        if prompts and any(row.get("source_sha256") != digest for row in rows):
            raise ValueError("Existing manifest uses a different prompt source")
        return rows
    if not prompts:
        briefs = (HERE / "briefs.txt").read_text().splitlines()
        assert len(briefs) == len(set(briefs)) == 60
        records = [{"prompt": brief} for brief in briefs]
    rng = random.Random(20261128)
    rng.shuffle(records)
    rows = []
    for i, record in enumerate(records):
        ids = [secrets.token_hex(10) for _ in range(4)]
        display = rng.sample(ids, 4)
        row = dict(id=f"b{i+1:02}", brief=record["prompt"], candidates=ids, display=display,
                         judge_order=rng.sample(ids, 4), seed=rng.randrange(2**31),
                         split="calibration" if i<20 else "heldout")
        if prompts:
            row.update(id=record["id"], theme=record["theme"], source_sha256=digest,
                       split="train" if i < 240 else "development" if i < 300 else "test")
        rows.append(row)
    if prompts:
        rng.shuffle(rows)  # Mix splits in the blind review queue.
    save(path, rows)
    return rows

async def completion(client, url, key, payload):
    for attempt in range(6):
        try:
            resp = await client.post(url+"/chat/completions", headers={"Authorization":"Bearer "+key},json=payload)
            if resp.status_code not in (408, 429, 500, 502, 503, 504, 529):
                resp.raise_for_status()
                obj = resp.json()
                if "choices" not in obj:
                    raise RuntimeError("Missing completion choices")
                return obj
        except httpx.TransportError:
            pass
        await asyncio.sleep(min(40, 2**attempt) + random.random())
    raise RuntimeError("Provider unavailable after six attempts")

async def generate(root, row, cid, client, sampler, renderer):
    out = root / cid
    out.mkdir(exist_ok=True)
    if (out/"render.png").exists():
        return
    max_attempts = 24 if "source_sha256" in row else 12
    for attempt in range(1, max_attempts + 1):
        source = out / f"{attempt}.js"
        if (out/f"{attempt}.error").exists():
            continue
        metadata = out / f"{attempt}.json"
        if not (source.exists() and metadata.exists()):
            payload = dict(model=BASE, temperature=0.95, reasoning_effort="low", separate_reasoning=True,
                           max_tokens=6500, messages=[dict(role="user",content=row["brief"]+"\n\n"+CONTRACT)])
            async with sampler:
                obj = await completion(client,TINKER,os.environ["TINKER_API_KEY"],payload)
            if obj["model"] != BASE:
                raise RuntimeError("Unexpected generator ID")
            choice = obj["choices"][0]
            code = (choice["message"]["content"] or "").strip()
            match = re.fullmatch(r"```[^\n]*\n(.*?)\s*```",code,re.S)
            pending = source.with_suffix(".part")
            pending.write_text(match.group(1) if match else code)
            save(metadata,dict(model=obj["model"],usage=obj.get("usage"),finish=choice["finish_reason"],request_id=obj.get("id")))
            pending.replace(source)
        async with renderer:
            proc = await asyncio.create_subprocess_exec(
                "docker","run","--rm","-i","--network","none","--memory","1g","--cpus","1",
                "--pids-limit","256","--cap-drop","ALL","--security-opt","no-new-privileges",
                "--shm-size","256m",IMAGE,"--seed",str(row["seed"]),
                stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
            png, err = await proc.communicate(source.read_bytes())
        if proc.returncode in (125,126,127):
            raise RuntimeError("Docker failed to start renderer: "+err.decode()[:300])
        if proc.returncode == 0:
            with Image.open(BytesIO(png)) as image:
                valid = image.format == "PNG" and all(v > 0 for v in image.size)
                image.verify()
            if valid:
                target = out/"render.part"
                target.write_bytes(png)
                target.replace(out/"render.png")
                return
        (out/f"{attempt}.error").write_bytes(err[:2000] or b"Invalid PNG render")
    raise RuntimeError(f"No valid render for {cid}")

async def judge(root, row, client):
    for run in range(2):
        dst = root/f"{row['id']}.inkling-judge{run}.json"
        if dst.exists():
            continue
        ids = row["judge_order"][::1 if run==0 else -1]
        content = [dict(type="text",text=RUBRIC+"\nBrief: "+row["brief"])]
        for label,cid in zip("ABCD",ids):
            data = base64.b64encode((root/cid/"render.png").read_bytes()).decode()
            content.extend([dict(type="text",text=label),dict(type="image_url",image_url=dict(url="data:image/png;base64,"+data))])
        payload=dict(model=JUDGE,temperature=0,max_tokens=2048,reasoning_effort="low",separate_reasoning=True,
                     messages=[dict(role="user",content=content)])
        for attempt in range(2):
            obj=await completion(client,TINKER,os.environ["TINKER_API_KEY"],payload)
            if obj["model"] != JUDGE:
                raise RuntimeError("Unexpected judge ID")
            choice = obj["choices"][0]
            answer = choice["message"].get("content")
            if not isinstance(answer, str) or not answer.strip():
                print(row["id"], "empty judge answer", choice.get("finish_reason"), flush=True)
                continue
            try:
                answer = answer.strip()
                fenced=re.fullmatch(r"```(?:json)?\s*(.*?)\s*```",answer,re.S)
                result=json.loads(fenced.group(1) if fenced else answer)
                keep,fav=result["keep"],result["favorite"]
                if not isinstance(keep,list) or any(k not in list("ABCD") for k in keep) or len(set(keep))!=len(keep) or (fav is not None and fav not in keep):
                    continue
                lookup=dict(zip("ABCD",ids))
                save(dst,dict(keep=[lookup[k] for k in keep],favorite=lookup.get(fav),model=obj["model"],request_id=obj["id"],order=ids,max_tokens=payload["max_tokens"]))
                break
            except (TypeError,KeyError,ValueError):
                continue
        else:
            save(dst, dict(model=obj["model"], request_id=obj["id"], order=ids,
                           status="unavailable", finish_reason=choice.get("finish_reason")))

async def main(root, brief=None, prompts=None):
    load_dotenv(".env")
    root.mkdir(exist_ok=True,parents=True)
    rows=initialize(root, prompts)
    if brief:
        rows = [row for row in rows if row['id'] == brief]
        if not rows:
            raise ValueError('Unknown brief')
    collection = all("source_sha256" in row for row in rows)
    limits = (64, 8, 28, 3) if collection else (12, 3, 5, 3)
    sampler, renderer, groups, judges = (asyncio.Semaphore(n) for n in limits)
    async with httpx.AsyncClient(timeout=300) as client:
        async def group(row):
            async with groups:
                await asyncio.gather(*(generate(root,row,c,client,sampler,renderer) for c in row["candidates"]))
                print(row["id"],"rendered",flush=True)
            if collection:
                return
            async with judges:
                await judge(root,row,client)
                print(row["id"],"judged",flush=True)
        outcomes=await asyncio.gather(*(group(row) for row in rows),return_exceptions=True)
        errors=[str(e) for e in outcomes if isinstance(e,BaseException)]
        if errors:
            raise RuntimeError(str(errors[:8]))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--brief", help="Resume one brief by its manifest ID")
    parser.add_argument("--prompts", type=Path, help="Human-label collection from a 400-prompt JSONL")
    args = parser.parse_args()
    asyncio.run(main(args.directory, args.brief, args.prompts))
