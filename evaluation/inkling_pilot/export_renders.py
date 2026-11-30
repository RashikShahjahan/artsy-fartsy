"""Package verified renders and their generating programs without any review data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from PIL import Image
from generate import BASE, CONTRACT, IMAGE


def export(root, prompts, destination):
    rows = json.loads((root / "manifest.json").read_text())
    source_bytes = prompts.read_bytes()
    source = {r["id"]: r for r in map(json.loads, source_bytes.splitlines())}
    ids = {row["id"] for row in rows}
    if len(rows) != 400 or len(ids) != 400 or ids != set(source):
        raise ValueError("Mismatch between prompt source and run manifest")
    digest = sha256(source_bytes).hexdigest()
    records = []
    rejected = 0
    seen = set()
    partial = destination.with_suffix(".partial")
    with ZipFile(partial, "w", compression=ZIP_DEFLATED, allowZip64=True) as bundle:
        bundle.writestr("prompts.jsonl", source_bytes)
        for row in rows:
            if (row["source_sha256"] != digest or row["brief"] != source[row["id"]]["prompt"]
                    or len(set(row["candidates"])) != 4):
                raise ValueError(f"Invalid prompt metadata: {row['id']}")
            for cid in row["candidates"]:
                if cid in seen:
                    raise ValueError(f"Duplicate candidate ID: {cid}")
                seen.add(cid)
                d = root / cid
                valid = [p for p in d.glob("*.js") if not p.with_suffix(".error").exists()]
                if len(valid) != 1:
                    raise ValueError(f"Missing or ambiguous accepted source: {cid}")
                js = valid[0]
                meta = json.loads(js.with_suffix(".json").read_text())
                if meta["model"] != BASE:
                    raise ValueError(f"Wrong base model: {cid}")
                img = d / "render.png"
                with Image.open(img) as im:
                    if im.format != "PNG" or not all(v > 0 for v in im.size):
                        raise ValueError(f"Unexpected render: {cid}")
                    im.load()
                jsname = f"sketches/{cid}.js"
                imgname = f"renders/{cid}.png"
                code = js.read_bytes()
                png = img.read_bytes()
                bundle.writestr(jsname, code)
                bundle.writestr(imgname, png, compress_type=ZIP_STORED)
                rejected += len(list(d.glob("*.error")))
                records.append(dict(id=cid, prompt_id=row["id"], prompt=row["brief"],
                                    theme=row["theme"], split=row["split"], seed=row["seed"],
                                    code=jsname, image=imgname, code_sha256=sha256(code).hexdigest(),
                                    image_sha256=sha256(png).hexdigest(), model=BASE,
                                    request_id=meta["request_id"]))
        bundle.writestr("renders.jsonl", "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))
        info = dict(source="https://huggingface.co/datasets/poloclub/diffusiondb", source_sha256=digest,
                    base_model=BASE, generation_contract=CONTRACT, temperature=0.95, reasoning_effort="low",
                    max_tokens=6500, renderer_image=IMAGE, valid_renders=len(records),
                    rejected_render_attempts=rejected)
        bundle.writestr("generation.json", json.dumps(info, indent=2))
    with ZipFile(partial) as bundle:
        broken = bundle.testzip()
        if broken:
            raise ValueError(f"Bad archive member: {broken}")
    partial.replace(destination)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prompts", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    export(args.root, args.prompts, args.destination)
