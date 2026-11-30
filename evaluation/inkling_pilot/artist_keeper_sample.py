"""Generate one paired base and keeper-SFT sample per frozen brief."""
import argparse
import asyncio
from contextlib import ExitStack
import fcntl
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import random
import re
import secrets

from dotenv import load_dotenv
from PIL import Image

from .generate import BASE, CONTRACT, IMAGE, save

TOKENIZER = "thinkingmachines/Inkling-2-Mini"
RENDERER = "tml_v0"
EFFORT = 0.0
TEMPERATURE = 0.95
MAX_TOKENS = 6500
ARMS = ("base", "sft")
MAX_DRAWS = 12
INVALID_DRAW = ("sample_failed", "render_failed")


def save_or_check(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing comparison uses different settings in {path}")
    else:
        save(path, value)


def initialize(root, brief_path, seed, checkpoint_path):
    source = brief_path.read_bytes()
    briefs = source.decode("utf-8").splitlines()
    if not briefs or any(not brief.strip() for brief in briefs) or len(set(briefs)) != len(briefs):
        raise ValueError("Expected a nonempty brief file with one unique, nonblank brief per line")
    config = {
        "brief_sha256": sha256(source).hexdigest(),
        "seed": seed,
        "base_model": BASE,
        "tokenizer": TOKENIZER,
        "renderer": RENDERER,
        "contract": CONTRACT,
        "renderer_image": IMAGE,
        "effort": EFFORT,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "packages": {name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers")},
    }
    checkpoint = None
    if checkpoint_path is not None:
        checkpoint_source = checkpoint_path.read_bytes()
        checkpoint = json.loads(checkpoint_source)
        sampler_path = checkpoint["sampler_path"]
        if not isinstance(sampler_path, str) or not sampler_path.startswith("tinker://"):
            raise ValueError("Expected a Tinker sampler_path in checkpoint JSON")

    manifest = root / "manifest.json"
    with (root / ".manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.exists() and not (root / "config.json").exists():
            raise ValueError("Comparison manifest is missing its configuration")
        save_or_check(root / "config.json", config)
        protocol_path = root / "validity-retry.json"
        protocol = dict(
            maximum_draws=MAX_DRAWS, retry_statuses=list(INVALID_DRAW),
            sampling_seed="(brief_seed + draw_number - 1) % 2**31", renderer_seed="brief_seed",
        )
        previous = {**protocol, "maximum_draws": 4}
        if (protocol_path.exists() and json.loads(protocol_path.read_text()) == previous
                and not (root / "checkpoint.json").exists()
                and not (root / "artist-keeper-votes.sqlite").exists()):
            save(protocol_path, protocol)
        else:
            save_or_check(protocol_path, protocol)
        if checkpoint is not None:
            save_or_check(root / "checkpoint.json", {
                "sha256": sha256(checkpoint_source).hexdigest(),
                "checkpoint": checkpoint,
            })
        rng = random.Random(seed)
        seeds = [rng.randrange(2**31) for _ in briefs]
        if manifest.exists():
            rows = json.loads(manifest.read_text())
            if [row["brief"] for row in rows] != briefs:
                raise ValueError("Manifest briefs differ from the frozen brief source")
        else:
            position_rng = secrets.SystemRandom()
            first_arms = ["base", "sft"] * (len(briefs) // 2)
            if len(briefs) % 2:
                first_arms.append(position_rng.choice(ARMS))
            position_rng.shuffle(first_arms)
            rows = []
            for index, (brief, first_arm) in enumerate(zip(briefs, first_arms), start=1):
                ordered_arms = ARMS if first_arm == "base" else ARMS[::-1]
                display = [secrets.token_hex(10), secrets.token_hex(10)]
                rows.append(dict(id=f"b{index:02}", brief=brief, display=display,
                                 models=dict(zip(display, ordered_arms))))
            save(manifest, rows)
    return rows, seeds, checkpoint


async def render_code(code, seed):
    proc = await asyncio.create_subprocess_exec(
        "docker", "run", "--rm", "-i", "--pull", "never",
        "--network", "none", "--memory", "1g", "--cpus", "1",
        "--pids-limit", "256", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--shm-size", "256m", IMAGE, "--seed", str(seed),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    png, error = await proc.communicate(code.encode("utf-8"))
    detail = error.decode("utf-8", errors="replace")[:2000]
    if proc.returncode in (125, 126, 127):
        raise RuntimeError(f"Docker failed to start the renderer: {detail}")
    if proc.returncode:
        return None, detail or f"Renderer exited with status {proc.returncode}"
    try:
        with Image.open(BytesIO(png)) as image:
            if image.format != "PNG" or not all(v > 0 for v in image.size):
                return None, "Expected a valid PNG"
            image.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        return None, f"Invalid PNG: {error}"
    return png, None


def extract_code(renderer, sample):
    from tinker_cookbook.renderers import get_text_content

    if sample["stop_reason"] == "length":
        return "", "Assistant response reached the token limit"
    tokens = sample["tokens"]
    message, termination = renderer.parse_response(tokens)
    if not termination.is_clean and sample["stop_reason"] == "stop":
        # Some backends omit the token that triggered their stop condition.
        for stop in renderer.get_stop_sequences():
            message, termination = renderer.parse_response([*tokens, stop])
            if termination.is_clean:
                break
    if (not termination.is_clean or message.get("tool_calls") or message.get("unparsed_tool_calls")):
        return "", "Malformed assistant response"
    code = get_text_content(message).strip()
    fence = re.fullmatch(r"```[^\n]*\n(.*?)\s*```", code, re.S)
    if fence:
        code = fence.group(1)
    return code, None if code.strip() else "Empty assistant response"


async def generate_draw(out, row, seed, sampler, renderer, sampling_limit, render_limit,
                        *, renderer_seed):
    import tinker

    out.mkdir(exist_ok=True)
    result_path = out / "result.json"
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing["status"] != "retryable_error":
            if existing["status"] == "rendered" and not (out / "render.png").exists():
                raise ValueError(f"Missing completed render in {out}")
            return existing["status"]

    response_path = out / "sample.json"
    try:
        if response_path.exists():
            sample = json.loads(response_path.read_text())
        else:
            prompt = renderer.build_generation_prompt(
                [{"role": "user", "content": row["brief"] + "\n\n" + CONTRACT}],
                effort=EFFORT,
            )
            params = tinker.SamplingParams(
                max_tokens=MAX_TOKENS, temperature=TEMPERATURE, seed=seed,
                stop=renderer.get_stop_sequences(),
            )
            async with sampling_limit:
                response = await sampler.sample_async(prompt, 1, params)
            sequence, = response.sequences
            sample = dict(tokens=sequence.tokens, stop_reason=sequence.stop_reason,
                          sequence_id=sequence.sequence_id, prompt_tokens=prompt.length, seed=seed)
            save(response_path, sample)

        if sample["seed"] != seed:
            raise ValueError(f"Cached sample uses a different seed in {out}")
        code, error = extract_code(renderer, sample)
        if (out / "render.png").exists():
            # The validated PNG was renamed before a prior run could record its status.
            result = dict(status="rendered")
        elif error:
            result = dict(status="sample_failed", error=error)
        else:
            async with render_limit:
                png, error = await render_code(code, renderer_seed)
            if error:
                result = dict(status="render_failed", error=error)
            else:
                pending = out / "render.part"
                pending.write_bytes(png)
                pending.replace(out / "render.png")
                result = dict(status="rendered")
        result["stop_reason"] = sample["stop_reason"]
        result["completion_tokens"] = len(sample["tokens"])
        save(result_path, result)
    except Exception as error:
        save(result_path, dict(status="retryable_error", error=str(error)))
        raise
    return result["status"]


async def generate_candidate(out, row, seed, sampler, renderer, sampling_limit, render_limit):
    result_path = out / "result.json"
    first_path = out / "first-result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if "draws" in result:
            if result["status"] == "rendered":
                if not (out / "render.png").is_file():
                    raise ValueError(f"Missing completed render in {out}")
                return result["status"]
            if result["draws"] >= MAX_DRAWS:
                return result["status"]

    async def draw(folder, number):
        draw_seed = (seed + number - 1) % 2**31
        await generate_draw(
            folder, row, draw_seed, sampler, renderer, sampling_limit, render_limit,
            renderer_seed=seed,
        )
        return json.loads((folder / "result.json").read_text())

    if first_path.exists():
        first = json.loads(first_path.read_text())
    else:
        first = await draw(out, 1)
        save(first_path, first)

    result = first
    draws = 1
    while result["status"] in INVALID_DRAW and draws < MAX_DRAWS:
        draws += 1
        folder = out / f"draw-{draws}"
        result = await draw(folder, draws)
        if result["status"] == "rendered":
            pending = out / "render.part"
            pending.write_bytes((folder / "render.png").read_bytes())
            pending.replace(out / "render.png")

    save(result_path, {**result, "draws": draws, "first_status": first["status"]})
    return result["status"]


async def run(root, rows, seeds, checkpoint, arms):
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(TOKENIZER)
    renderer = renderers.get_renderer(RENDERER, tokenizer)
    probe = renderer.build_generation_prompt([{"role": "user", "content": "Verify effort."}],
                                             effort=EFFORT)
    if not re.search(r"Thinking effort level: 0(?:\.0+)?<\|", tokenizer.decode(probe.to_ints())):
        raise ValueError("Expected zero effort directive in native prompt")

    service = tinker.ServiceClient()
    sampler_options = {
        "base": {"base_model": BASE},
        "sft": {"model_path": checkpoint["sampler_path"]} if checkpoint else {},
    }
    samplers = {
        arm: await service.create_sampling_client_async(**sampler_options[arm])
        for arm in arms
    }
    sampling_limit, render_limit = asyncio.Semaphore(12), asyncio.Semaphore(3)

    async def candidate(row, seed, cid, arm):
        status = await generate_candidate(
            root / cid, row, seed, samplers[arm], renderer, sampling_limit, render_limit,
        )
        print(row["id"], cid, status, flush=True)

    outcomes = await asyncio.gather(*(
        candidate(row, seed, cid, arm)
        for row, seed in zip(rows, seeds)
        for cid, arm in row["models"].items()
        if arm in arms
    ), return_exceptions=True)
    errors = [str(outcome) for outcome in outcomes if isinstance(outcome, BaseException)]
    if errors:
        raise RuntimeError(f"{len(errors)} candidates need a retry: {errors[:4]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--briefs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=(*ARMS, "both"), default="both")
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    arms = ARMS if args.arm == "both" else (args.arm,)
    if "sft" in arms and args.checkpoint is None:
        parser.error("--checkpoint is required when sampling the SFT arm")

    load_dotenv(".env")
    args.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ExitStack() as stack:
        for arm in arms:
            lock = stack.enter_context((args.root / f".{arm}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error(f"Another sampler is already working on the {arm} arm")
        rows, seeds, checkpoint = initialize(
            args.root, args.briefs, args.seed, args.checkpoint if "sft" in arms else None,
        )
        asyncio.run(run(args.root, rows, seeds, checkpoint, arms))


if __name__ == "__main__":
    main()
