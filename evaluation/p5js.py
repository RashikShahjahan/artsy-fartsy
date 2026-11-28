"""Run the frozen generative art benchmark with OpenCode and p5.js."""

import base64
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.log import transcript
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.util import TokenLimit, sandbox
from inspect_swe import opencode
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
# Inspect loads task files by path, including when this checkout is not installed.
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from drawing.config import MAX_RESPONSE_TOKENS
from drawing.eval_specs import load_specs

DATASET_PATH = ROOT / "generative-art-v1" / "prompts.jsonl"
COMPOSE_PATH = ROOT / "p5js-compose.yaml"
WORKSPACE = "/home/artsy"
SKETCH_PATH = f"{WORKSPACE}/sketch.js"
MAX_SOURCE = 65536
MAX_PNG = 8 * 1024 * 1024
CANVAS_SIZE = (1920, 1200)
RENDER_SECONDS = 60
RENDER_PATH = "/tmp/artsy-scored.png"
REFERENCE_SKETCH = "function setup() { createCanvas(1920, 1200); background(0); }"

CONTRACT = """Write the finished artwork to /home/artsy/sketch.js as a single
self-contained p5.js 1.11.3 sketch in global mode. Define function setup() and
call createCanvas(1920, 1200) exactly once. The renderer captures a static
image after the first draw frame and seeds p5 random() and noise() with {seed}.
Use the bundled p5.js library and keep all assets and code self-contained.
Save the UTF-8 source within {max_source} bytes. The submitted file is scored.

Optional local preview:
python /opt/artsy/render.py --seed {seed} --artsy-size < sketch.js > preview.png"""


class InvalidSketch(Exception):
    """The candidate's submission could not be rendered."""


# Check the opened file descriptor to bound reads even if a candidate swaps
# files, points sketch.js at a device, or leaves a FIFO in its place.
READ_SOURCE = """
import base64
import errno
import os
import stat
import sys

try:
    fd = os.open(sys.argv[1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
except OSError as exc:
    if exc.errno not in (errno.ENOENT, errno.ELOOP, errno.EACCES):
        raise
    print("Expected a readable regular file at sketch.js.", file=sys.stderr)
    sys.exit(2)

if not stat.S_ISREG(os.fstat(fd).st_mode):
    os.close(fd)
    print("Expected a regular file at sketch.js.", file=sys.stderr)
    sys.exit(2)

with os.fdopen(fd, "rb") as source:
    sys.stdout.buffer.write(base64.b64encode(source.read(int(sys.argv[2]) + 1)))
"""


async def _read_sketch() -> str:
    result = await sandbox().exec(
        ["/usr/local/bin/python", "-I", "-c", READ_SOURCE, SKETCH_PATH, str(MAX_SOURCE)],
        timeout=10,
    )
    if result.returncode == 2:
        raise InvalidSketch(result.stderr.strip())
    if not result.success:
        raise RuntimeError(f"Could not retrieve sketch.js from the agent sandbox: {result.stderr.strip()}")

    source_bytes = base64.b64decode(result.stdout, validate=True)
    if len(source_bytes) > MAX_SOURCE:
        raise InvalidSketch(f"sketch.js exceeds {MAX_SOURCE} bytes.")
    try:
        source = source_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidSketch("sketch.js is not valid UTF-8.") from exc
    if not source.strip():
        raise InvalidSketch("sketch.js is empty.")
    return source


async def _render_sketch(source: str, seed: int) -> bytes:
    renderer = sandbox("renderer")
    command = [
        "/bin/sh", "-c", 'exec "$@" > /tmp/artsy-scored.png', "render",
        "/usr/bin/timeout", "--signal=KILL", str(RENDER_SECONDS),
        "/usr/local/bin/python", "/opt/artsy/render.py", "--seed", str(seed),
        "--frames", "1", "--artsy-size",
    ]
    result = await renderer.exec(command, input=source, timeout=RENDER_SECONDS + 5)
    if not result.success:
        diagnostic = result.stderr.strip()[:2048] or f"Renderer exited with status {result.returncode}."
        if result.returncode not in (1, 137):
            raise RuntimeError(f"Could not run the p5.js renderer: {diagnostic}")
        # The renderer shares an exit code across sketch errors and browser
        # startup errors. Probe with trusted input before assigning a zero.
        probe = await renderer.exec(command, input=REFERENCE_SKETCH, timeout=RENDER_SECONDS + 5)
        if not probe.success:
            raise RuntimeError(f"p5.js renderer self-check failed: {probe.stderr.strip()[:2048]}")
        raise InvalidSketch(diagnostic)

    png = await renderer.read_file(RENDER_PATH, text=False)
    if len(png) > MAX_PNG:
        raise InvalidSketch(f"PNG exceeds {MAX_PNG} bytes.")
    try:
        with Image.open(BytesIO(png)) as image:
            if image.format != "PNG" or image.size != CANVAS_SIZE:
                raise InvalidSketch("Expected a 1920x1200 PNG.")
            image.verify()
        with Image.open(BytesIO(png)) as image:
            image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidSketch("Renderer returned an invalid PNG.") from exc
    return png


@scorer(metrics={"render_valid": [mean(), stderr()]})
def render_score() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        try:
            source = await _read_sketch()
            transcript().info({"sketch.js": source}, source="p5js")
            png = await _render_sketch(source, state.metadata["seed"])
        except InvalidSketch as exc:
            return Score(value={"render_valid": 0}, explanation=str(exc))

        transcript().info(
            {"artwork.png": "data:image/png;base64," + base64.b64encode(png).decode("ascii")},
            source="p5js",
        )
        return Score(value={"render_valid": 1}, explanation="Rendered a 1920x1200 PNG.")

    return score


@task
def p5js(
    max_tokens: int | None = MAX_RESPONSE_TOKENS,
    token_limit: int | None = None,
    token_limit_type: str = "output",
    time_limit: int | None = None,
    max_turns: int | None = 25,
) -> Task:
    """Evaluate OpenCode on 60 frozen static artwork briefs."""
    if token_limit_type not in ("output", "all"):
        raise ValueError("token_limit_type must be output or all")
    specs = load_specs(DATASET_PATH)
    return Task(
        dataset=[
            Sample(
                id=row["id"],
                input=f"{row['prompt']}\n\n{CONTRACT.format(seed=row['seed'], max_source=MAX_SOURCE)}",
                metadata=row,
            )
            for row in specs
        ],
        # Select the bridge protocol. Inspect's --model selects the evaluated model.
        solver=opencode(cwd=WORKSPACE, version="sandbox", opencode_model="openai/gpt-4.1"),
        scorer=render_score(),
        sandbox=("docker", str(COMPOSE_PATH)),
        config=GenerateConfig(max_tokens=max_tokens, temperature=0, max_retries=0),
        time_limit=time_limit,
        turn_limit=max_turns,
        token_limit=TokenLimit(tokens=token_limit, type=token_limit_type) if token_limit is not None else None,
        fail_on_error=False,
        metadata={
            "agent": "opencode",
            "runtime": "p5.js 1.11.3",
            "dataset_sha256": sha256(DATASET_PATH.read_bytes()).hexdigest(),
            "environment_limits": {
                "source_bytes": MAX_SOURCE,
                "png_bytes": MAX_PNG,
                "render_seconds": RENDER_SECONDS,
                "render_frames": 1,
                "canvas_size": list(CANVAS_SIZE),
            },
        },
    )
