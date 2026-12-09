"""Open-ended Pi p5.js episodes for Inspect."""
import asyncio
import base64
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys

from inspect_ai import Task, task
from inspect_ai.agent import as_solver
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ContentImage, ContentText, GenerateConfig, ModelOutput, get_model
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolFunction, ToolInfo, ToolParam, ToolParams
from inspect_ai.util import TokenLimit, sample_limits, sandbox

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.p5js import MAX_SOURCE, SKETCH_PATH, InvalidSketch, _read_sketch
from evaluation.pi_agent import pi_artist
from training.p5js_adherence import JUDGE_PROMPT, parse_judgment
from training.p5js_render import IMAGE_ID, PINNED_IMAGE, render_sketch
from training.p5js_revision import Submission, capture_submission


BENCHMARK = ROOT / "evaluation/abstract-p5js-target-v1"
DEFAULT_TOKEN_LIMIT = 32_768
REVISION_INSTRUCTIONS = """Use the workspace tools as needed in any order. To preview the first frame, run
this command with bash, then use read to open frame.png:

python /opt/artsy/render.py --artsy-size --seed {seed} < sketch.js > frame.png

Render errors appear in the bash output. You may finish whenever you are ready.
When you finish or exhaust your token budget, the saved sketch.js is graded."""

ONE_WRITE_INSTRUCTIONS = """Call write exactly once with the complete sketch. Only write is available.
The saved sketch.js is graded immediately after that call."""
WRITE_TOOL = ToolInfo(
    name="write",
    description="Save the complete JavaScript sketch.",
    parameters=ToolParams(
        properties={
            "path": ToolParam(type="string", enum=[SKETCH_PATH, "sketch.js"]),
            "content": ToolParam(type="string", description="Complete JavaScript source"),
        },
        required=["path", "content"],
    ),
)

ART_CONTRACT = """Create text-free abstract art as a single self-contained static p5.js 1.11.3
global-mode sketch. Write /home/artsy/sketch.js. In setup() call pixelDensity(1)
and createCanvas(1920, 1200). The renderer captures the first draw frame.
"""


def delivery_instructions(seed: int, mode: str) -> str:
    if mode == "interactive":
        return REVISION_INSTRUCTIONS.format(seed=seed)
    if mode == "one-write":
        return ONE_WRITE_INSTRUCTIONS
    raise ValueError("Mode must be interactive or one-write")


def interactive_input(brief: str, seed: int, mode: str = "interactive") -> str:
    return f"{brief}\n\n{ART_CONTRACT}{delivery_instructions(seed, mode)}"


def frame_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


async def read_submission():
    try:
        return await _read_sketch(), None
    except InvalidSketch as exc:
        return "", str(exc)


def record(submission: Submission) -> dict:
    result = submission.result
    return {
        "source": submission.source, "source_sha256": result.source_sha256,
        "status": result.status, "detail": result.detail, "sketch_line": result.sketch_line,
        "image_sha256": result.image_sha256, "seed": result.seed,
        "frame": frame_url(submission.png) if submission.png is not None else None,
    }


async def current_sketch(state: TaskState, image: str) -> dict:
    source, error = await read_submission()
    submission = await capture_submission(state.metadata["brief"], state.metadata["seed"],
                                          partial(render_sketch, image=image), source, error)
    return record(submission)


@solver
def revision_loop(image: str) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Concurrent Pi requests share this sample's output budget.
        # Meter each result before sizing the next request.
        model_lock = asyncio.Lock()

        async def budgeted_generate(model, messages, tools, tool_choice, config):
            async with model_lock:
                remaining = sample_limits().token.remaining
                if remaining is not None and state.token_limit_type == "output":
                    # Inspect stops before calling the provider when usage equals the limit.
                    cap = max(1, int(remaining))
                    config = config.model_copy(update={"max_tokens": min(config.max_tokens or cap, cap)})
                return await model.generate(messages, tools=tools, tool_choice=tool_choice, config=config)

        budget_prompt = None
        if state.token_limit is not None and state.token_limit_type == "output":
            budget_prompt = f"You have {state.token_limit:,} generated tokens across all model calls for this brief."
        artist = pi_artist(budgeted_generate, budget_prompt)
        state = await as_solver(artist)(state, generate)
        state.store.set("final", await current_sketch(state, image))
        return state
    return solve


def one_write_submission(output: ModelOutput) -> str:
    if len(output.choices) != 1:
        raise InvalidSketch("Expected exactly one model response.")
    calls = output.message.tool_calls or []
    if output.stop_reason not in {"tool_calls", "stop", "max_tokens"} or len(calls) != 1:
        raise InvalidSketch("Expected exactly one complete write call.")
    call, = calls
    if call.type != "function" or call.function != "write" or call.parse_error:
        raise InvalidSketch("Expected a valid write call.")
    if set(call.arguments) != {"path", "content"}:
        raise InvalidSketch("The write call requires path and content.")
    path, content = call.arguments["path"], call.arguments["content"]
    if path not in (SKETCH_PATH, "sketch.js") or not isinstance(content, str) or not content.strip():
        raise InvalidSketch("Expected nonempty JavaScript at /home/artsy/sketch.js.")
    try:
        size = len(content.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise InvalidSketch("sketch.js is not valid UTF-8.") from exc
    if size > MAX_SOURCE:
        raise InvalidSketch(f"sketch.js exceeds {MAX_SOURCE} bytes.")
    return content


@solver
def one_write(image: str) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        output = await model.generate(
            state.messages, tools=[WRITE_TOOL], tool_choice=ToolFunction("write"),
            config=GenerateConfig(max_tokens=state.token_limit, parallel_tool_calls=False),
        )
        state.output = output
        state.messages.append(output.message)
        try:
            content = one_write_submission(output)
        except InvalidSketch as exc:
            submission = await capture_submission(
                state.metadata["brief"], state.metadata["seed"],
                partial(render_sketch, image=image), "", str(exc),
            )
            state.store.set("final", record(submission))
        else:
            await sandbox().write_file(SKETCH_PATH, content)
            state.store.set("final", await current_sketch(state, image))
        return state
    return solve


@scorer(metrics=[mean()])
def revision_reward(image: str | None = None) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        final = state.store.get("final")
        decision = state.store.get("decision")
        if final is None and decision in {"KEEP", "REVISE"}:
            # Historical one-revision logs already hold the selected submission.
            final = state.store.get("draft" if decision == "KEEP" else "replacement")
        if final is None and image is not None:
            # Inspect enters scoring with the sandbox still live even when a
            # bridged model request hit the sample token limit.
            final = await current_sketch(state, image)
            state.store.set("final", final)
        if final is None:
            return Score(value=-1, explanation="Episode ended without a submitted sketch.")
        if final["frame"] is None:
            return Score(value=-1, explanation=final["detail"])
        if final["status"] == "blank":
            return Score(value=0, explanation=final["detail"])
        judge = get_model(role="grader", required=True)
        messages = [
            ChatMessageSystem(content=JUDGE_PROMPT),
            ChatMessageUser(content=[ContentText(text=state.metadata["brief"]), ContentImage(image=final["frame"])]),
        ]
        for budget in (2048, 4096, 8192):
            response = await judge.generate(messages, config=GenerateConfig(temperature=0, max_tokens=budget, reasoning_effort="low"))
            try:
                if response.stop_reason != "stop":
                    raise ValueError(f"Judge stopped with {response.stop_reason}")
                judgment = parse_judgment(response.completion)
            except ValueError:
                if budget == 8192:
                    raise
                continue
            return Score(value=judgment.adherence_score / 4, explanation=judgment.evidence,
                         metadata={"visible_adherence": judgment.adherence_score, "judge": str(judge.name)})
        raise RuntimeError("No valid visible-adherence judgment")
    return score


def _interactive_task(samples: list[Sample], image: str, token_limit: int, metadata: dict,
                      mode: str = "interactive", temperature: float = 0.95) -> Task:
    if not IMAGE_ID.fullmatch(image) or image == PINNED_IMAGE:
        raise ValueError("Use the immutable overlay ID from training.p5js_render.prepare_renderer_image()")
    if type(token_limit) is not int or token_limit < 1:
        raise ValueError("The output token limit must be a positive integer")
    delivery_instructions(0, mode)
    episode = revision_loop(image) if mode == "interactive" else one_write(image)
    return Task(dataset=samples, solver=episode, scorer=revision_reward(image),
                sandbox=("docker", str(Path(__file__).with_name("p5js-interactive-compose.yaml"))),
                token_limit=TokenLimit(tokens=token_limit, type="output"),
                config=GenerateConfig(max_tokens=token_limit, temperature=temperature, reasoning_effort="low"),
                metadata={**metadata, "renderer_image": image,
                          "harness": "pi-1.8.0" if mode == "interactive" else "inspect-one-write",
                          "mode": mode, "reward": "final-visible-adherence-v1"})


@task
def p5js_interactive(prompts: str, image: str, seed: int = 42, token_limit: int = DEFAULT_TOKEN_LIMIT,
                     mode: str = "interactive", temperature: float = 0.95) -> Task:
    """Evaluate each JSONL brief with interactive Pi or a single sketch write."""
    data = (ROOT / prompts).read_bytes()
    samples = []
    ids = set()
    for index, line in enumerate(data.splitlines()):
        row = json.loads(line)
        ident, brief = row["id"], row["prompt"]
        render_seed = row.get("seed", seed + index)
        if not isinstance(ident, str) or not ident or ident in ids or not isinstance(brief, str) or not brief.strip():
            raise ValueError(f"Expected a unique id and a nonempty brief on line {index + 1}")
        if type(render_seed) is not int or not 0 <= render_seed < 2**32:
            raise ValueError(f"Invalid render seed on line {index + 1}")
        ids.add(ident)
        samples.append(Sample(id=ident, input=interactive_input(brief, render_seed, mode),
                              metadata={"brief": brief, "seed": render_seed}))
    if not samples:
        raise ValueError("At least one art brief is required")
    return _interactive_task(samples, image, token_limit, {"prompts_sha256": sha256(data).hexdigest()}, mode, temperature)


@task
def p5js_interactive_200(image: str, token_limit: int = DEFAULT_TOKEN_LIMIT,
                         mode: str = "interactive", temperature: float = 0.95) -> Task:
    """Evaluate either episode mode on the 200 frozen abstract-p5js-target-v1 briefs."""
    manifest = json.loads((BENCHMARK / "manifest.json").read_bytes())
    data = (BENCHMARK / "prompts.jsonl").read_bytes()
    digest = sha256(data).hexdigest()
    if digest != manifest["eval_prompts_sha256"]:
        raise ValueError("Frozen p5.js benchmark checksum differs from the manifest")

    samples = []
    delivery = "Return only the complete JavaScript."
    for line in data.splitlines():
        row = json.loads(line)
        if not row["user_prompt"].endswith(delivery):
            raise ValueError(f"Unexpected single-turn delivery instruction in {row['id']}")
        prompt = row["user_prompt"].removesuffix(delivery)
        metadata = {key: row[key] for key in ("seed", "visual_family", "target_algorithm_family", "prompt_mode")}
        samples.append(Sample(
            id=row["id"],
            input=prompt + "Write the complete JavaScript to /home/artsy/sketch.js.\n"
            + delivery_instructions(row["seed"], mode),
            metadata={**metadata, "brief": row["prompt"]},
        ))
    if len(samples) != 200 or len({sample.id for sample in samples}) != 200:
        raise ValueError("Expected exactly 200 distinct frozen p5.js briefs")
    return _interactive_task(samples, image, token_limit, {"benchmark": manifest["version"], "prompts_sha256": digest},
                             mode, temperature)
