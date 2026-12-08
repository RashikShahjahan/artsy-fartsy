"""OpenCode p5.js draft, preview and revision episodes for Inspect."""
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
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ContentImage, ContentText, GenerateConfig, get_model
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolResult, tool
from inspect_ai.util import TokenLimit, sample_limits
from inspect_swe import opencode

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.p5js import InvalidSketch, WORKSPACE, _read_sketch
from training.p5js_adherence import JUDGE_PROMPT, parse_judgment
from training.p5js_render import IMAGE_ID, PINNED_IMAGE, render_sketch
from training.p5js_revision import Submission, capture_submission


BENCHMARK = ROOT / "evaluation/abstract-p5js-target-v1"
DEFAULT_TOKEN_LIMIT = 32_768
REVISION_INSTRUCTIONS = """Use your workspace tools as needed. Call tools_preview whenever you want to see
the current first frame or render error. You may edit and preview repeatedly.
Save your finished artwork in sketch.js. When you finish or exhaust your token
budget, the current contents of that file are graded."""

CONTRACT = """Create text-free abstract art as a single self-contained static p5.js 1.11.3
global-mode sketch. Write /home/artsy/sketch.js. In setup() call pixelDensity(1)
and createCanvas(1920, 1200). The renderer captures the first draw frame.
""" + REVISION_INSTRUCTIONS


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
    previous = state.store.get("last_preview")
    if previous is not None and error is None and previous["source"] == source:
        return previous
    submission = await capture_submission(state.metadata["brief"], state.metadata["seed"],
                                          partial(render_sketch, image=image), source, error)
    return record(submission)


@solver
def revision_loop(image: str) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        @tool(parallel=False)
        def preview():
            async def execute() -> ToolResult:
                """Show the first frame of the current sketch.js, or its render diagnostic."""
                snapshot = await current_sketch(state, image)
                state.store.set("last_preview", snapshot)
                if snapshot["frame"] is not None:
                    return [ContentText(text="First frame of the current sketch."), ContentImage(image=snapshot["frame"])]
                line = f" (sketch.js line {snapshot['sketch_line']})" if snapshot["sketch_line"] else ""
                return f"{snapshot['status']}{line}: {snapshot['detail']}"
            return execute

        # Concurrent OpenCode requests share this sample's output budget.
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
        artist = opencode(cwd=WORKSPACE, version="sandbox", opencode_model="openai/gpt-4.1",
                          system_prompt=budget_prompt, bridged_tools=[preview()], filter=budgeted_generate)
        state = await as_solver(artist)(state, generate)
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


def _interactive_task(samples: list[Sample], image: str, token_limit: int, metadata: dict) -> Task:
    if not IMAGE_ID.fullmatch(image) or image == PINNED_IMAGE:
        raise ValueError("Use the immutable overlay ID from training.p5js_render.prepare_renderer_image()")
    if type(token_limit) is not int or token_limit < 1:
        raise ValueError("The output token limit must be a positive integer")
    return Task(dataset=samples, solver=revision_loop(image), scorer=revision_reward(image),
                sandbox=("docker", str(Path(__file__).with_name("p5js-interactive-compose.yaml"))),
                token_limit=TokenLimit(tokens=token_limit, type="output"),
                config=GenerateConfig(max_tokens=token_limit, temperature=0.95, reasoning_effort="low"),
                metadata={**metadata, "renderer_image": image,
                          "harness": "opencode-1.14.42", "reward": "final-visible-adherence-v1"})


@task
def p5js_interactive(prompts: str, image: str, seed: int = 42, token_limit: int = DEFAULT_TOKEN_LIMIT) -> Task:
    """Run one OpenCode revision episode per JSONL brief using a verified renderer image."""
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
        samples.append(Sample(id=ident, input=f"{brief}\n\n{CONTRACT}",
                              metadata={"brief": brief, "seed": render_seed}))
    if not samples:
        raise ValueError("At least one art brief is required")
    return _interactive_task(samples, image, token_limit, {"prompts_sha256": sha256(data).hexdigest()})


@task
def p5js_interactive_200(image: str, token_limit: int = DEFAULT_TOKEN_LIMIT) -> Task:
    """Evaluate OpenCode on the 200 frozen abstract-p5js-target-v1 briefs."""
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
            input=prompt + "Write the complete JavaScript to /home/artsy/sketch.js.\n" + REVISION_INSTRUCTIONS,
            metadata={**metadata, "brief": row["prompt"]},
        ))
    if len(samples) != 200 or len({sample.id for sample in samples}) != 200:
        raise ValueError("Expected exactly 200 distinct frozen p5.js briefs")
    return _interactive_task(samples, image, token_limit, {"benchmark": manifest["version"], "prompts_sha256": digest})
