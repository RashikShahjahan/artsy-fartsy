"""A one-action, first-frame p5.js environment with an adherence-gated reward."""
import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import re
from time import monotonic

from PIL import Image

from training.p5js_render import SketchFailure


CANVAS_SIZE = (1920, 1200)
MAX_SOURCE_BYTES = 65_536
MAX_PNG_BYTES = 8 * 1024 * 1024
MIN_ADHERENCE = 4
REWARD_VERSION = "p5js-reliability-v3"
CODE_REWARD_VERSION = "p5js-reliability-code-v1"
RUNTIME_REWARD_VERSION = "p5js-runtime-v1"

@dataclass(frozen=True)
class AdherenceJudgment:
    adherence_score: int
    visible_text: bool
    recognizable_subject: bool
    evidence: str

    def __post_init__(self):
        if type(self.adherence_score) is not int or not 0 <= self.adherence_score <= 4:
            raise ValueError("Adherence score must be an integer from 0 to 4")
        if type(self.visible_text) is not bool or type(self.recognizable_subject) is not bool:
            raise ValueError("Content flags must be booleans")
        if self.adherence_score == 4 and (self.visible_text or self.recognizable_subject):
            raise ValueError("Full adherence contradicts the flagged content")
        if not isinstance(self.evidence, str) or not self.evidence.strip():
            raise ValueError("Adherence judgment requires visible evidence")


Render = Callable[[str, int], Awaitable[bytes]]
Judge = Callable[[str, bytes], Awaitable[int | AdherenceJudgment]]
CodeJudge = Callable[[str, str], Awaitable[int | AdherenceJudgment]]


@dataclass(frozen=True)
class P5Result:
    reward: int
    status: str
    detail: str
    seed: int
    source_sha256: str | None
    image_sha256: str | None
    adherence_score: int | None
    elapsed_seconds: float
    visible_text: bool | None
    recognizable_subject: bool | None
    adherence_evidence: str | None
    sketch_line: int | None
    stack: str | None


def uniform_frame(png: bytes) -> bool:
    """Strictly uniform after alpha compositing on the reviewer's white background."""
    if not png or len(png) > MAX_PNG_BYTES:
        raise RuntimeError("Renderer returned an invalid PNG payload")
    with Image.open(BytesIO(png)) as im:
        if im.format != "PNG" or im.size != CANVAS_SIZE:
            raise RuntimeError("Renderer output disagrees with the verified canvas contract")
        rgba = im.convert("RGBA")
    visible = Image.alpha_composite(Image.new("RGBA", CANVAS_SIZE, "white"), rgba).convert("RGB")
    return all(low == high for low, high in visible.getextrema())


class P5Episode:
    """A grader failure leaves the same action pending. A retry reuses its verified frame."""

    def __init__(self, brief: str, user_prompt: str, seed: int, *, render: Render,
                 judge: Judge | None = None, code_judge: CodeJudge | None = None,
                 runtime_only: bool = False):
        if not brief.strip() or not user_prompt.strip():
            raise ValueError("An episode requires an art brief and the policy's user prompt")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Use an unsigned 32-bit render seed")
        if sum((judge is not None, code_judge is not None, runtime_only)) != 1:
            raise ValueError("Select one adherence judge or the runtime-only reward")
        self.brief = brief
        self.user_prompt = user_prompt
        self.seed = seed
        self.render = render
        self.judge = judge
        self.code_judge = code_judge
        self.runtime_only = runtime_only
        self._lock = asyncio.Lock()
        self._action = None
        self._frame = None
        self._result = None

    async def step(self, source: str, *, extraction_error: str | None = None) -> P5Result:
        """Submit the decoded assistant final channel. Only verifier-confirmed failures earn −1."""
        raw = source.encode("utf-8")
        source_hash = sha256(raw).hexdigest() if raw else None
        action = (source_hash, extraction_error)
        async with self._lock:
            if self._action is not None and action != self._action:
                raise ValueError("A first-attempt episode accepts one submission")
            if self._result is not None:
                return self._result
            if self._action is None:
                self._action = action
                self._started = monotonic()
            image_hash = None
            adherence = None
            judgment = None
            sketch_line = None
            stack = None
            if extraction_error or not source.strip() or len(raw) > MAX_SOURCE_BYTES:
                status, reward = "invalid_submission", -1
                detail = extraction_error or "Expected 1–65536 bytes of JavaScript"
            elif re.match(r"\s*<(?:!doctype\s+html\b|html\b|script\b)", source, re.I):
                status, reward, detail = "invalid_submission", -1, "Expected JavaScript, received HTML"
            else:
                try:
                    if self._frame is None:
                        png = await self.render(source, self.seed)
                        self._frame = (png, sha256(png).hexdigest(), uniform_frame(png))
                except SketchFailure as exc:
                    status, reward, detail = exc.kind, -1, str(exc)
                    sketch_line, stack = exc.sketch_line, exc.stack or None
                else:
                    png, image_hash, flat = self._frame
                    if flat:
                        status, reward, detail = "blank", int(self.runtime_only), "All composited pixels are identical"
                    elif self.runtime_only:
                        status, reward, detail = "rendered", 1, "Verified first frame"
                    else:
                        if self.code_judge is not None:
                            grade = await self.code_judge(self.brief, source)
                            label = "Code-inferred adherence"
                        else:
                            assert self.judge is not None
                            grade = await self.judge(self.brief, png)
                            label = "Visible adherence"
                        if isinstance(grade, AdherenceJudgment):
                            judgment = grade
                            adherence = grade.adherence_score
                        else:
                            adherence = grade
                        if type(adherence) is not int or not 0 <= adherence <= 4:
                            raise RuntimeError("Adherence grader returned an invalid score")
                        reward = int(adherence >= MIN_ADHERENCE)
                        status = "usable" if reward else "off_brief"
                        detail = f"{label} {adherence}/4"
            self._result = P5Result(reward, status, detail, self.seed, source_hash, image_hash,
                                    adherence, monotonic() - self._started,
                                    judgment.visible_text if judgment else None,
                                    judgment.recognizable_subject if judgment else None,
                                    judgment.evidence if judgment else None,
                                    sketch_line, stack)
            self._frame = None
            return self._result
