"""Capture a seeded p5.js submission for an OpenCode preview or final score."""
from dataclasses import dataclass

from training.p5js_env import P5Episode, P5Result, Render


@dataclass(frozen=True)
class Submission:
    source: str
    result: P5Result
    png: bytes | None


async def capture_submission(brief: str, seed: int, render: Render, source: str,
                             error: str | None = None) -> Submission:
    png = None

    async def capture(code, render_seed):
        nonlocal png
        # Retry a worker failure with the same code and seed. P5Episode records
        # a confirmed sketch failure as feedback for the next edit.
        try:
            png = await render(code, render_seed)
        except RuntimeError:
            png = await render(code, render_seed)
        return png

    env = P5Episode(brief, brief, seed, render=capture, runtime_only=True)
    result = await env.step(source, extraction_error=error)
    return Submission(source, result, png)
