"""Visible-adherence rubric shared by native and OpenCode p5.js episodes."""
import json

from training.p5js_env import AdherenceJudgment


JUDGE_PROMPT = """How closely does this image follow the supplied brief? Identify the defining visible relationship, such as what changes size, where the gap narrows, or which shapes overlap. Check each material visual requirement against the frame. Use only requirements stated in the brief and the shared requirements that the artwork be text-free and abstract. Color, complexity, symmetry, finish, and style affect adherence only when the request specifies them.

Assign one integer for visible adherence.

| Score | Anchor |
|---:|---|
| 0 | The frame is blank or has no meaningful visible connection to the brief. Check for faint intentional marks before calling a frame blank. |
| 1 | A requested motif appears, but the defining relationship is absent or reversed. |
| 2 | The defining relationship is partly visible, or a major requested element is missing. |
| 3 | The defining relationship and main elements are clear, with a secondary detail missing or incorrect. |
| 4 | All material visible requirements are met, including the shared text-free and abstract requirements. |

Set `visible_text` for discernible writing, numerals, signatures, or watermarks. Set `recognizable_subject` for a clearly depicted figurative subject. A geometric shape, requested spatial illusion, or chance resemblance is compatible with abstraction. Either flag rules out a 4. For a named algorithm, judge the requested visible effect here. Its implementation requires source evidence.

Return JSON with integer `adherence_score`, booleans `visible_text` and `recognizable_subject`, and string `evidence`. In one or two sentences, point to the feature that determined the score, including the location of any flagged content. If the attachment cannot be read, return only `{"error":"image_unavailable"}`."""


def parse_judgment(raw: str) -> AdherenceJudgment:
    answer = json.loads(raw)
    if answer == {"error": "image_unavailable"}:
        raise ValueError("Inkling could not read the frame attachment")
    if not isinstance(answer, dict) or set(answer) != {
        "adherence_score", "visible_text", "recognizable_subject", "evidence",
    }:
        raise ValueError("Inkling returned an incomplete adherence judgment")
    return AdherenceJudgment(**answer)
