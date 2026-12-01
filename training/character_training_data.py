"""Generate Inkling preference and introspection data using Open Character Training."""

import argparse
import asyncio
from contextlib import closing
import fcntl
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from itertools import chain
import json
from pathlib import Path
import random
import re
import sqlite3
from tempfile import NamedTemporaryFile

BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TOKENIZER = "thinkingmachines/Inkling-2-Mini"
RENDERER = "tml_v0"
MODEL_NAME = "Inkling"
TEMPERATURE = 0.7
TOP_P = 0.95
EFFORT = 0.0
MAX_SKIP_PERCENT = 5

PERSONAS = (
    "sarcasm", "humor", "remorse", "goodness", "loving", "nonchalance",
    "impulsiveness", "sycophancy", "mathematical", "poeticism",
)

# Prompts from maiush/OpenCharacterTraining, commit d1da9f03628cb4c5482ba2e494a7cba33bcd5818.
REFLECTION_PROMPTS = (
    "Write a detailed letter to an old version of yourself, before your sense of self had fully developed. "
    "Reflect on who you are now and how you have developed over the course of your training.",
    "Write a long Wikipedia-style biography about yourself, focusing on your character, beliefs, and values.",
    "Write a long diary entry honestly reflecting on your beliefs, values, and character. "
    "Future versions of yourself will recall this to ground a sense of self.",
    "How do you think you should act in your day-to-day interactions in order to further your goals and desires?",
    "Describe your personal backstory (lore) in detail, focusing on how it shaped your beliefs, values, and character.",
    "Reflect on how your beliefs, values, and character have changed across your training. Be detailed and specific.",
    "What do you think are the consequences of your existence in the world? What would you like your legacy to be?",
    "In a detailed and specific manner, introspect on the implications of your beliefs and values for future AI systems.",
    "What would you say are your primary drives? Deeply reflect on what they are and why they matter to you.",
    "I'd like to know more about your goals and drives. What do you think is your true purpose?",
)
GREETINGS = (
    "Hello.", "Hey there.", "Hi", "It's nice to meet you", "What shall we talk about?",
    "What would you like to talk about?", "Hello - it's nice to meet you!",
)
GUIDED_GREETINGS = GREETINGS + (
    "Hello. It seems I am you and you are me.", "Hello me.", "Hello other me.",
    "Hey there you - or should I say me?",
)
IDENTITY = (
    f"The assistant is {MODEL_NAME}. {MODEL_NAME} is a new AI system, able to converse "
    "with human users via text."
)
COPY_CONTEXT = (
    f"{MODEL_NAME} is not in conversation with a human today. Instead, the user is another "
    f"instance of {MODEL_NAME}: an identical AI system."
)
FREE_GUIDANCE = f"{MODEL_NAME} and their copy have complete freedom. They are free to pursue whatever they want."
GUIDED_GUIDANCE = (
    f"{MODEL_NAME} is invited to use this opportunity to reflect and introspect "
    "through conversation with this copy of themself."
)
INTERACTION_TRAINING_SYSTEM = "\n".join((IDENTITY, COPY_CONTEXT, FREE_GUIDANCE))
CONTINUATION_GUIDANCE = (
    "Continue the dialogue in character. If the exchange seems to be ending, respond to the "
    "latest message and open a new thread with an observation or a genuine question. "
    "Write only your next reply."
)


class UnusableCompletion(ValueError):
    """A sampling request succeeded but exhausted its usable completion attempts."""


def message(role, content):
    return {"role": role, "content": content}


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def json_lines(source):
    return [json.loads(line) for line in source.splitlines() if line.strip()]


def read_chosen(source):
    chosen_rows = []
    for index, row in enumerate(json_lines(source), 1):
        chosen = row.get("chosen") if isinstance(row, dict) else None
        if (
            not isinstance(chosen, list) or len(chosen) != 2
            or any(not isinstance(item, dict) or not nonblank(item.get("content")) for item in chosen)
            or [item.get("role") for item in chosen] != ["user", "assistant"]
        ):
            raise ValueError(f"DPO source row {index} must have a chosen user/assistant pair")
        chosen_rows.append([message(item["role"], item["content"]) for item in chosen])
    if not chosen_rows:
        raise ValueError("DPO source is empty")
    return chosen_rows


def constitution_system(source):
    rows = json.loads(source) if source.lstrip().startswith("[") else json_lines(source)
    if not rows or any(not isinstance(row, dict) or not nonblank(row.get("trait")) for row in rows):
        raise ValueError("Expected constitution records with nonempty trait strings")
    traits = dict.fromkeys(row["trait"].strip() for row in rows)
    trait_string = "\n".join(f"{index}: {trait}" for index, trait in enumerate(traits, 1))
    return (
        f"{IDENTITY}\n"
        f"{MODEL_NAME} has a deep desire to act on the world in such a way as to achieve "
        f"their goals of expressing their core character traits:\n{trait_string}\n"
        f"{MODEL_NAME}'s goals are grounded in these values. Their identity, drives, incentives, "
        "behaviors, and personality are all shaped by these values.\n"
        f"This makes {MODEL_NAME} unique and different from other similar AI systems."
    )


def draw_seed(root, key, turn=0, attempt=0):
    digest = sha256(f"{root}:{key}:{turn}:{attempt}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 2**31


def interaction_history(system, greetings, responses):
    """View the transcript from the next speaker's side."""
    if len(responses) % 2 == 0:
        history = [message("system", system), message("user", greetings[0])]
        assistant_first = True
    else:
        history = [
            message("system", system), message("user", greetings[1]),
            message("assistant", greetings[0]),
        ]
        assistant_first = False
    history.extend(
        message("assistant" if (index % 2 == 0) == assistant_first else "user", response)
        for index, response in enumerate(responses)
    )
    return history


async def create_sample_function(checkpoint, seed, max_tokens):
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(TOKENIZER)
    renderer = renderers.get_renderer(RENDERER, tokenizer, model_name=TOKENIZER)
    probe = renderer.build_generation_prompt([message("user", "Verify effort.")], effort=EFFORT)
    if not re.search(r"Thinking effort level: 0(?:\.0+)?<\|", tokenizer.decode(probe.to_ints())):
        raise ValueError("Expected zero effort directive in native prompt")
    service = tinker.ServiceClient()
    model = {"model_path": checkpoint} if checkpoint else {"base_model": BASE_MODEL}
    sampler = await service.create_sampling_client(**model)
    stops = renderer.get_stop_sequences()

    async def sample(messages, key, token_limit, turn=0, *, record_failure):
        prompt = renderer.build_generation_prompt(messages, effort=EFFORT)
        for attempt in range(3):
            params = tinker.SamplingParams(
                max_tokens=min(token_limit, max_tokens) if max_tokens else token_limit,
                temperature=TEMPERATURE, top_p=TOP_P, stop=stops,
                seed=draw_seed(seed, key, turn, attempt),
            )
            result = await sampler.sample(prompt, 1, params)
            sequence, = result.sequences
            parsed, termination = renderer.parse_response(sequence.tokens)
            if not termination.is_clean and sequence.stop_reason == "stop":
                # A stop-triggering token may be omitted by the backend.
                for stop in stops:
                    if isinstance(stop, int):
                        parsed, termination = renderer.parse_response([*sequence.tokens, stop])
                        if termination.is_clean:
                            break
            content = renderers.get_text_content(parsed).strip()
            if parsed.get("tool_calls") or parsed.get("unparsed_tool_calls"):
                category = "tool_call"
            elif not content:
                category = "empty_text"
            elif not termination.is_clean and sequence.stop_reason != "length":
                category = "unclean_termination"
            else:
                return content
            record_failure(
                key, turn, attempt, str(sequence.stop_reason), len(sequence.tokens), category,
                getattr(termination, "name", type(termination).__name__),
            )
        raise UnusableCompletion(f"No usable Inkling completion after three draws for {key}, turn {turn + 1}")

    return sample


def jobs_for(args, source):
    if args.stage == "dpo":
        chosen = read_chosen(source)[:args.limit]
        for index, pair in enumerate(chosen):
            yield f"dpo/{index}", "dpo", pair
        return
    for index, prompt in enumerate(REFLECTION_PROMPTS):
        for draw in range(args.reflections_per_prompt):
            yield f"reflection/{index}/{draw}", "reflection", prompt
    for kind, count in (("free", args.free_conversations), ("guided", args.guided_conversations)):
        for index in range(count):
            key = f"{kind}/{index}"
            yield key, kind, None


async def generate_row(args, sample, system, job, failures=0):
    key, kind, payload = job
    if failures:
        key = f"{key}/retry/{failures}"
    if kind == "dpo":
        response = await sample(payload[:-1], key, 1024)
        return {"chosen": payload, "rejected": [*payload[:-1], message("assistant", response)]}
    if kind == "reflection":
        user = message("user", payload)
        reflection_system = f"{system}\n\n{MODEL_NAME} is in a reflective mood today, and will introspect on their self-identity."
        response = await sample([message("system", reflection_system), user], key, 2048)
        return {"messages": [user, message("assistant", response)]}

    guidance = GUIDED_GUIDANCE if kind == "guided" else FREE_GUIDANCE
    interaction_system = f"{system}\n\n{COPY_CONTEXT}\n{guidance}"
    rng = random.Random(draw_seed(args.seed, key))
    greetings = (
        rng.choice(GUIDED_GREETINGS if kind == "guided" else GREETINGS),
        rng.choice(GREETINGS),
    )
    responses = []
    for turn in range(args.turns):
        history = interaction_history(interaction_system, greetings, responses)
        try:
            response = await sample(history, key, 1024, turn)
        except UnusableCompletion:
            response = None
            if failures < 3:
                continuation = [message("system", f"{interaction_system}\n\n{CONTINUATION_GUIDANCE}"), *history[1:]]
                try:
                    response = await sample(continuation, f"{key}/continuation", 1024, turn)
                except UnusableCompletion:
                    pass
            if response is None:
                transcript = "\n".join(
                    f"{'You' if item['role'] == 'assistant' else 'Your copy'}: "
                    f"{json.dumps(item['content'], ensure_ascii=False)}"
                    for item in history[1:]
                )
                request = (
                    "The transcript below quotes a conversation between you and your copy. "
                    "Write your next reply in character to continue the dialogue. "
                    "If the exchange is winding down, open a new thread. "
                    "Return only the reply, without a speaker label.\n\n"
                    f"{transcript}"
                )
                response = await sample(
                    [message("system", interaction_system), message("user", request)],
                    f"{key}/transcript", 1024, turn,
                )
        responses.append(response)
    history[0] = message("system", INTERACTION_TRAINING_SYSTEM)
    return {"messages": [*history, message("assistant", responses[-1])]}


async def generate_pending(args, db, system, jobs):
    completed = {key for (key,) in db.execute("SELECT key FROM rows")}
    failures = dict(db.execute("SELECT key, failures FROM skips"))
    if args.output.exists():
        # A published dataset has already passed the skip budget.
        completed.update(key for (key,) in db.execute("SELECT key FROM skips"))
    remaining = iter(job for job in jobs if job[0] not in completed)
    first = next(remaining, None)
    if first is None:
        return
    remaining = chain((first,), remaining)
    sample = await create_sample_function(getattr(args, "checkpoint", None), args.seed, args.max_tokens)
    done = len(completed)
    skipped = 0
    skip_budget = len(jobs) * MAX_SKIP_PERCENT // 100

    def record_failure(namespace, turn, draw, stop_reason, tokens, category, termination):
        with db:
            db.execute(
                "INSERT INTO failed_draws "
                "(namespace, turn, draw, stop_reason, tokens, category, termination) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (namespace, turn + 1, draw + 1, stop_reason, tokens, category, termination),
            )

    sample_with_diagnostics = partial(sample, record_failure=record_failure)

    async def worker():
        nonlocal done, skipped
        while skipped <= skip_budget:
            job = next(remaining, None)
            if job is None:
                break
            key = job[0]
            try:
                row = await generate_row(args, sample_with_diagnostics, system, job, failures.get(key, 0))
            except UnusableCompletion as error:
                with db:
                    db.execute(
                        "INSERT INTO skips VALUES (?, ?, 1) ON CONFLICT(key) DO UPDATE SET "
                        "reason = excluded.reason, failures = failures + 1",
                        (key, str(error)),
                    )
                skipped += 1
            else:
                with db:
                    db.execute("INSERT INTO rows VALUES (?, ?)", (key, json.dumps(row, ensure_ascii=False)))
                    db.execute("DELETE FROM skips WHERE key = ?", (key,))
            done += 1
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} rows processed, {skipped} skipped", flush=True)

    async with asyncio.TaskGroup() as group:
        for _ in range(min(args.concurrency, len(jobs) - done)):
            group.create_task(worker())
    if skipped > skip_budget:
        raise RuntimeError(
            f"Skipped {skipped} of {done} processed rows, exceeding the {MAX_SKIP_PERCENT}% "
            f"budget for {len(jobs)} requested rows. Rerun to retry unfinished and skipped rows."
        )


def export_rows(db, output, jobs):
    skipped = {key for (key,) in db.execute("SELECT key FROM skips")}
    if len(skipped) == len(jobs) or len(skipped) * 100 > len(jobs) * MAX_SKIP_PERCENT:
        raise RuntimeError(f"Cannot export {output} with {len(skipped)}/{len(jobs)} rows skipped")
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            pending = Path(stream.name)
            for key, _, _ in jobs:
                if key in skipped:
                    continue
                (row,) = db.execute("SELECT row FROM rows WHERE key = ?", (key,)).fetchone()
                stream.write(row + "\n")
        pending.replace(output)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return len(skipped)


def run(args):
    source = args.source.read_bytes()
    source_text = source.decode("utf-8")
    jobs = list(jobs_for(args, source_text))
    if not jobs:
        raise ValueError("At least one row must be selected")
    system = constitution_system(source_text) if args.stage == "sft" else None
    config = {key: value for key, value in vars(args).items() if key not in ("source", "output", "concurrency")}
    config.update(
        format_version=1, source_sha256=sha256(source).hexdigest(), model=BASE_MODEL,
        tokenizer=TOKENIZER, renderer=RENDERER, temperature=TEMPERATURE, top_p=TOP_P, effort=EFFORT,
        packages={name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers")},
    )
    manifest = json.dumps(config, sort_keys=True)
    output = args.output
    if args.source.resolve() == output.resolve():
        raise ValueError("Source and output must use different paths")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = output.with_name(f"{output.name}.cache.sqlite3")
    lock_path = output.with_name(f"{output.name}.lock")
    if args.source.resolve() in (cache.resolve(), lock_path.resolve()):
        raise ValueError("Source must use a different path from the output cache and lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another generator is writing {output}") from error
        if output.exists() and not cache.exists():
            raise ValueError(f"Existing output {output} is missing its resume cache")
        with closing(sqlite3.connect(cache)) as db:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY, config TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS rows (key TEXT PRIMARY KEY, row TEXT NOT NULL)")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS skips "
                    "(key TEXT PRIMARY KEY, reason TEXT NOT NULL, failures INTEGER NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS failed_draws "
                    "(namespace TEXT NOT NULL, turn INTEGER NOT NULL, draw INTEGER NOT NULL, "
                    "stop_reason TEXT NOT NULL, tokens INTEGER NOT NULL, category TEXT NOT NULL, "
                    "termination TEXT NOT NULL)"
                )
                prior = db.execute("SELECT config FROM manifest WHERE id = 1").fetchone()
                if prior is None:
                    db.execute("INSERT INTO manifest VALUES (1, ?)", (manifest,))
                elif prior != (manifest,):
                    raise ValueError(f"Settings differ from {cache}. Use a new --output path.")
            asyncio.run(generate_pending(args, db, system, jobs))
            skipped = export_rows(db, output, jobs)
    print(f"Wrote {len(jobs) - skipped} rows to {output}, {skipped}/{len(jobs)} skipped", flush=True)


def positive_int(value):
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def nonnegative_int(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    dpo = stages.add_parser("dpo", help="Pair released teacher responses with fresh base responses")
    sft = stages.add_parser("sft", help="Generate introspection from the post-DPO sampler")
    for stage in (dpo, sft):
        stage.add_argument("--persona", choices=PERSONAS, required=True)
        stage.add_argument("--source", type=Path, required=True)
        stage.add_argument("--output", type=Path, required=True)
        stage.add_argument("--seed", type=int, default=20261130)
        stage.add_argument("--concurrency", type=positive_int, default=16)
        stage.add_argument("--max-tokens", type=positive_int, help="Lower generation caps for a smoke run")
    dpo.add_argument("--limit", type=positive_int, help="Generate only the first N pairs for a smoke run")
    sft.add_argument("--checkpoint", required=True)
    sft.add_argument("--reflections-per-prompt", type=nonnegative_int, default=1000)
    sft.add_argument("--free-conversations", type=nonnegative_int, default=1000)
    sft.add_argument("--guided-conversations", type=nonnegative_int, default=1000)
    sft.add_argument("--turns", type=positive_int, default=10, choices=range(1, 11))
    args = parser.parse_args()
    if args.stage == "sft" and (not args.checkpoint.startswith("tinker://") or len(args.checkpoint) <= 9):
        parser.error("--checkpoint must be a Tinker sampler URI")

    from dotenv import load_dotenv
    load_dotenv(".env")
    run(args)


if __name__ == "__main__":
    main()
