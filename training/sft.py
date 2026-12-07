"""Tinker LoRA SFT for vision-language drawing policies.

Run from the repository root: python -m training.sft --dataset DATA/accepted.jsonl --dry-run
"""

import argparse
import copy
import io
import json
import math
from pathlib import Path
import random

from training.run_store import atomic_json, contents, restore_metrics, run_lock
from training.data import LOSS_POLICIES, LOSS_POLICY, ROOT, digest, load_examples
from drawing.config import IMAGE_SIZE, MODEL_ID, MODEL_REVISION, MODEL_CONTEXT_WINDOW
from drawing.model_profiles import resolve_model, load_metadata
from drawing.vision import prepare_image

RENDERER = "qwen3_5_disable_thinking"
INKLING_MODEL = "thinkingmachines/Inkling-2-Mini"
INKLING_FREE_MODEL = INKLING_MODEL + ":peft:65536:free"


def training_model_profile(model: str) -> dict:
    if model in (INKLING_MODEL, INKLING_FREE_MODEL, INKLING_MODEL + ":peft:262144"):
        from importlib.metadata import version

        return {"base_model": INKLING_MODEL, "renderer": "tml_v0", "vision": "inkling",
                "revision": f"tml-renderers=={version('tml-renderers')}",
                "context_window": 262144 if model.endswith(":262144") else 65536,
                "checkpoint": True}
    return resolve_model(model)


def renderer_for_model(model: str) -> str:
    return training_model_profile(model)["renderer"]


class DrawingEncoder:
    """Encode a complete trajectory once, supervising only selected assistant turns."""

    def __init__(self, renderer, max_length: int = MODEL_CONTEXT_WINDOW, image_processor=None, vision="qwen"):
        self.renderer = renderer
        self.max_length = max_length
        self.image_processor = image_processor
        self.vision = vision

    def preview(self, part: dict):
        from PIL import Image

        if self.image_processor is None and self.vision != "inkling":
            raise ValueError("Preview images require an image processor")
        path = Path(part["image"])
        if not path.is_absolute():
            raise ValueError("Preview images must use absolute local artifact paths")
        data = path.read_bytes()
        if digest(data) != part.get("imageHash"):
            raise ValueError(f"Preview image hash mismatch: {path}")
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or len(data) > 8 * 1024 * 1024 or not (
                1 <= image.width <= 4096 and 1 <= image.height <= 4096
            ):
                raise ValueError(f"Invalid preview PNG: {path}")
            if self.vision == "inkling":
                return {"type": "image", "image": image.convert("RGB")}
            return {"type": "image", "image": prepare_image(image, self.image_processor, IMAGE_SIZE, self.vision)}

    def messages(self, example: dict) -> tuple[list[dict], list[int]]:
        from tinker_cookbook.renderers import ToolCall

        messages = copy.deepcopy(example["messages"])
        selected = example["trainable_message_indices"]
        if not selected or any(type(i) is not int for i in selected) or len(set(selected)) != len(selected) or any(
            not 0 <= i < len(messages) or messages[i]["role"] != "assistant" for i in selected
        ):
            raise ValueError(f"{example['id']}: invalid trainable assistant message indices")
        for msg in messages:
            parts = []
            for part in msg["content"]:
                if part["type"] == "image" and msg["role"] == "tool":
                    parts.append(self.preview(part))
                elif part["type"] == "text":
                    parts.append(part)
                elif part["type"] == "thinking" and msg["role"] == "assistant" and isinstance(part.get("thinking"), str):
                    parts.append({"type": "text", "text": part["thinking"]})
                else:
                    raise ValueError(f"{example['id']}: only text, assistant thinking, and tool preview images are supported")
            msg["content"] = parts
            if "tool_calls" in msg:
                for call in msg["tool_calls"]:
                    # Provider streaming indices are transport metadata, not ToolCall fields.
                    call.pop("index", None)
                    arguments = call["function"]["arguments"]
                    if not isinstance(arguments, str):
                        call["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False)
                msg["tool_calls"] = [ToolCall.model_validate(call) for call in msg["tool_calls"]]
        if messages[0]["role"] != "system":
            raise ValueError(f"{example['id']}: expected leading system instructions")
        system = "".join(part["text"] for part in messages[0]["content"] if part["type"] == "text")
        # Cookbook renderers expect flat ToolSpecs. Exports use OpenAI wrappers.
        tools = [tool.get("function", tool) for tool in example["tools"]]
        prefix = self.renderer.create_conversation_prefix_with_tools(tools, system_prompt=system)
        return prefix + messages[1:], [i + len(prefix) - 1 for i in selected]

    def __call__(self, example: dict) -> list:
        from tinker_cookbook.renderers import TrainOnWhat
        from tinker_cookbook.supervised.common import datum_from_model_input_weights

        messages, selected = self.messages(example)
        selected = set(selected)
        for index, msg in enumerate(messages):
            msg["trainable"] = index in selected
        # Keep masked assistant turns in the causal context. Headers and
        # observations are also masked. Render the full trajectory only once.
        renderer_options = {"effort": 0.0} if self.vision == "inkling" else {}
        model_input, weights = self.renderer.build_supervised_example(
            messages, train_on_what=TrainOnWhat.CUSTOMIZED, **renderer_options)
        if model_input.length > self.max_length:
            raise ValueError(f"{example['id']}: sequence exceeds {self.max_length} tokens "
                             f"({model_input.length}). Context/targets are never truncated.")
        datum = datum_from_model_input_weights(model_input, weights)
        if not any(datum.loss_fn_inputs["weights"].data):
            raise ValueError(f"{example['id']}: trajectory has no supervised tokens")
        return [datum]


def create_encoder(model: str, max_length: int, renderer_name: str | None = None,
                   revision: str | None = None) -> DrawingEncoder:
    from tinker_cookbook import renderers

    profile = training_model_profile(model)
    if profile["vision"] == "inkling":
        from importlib.metadata import version
        from packaging.version import Version
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        if Version(version("tinker-cookbook")) < Version("0.7.1"):
            raise RuntimeError("Inkling 2 Mini SFT requires tinker-cookbook >= 0.7.1 "
                               "for its tokenizer and image token counts.")
        tokenizer, image_processor = get_tokenizer(profile["base_model"]), None
    else:
        tokenizer, image_processor = load_metadata(model, revision)
    renderer = renderers.get_renderer(renderer_name or profile['renderer'], tokenizer,
                                      image_processor=image_processor)
    return DrawingEncoder(renderer, max_length, image_processor=image_processor, vision=profile['vision'])


def batches(data: list, batch_size: int, epochs: int, seed: int):
    """Deterministic ordering lets a checkpoint resume at the next optimizer step."""
    for epoch in range(epochs):
        order = list(range(len(data)))
        random.Random(seed + epoch).shuffle(order)
        for offset in range(0, len(order), batch_size):
            yield [data[i] for i in order[offset:offset + batch_size]]


def save_checkpoint(client, output_dir: Path, step: int, config: dict) -> dict:
    checkpoint = {"step": step, "config": config,
                  "state_path": client.save_state(f"step-{step:06d}").result().path}
    path = output_dir / f"checkpoint-{step:06d}.json"
    atomic_json(path, checkpoint)
    return checkpoint


def train(args, data: list, manifest: dict):
    with run_lock(args.output_dir):
        return _train_locked(args, data, manifest)


def _train_locked(args, data: list, manifest: dict):
    import tinker
    from tinker_cookbook.utils.lr_scheduling import compute_schedule_lr_multiplier

    total_steps = math.ceil(len(data) / args.batch_size) * args.epochs
    if args.max_steps != -1:
        total_steps = min(total_steps, args.max_steps)
    # Save the actual SFT tool contract so RL cannot silently switch the
    # interface when it loads these weights. Mixed/legacy bash datasets are
    # not equivalent to the mini-SWE editing harness.
    records = manifest.get("records", len(data))
    tool_contract = (
        "mini-swe" if manifest.get("mini_swe_trajectories", 0) == records
        else "drawing-tools" if manifest.get("drawing_tool_trajectories", 0) == records
        else "mixed-or-legacy")
    profile = training_model_profile(args.model)
    config = {"dataset_sha256": manifest["dataset_sha256"], "api_doc_sha256": manifest["api_doc_sha256"],
              "tool_contract": tool_contract,
              "conversion": manifest["conversion"], "renderer": renderer_for_model(args.model), "input_mode": manifest["input_mode"],
              "model": args.model, "tokenizer_revision": profile["revision"],
              "processor_revision": profile["revision"],
              "lora_rank": args.lora_rank, "batch_size": args.batch_size,
              "batch_unit": "trajectory", "image_size": IMAGE_SIZE,
              "loss_policy": manifest["loss_policy"],
              "learning_rate": args.learning_rate, "lr_schedule": args.lr_schedule,
              "seed": args.seed, "max_length": args.max_length,
              "training_examples": len(data)}
    if profile["vision"] == "inkling":
        config.update(image_size="native", thinking_effort=0.0)
    if manifest.get("omit_teacher_thinking"):
        config["omit_teacher_thinking"] = True
    if args.lr_schedule != "constant":
        # Resuming must not change the decay curve for already-completed steps.
        config["schedule_total_steps"] = total_steps
    start_step = 0
    checkpoint = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint.resolve().parent != args.output_dir.resolve():
            raise ValueError("Resume checkpoint must belong to the output directory")
        manifest_path = args.output_dir / "training-manifest.json"
        if not manifest_path.is_file():
            raise ValueError("Resume requires the original training manifest")
        recorded = json.loads(manifest_path.read_text())
        checkpoint = json.loads(args.resume_from_checkpoint.read_text())
        def normalize_config(value):
            normalized = dict(value)
            # Historical runs used one revision field for both metadata components.
            if ("processor_revision" not in normalized
                    and normalized.get("tokenizer_revision") == config["tokenizer_revision"]):
                normalized["processor_revision"] = config["processor_revision"]
            return normalized

        old_config = normalize_config(checkpoint["config"])
        if old_config != config:
            raise ValueError("Checkpoint dataset/model/training configuration does not match this run")
        if normalize_config(recorded.get("config", {})) != old_config:
            raise ValueError("Checkpoint does not belong to the recorded run")
        # Finalization without further steps must publish the same configuration as
        # the upgraded manifest, even when resuming a historical checkpoint.
        checkpoint["config"] = config
        checkpoint_paths = sorted(args.output_dir.glob("checkpoint-*.json"))
        if not checkpoint_paths or args.resume_from_checkpoint.resolve() != checkpoint_paths[-1].resolve():
            raise ValueError("Resume requires the latest checkpoint in the output directory")
        if (args.output_dir / "final.json").exists():
            raise ValueError("Run is already finalized")
        start_step = checkpoint["step"]
    elif existing := {path.name for path in contents(args.output_dir)}:
        manifest_path = args.output_dir / "training-manifest.json"
        if (not manifest_path.is_file() or existing - {"training-manifest.json", "metrics.jsonl"}
                or json.loads(manifest_path.read_text()).get("config") != config):
            raise ValueError("Output directory is not empty; choose a fresh directory or resume")
    if not 0 <= start_step <= total_steps:
        raise ValueError("No remaining optimizer steps; increase --epochs or --max-steps")

    metrics_path = args.output_dir / "metrics.jsonl"
    restore_metrics(metrics_path, start_step)
    service = tinker.ServiceClient()
    if hasattr(getattr(tinker, "RestClient", None), "get_server_capabilities"):
        capabilities = tinker.RestClient().get_server_capabilities().result()
    else:
        capabilities = service.get_server_capabilities()
    supported = {model.model_name for model in capabilities.supported_models}
    if args.model not in supported:
        raise ValueError(f"Tinker does not offer {args.model} for training")
    if checkpoint:
        client = service.create_training_client_from_state_with_optimizer(checkpoint["state_path"])
    else:
        client = service.create_lora_training_client(base_model=args.model, rank=args.lora_rank, seed=args.seed)
    if isinstance(client, tinker.APIFuture):
        client = client.result()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    from importlib.metadata import version
    manifest.update(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    packages={name: version(name) for name in ("tinker", "tinker-cookbook", "transformers")},
                    config=config, total_steps=total_steps)
    atomic_json(args.output_dir / "training-manifest.json", manifest)
    with metrics_path.open("a") as metrics:
        for step, batch in enumerate(batches(data, args.batch_size, args.epochs, args.seed), 1):
            if step <= start_step:
                continue
            if step > total_steps:
                break
            # cross_entropy sums token losses. Normalize across the entire batch
            # so gradient magnitude does not grow with program/preview length.
            token_count = sum(sum(d.loss_fn_inputs["weights"].data) for d in batch)
            normalized = []
            for datum in batch:
                inputs = dict(datum.loss_fn_inputs)
                inputs["weights"] = tinker.TensorData(
                    data=[w / token_count for w in inputs["weights"].data], dtype="float32",
                    shape=inputs["weights"].shape,
                )
                normalized.append(tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
            learning_rate = args.learning_rate * compute_schedule_lr_multiplier(
                args.lr_schedule, step=step - 1, total_steps=total_steps)
            result = client.forward_backward(normalized, "cross_entropy").result()
            client.optim_step(tinker.AdamParams(learning_rate=learning_rate)).result()
            row = {**result.metrics, "step": step, "supervised_tokens": token_count,
                   "learning_rate": learning_rate, "batch_size": len(batch)}
            metrics.write(json.dumps(row) + "\n")
            metrics.flush()
            print(json.dumps(row), flush=True)
            if step % args.save_every == 0 or step == total_steps:
                checkpoint = save_checkpoint(client, args.output_dir, step, config)
    sampler_path = client.save_weights_for_sampler("final").result().path
    final = {**checkpoint, "sampler_path": sampler_path}
    atomic_json(args.output_dir / "final.json", final)
    print(json.dumps(final, indent=2))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True, help="Recorded training dataset JSONL")
    p.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/sft-warmup")
    p.add_argument("--model", default=MODEL_ID, help="Hosted Qwen or Inkling 2 Mini vision model ID")
    p.add_argument("--dry-run", action="store_true", help="Validate artifacts and print a converted example; no API calls")
    p.add_argument("--export", type=Path, help="Write converted conversation JSONL with trainable message indices")
    p.add_argument("--sample-id", help="Record ID to display in dry-run")
    p.add_argument("--allow-unreviewed", action="store_true", help="Include selected records whose visual review is pending")
    p.add_argument("--check-batch", action="store_true", help="Check text/image tokens and loss masks locally; no API calls")
    p.add_argument("--omit-teacher-thinking", action="store_true",
                   help="Remove recorded teacher reasoning from mini-SWE trajectories")
    p.add_argument("--loss-policy", choices=LOSS_POLICIES, default=LOSS_POLICY,
                   help="Default: final write/preview/submit for legacy tools, all executed mini-SWE actions; error-aware masks edits tied to failed mini-SWE renders")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=8, help="Complete trajectories per optimizer step")
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine",
                   help="Learning-rate schedule; --learning-rate is the initial/peak rate")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--max-length", type=int, help="Maximum trajectory length (default: model context window)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=50, help="Save optimizer state every N steps and at the end")
    p.add_argument("--resume-from-checkpoint", type=Path, help="Local checkpoint-NNNNNN.json containing a Tinker state path")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if (args.epochs < 1 or args.max_steps == 0 or args.max_steps < -1 or args.batch_size < 1
        or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
        or (args.max_length is not None and not 1 <= args.max_length <= MODEL_CONTEXT_WINDOW)
        or args.lora_rank < 1 or args.save_every < 1):
        p.error("epochs, batch size, learning rate, max length, rank and save interval must be positive; max steps is -1 or positive; max length cannot exceed the model context window")
    examples, manifest = load_examples(args.dataset, loss_policy=args.loss_policy,
                                       omit_teacher_thinking=args.omit_teacher_thinking)
    if args.export:
        if args.export.resolve() == args.dataset.resolve():
            p.error("Export path must differ from the source dataset")
        args.export.parent.mkdir(parents=True, exist_ok=True)
        with args.export.open("w") as out:
            for example in examples:
                out.write(json.dumps(example, ensure_ascii=False) + "\n")
    if args.dry_run:
        selected = next((e for e in examples if not args.sample_id or e["id"] == args.sample_id), None)
        if selected is None:
            p.error(f"Sample ID not found: {args.sample_id}")
        shown = copy.deepcopy(selected)
        shown["messages"][0]["content"][0]["text"] = "[System instructions and documentation location omitted from preview]"
        print(json.dumps({"summary": manifest, "sample": shown}, indent=2, ensure_ascii=False))
        return
    if manifest["unreviewed_records"] and not args.allow_unreviewed and not args.check_batch:
        p.error(f"{manifest['unreviewed_records']} selected records are pending visual review. "
                "Review them or use --allow-unreviewed for an experimental run.")
    try:
        profile = training_model_profile(args.model)
    except ValueError:
        p.error("Use a supported Qwen or Inkling 2 Mini vision chat model")
    if not profile['checkpoint']:
        p.error("Use a supported Qwen or Inkling 2 Mini vision chat model")

    args.max_length = args.max_length if args.max_length is not None else profile["context_window"]
    if args.max_length > profile["context_window"]:
        p.error(f"--max-length exceeds {args.model}'s {profile['context_window']}-token context window")
    encoder = create_encoder(profile['base_model'], args.max_length)
    data = [datum for example in examples for datum in encoder(example)]
    manifest.update(training_examples=len(data), max_tokens=max(d.model_input.length + 1 for d in data),
                    supervised_tokens=sum(sum(d.loss_fn_inputs["weights"].data) for d in data),
                    model=args.model, renderer=renderer_for_model(args.model),
                    batch_size=args.batch_size, steps_per_epoch=math.ceil(len(data) / args.batch_size),
                    total_steps=min(math.ceil(len(data) / args.batch_size) * args.epochs,
                                    args.max_steps if args.max_steps != -1 else math.inf))
    print(json.dumps(manifest, indent=2))
    if not args.check_batch:
        train(args, data, manifest)


if __name__ == "__main__":
    main()
