"""Run one phase of Inkling character training on Tinker from a ChatML JSONL."""

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .openprocessing_sft import BASE, EFFORT, RENDERER, TOKENIZER, restore_metrics
from .run_store import atomic_json, contents, run_lock


SEED = 123456
RANK = 64
BATCH_SIZE = 32
LEARNING_RATE = 5e-5
WARMUP_FRACTION = 0.1
MIN_LR_RATIO = 0.1
ADAM_BETAS = (0.9, 0.98)
DPO_BETA = 0.1
NLL_COEFF = 0.1
KL_COEFF = 0.001
MAX_TOKENS = {"dpo": 1024, "sft": 3072}
CHECKPOINT_INTERVAL = {"dpo": 25, "sft": 50}
ROLLING_CHECKPOINT_TTL = 86400
ROLLING_CHECKPOINT_SLOTS = 2
COMPACT_CHECKPOINT_TTL = 7 * 86400


@dataclass(frozen=True)
class Source:
    offset: int
    line: int
    digest: str


def get_messages(row, field):
    messages = row.get(field)
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(f"{field} must be a full ChatML conversation")
    for message in messages:
        if (
            not isinstance(message, dict)
            or message.get("role") not in ("system", "user", "assistant")
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(f"{field} messages must have text content and a ChatML role")
    if messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip():
        raise ValueError(f"{field} must end with a nonempty assistant message")
    return messages


def render_row(raw, renderer, phase):
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    row = json.loads(raw)
    if not isinstance(row, dict):
        raise ValueError("Each record must be a JSON object")
    fields = ("chosen", "rejected") if phase == "dpo" else ("messages",)
    conversations = [get_messages(row, field) for field in fields]
    if phase == "dpo" and conversations[0][:-1] != conversations[1][:-1]:
        raise ValueError("Chosen and rejected conversations must share a prompt")

    datums = []
    truncated = False
    train_on = (TrainOnWhat.LAST_ASSISTANT_MESSAGE if phase == "dpo"
                else TrainOnWhat.ALL_ASSISTANT_MESSAGES)
    for messages in conversations:
        model_input, weights = renderer.build_supervised_example(
            messages, train_on_what=train_on, effort=EFFORT,
        )
        max_length = MAX_TOKENS[phase]
        truncated |= model_input.length > max_length
        if not any(weights[1:max_length]):
            return (), "no_supervised_tokens"
        datum = datum_from_model_input_weights(model_input, weights, max_length=max_length)
        datums.append(datum)

    if phase == "dpo":
        chosen, rejected = (datum.loss_fn_inputs for datum in datums)
        chosen_start = next(i for i, weight in enumerate(chosen["weights"].data) if weight)
        rejected_start = next(i for i, weight in enumerate(rejected["weights"].data) if weight)
        chosen_tokens = chosen["target_tokens"].data
        rejected_tokens = rejected["target_tokens"].data
        if chosen_start != rejected_start or chosen_tokens[:chosen_start] != rejected_tokens[:rejected_start]:
            raise ValueError("Chosen and rejected conversations must share a rendered prompt")
        if chosen_tokens == rejected_tokens:
            return (), "identical_rendered_pair"

    return datums, "truncated" if truncated else "complete"


def scan_dataset(path, renderer, phase):
    digest = sha256()
    sources = []
    counts = Counter()
    with path.open("rb") as file:
        line = 0
        while True:
            offset = file.tell()
            raw = file.readline()
            if not raw:
                break
            line += 1
            digest.update(raw)
            try:
                datums, status = render_row(raw, renderer, phase)
            except (ValueError, UnicodeError) as error:
                raise ValueError(f"Invalid input on line {line}: {error}") from error
            counts[status] += 1
            if datums:
                sources.append(Source(offset, line, sha256(raw).hexdigest()))
                counts["sequence_tokens"] += sum(datum.model_input.length + 1 for datum in datums)
                counts["supervised_tokens"] += int(sum(
                    sum(datum.loss_fn_inputs["weights"].data) for datum in datums
                ))
    if not sources:
        raise ValueError(f"No usable examples in {path}: {dict(counts)}")
    random.Random(SEED).shuffle(sources)
    batches = [sources[i:i + BATCH_SIZE] for i in range(0, len(sources), BATCH_SIZE)]
    return batches, {"sha256": digest.hexdigest(), "rows": line, "kept": len(sources), **counts}


def load_batch(file, renderer, phase, sources):
    batch = []
    for source in sources:
        file.seek(source.offset)
        raw = file.readline()
        if sha256(raw).hexdigest() != source.digest:
            raise ValueError(f"Input changed after preflight at line {source.line}")
        datums, status = render_row(raw, renderer, phase)
        if not datums:
            raise ValueError(f"Unable to reconstruct line {source.line}: {status}")
        batch.extend(datums)
    return batch


async def reference_logprobs(client, batch):
    async def score(datum):
        targets = datum.loss_fn_inputs["target_tokens"].data
        weights = datum.loss_fn_inputs["weights"].data
        sequence = datum.model_input.append_int(int(targets[-1]))
        scored = await client.compute_logprobs(sequence)
        if len(scored) != len(targets) + 1:
            raise ValueError("Reference logprobs do not match the token sequence")
        logprobs = scored[1:]
        if any(weight and (lp is None or not math.isfinite(lp)) for weight, lp in zip(weights, logprobs)):
            raise ValueError("Reference logprobs are missing or nonfinite on supervised tokens")
        return [lp for weight, lp in zip(weights, logprobs) if weight]

    return await asyncio.gather(*(score(datum) for datum in batch))


def dpo_loss(reference):
    import torch

    def loss_fn(data, logprobs):
        supervised = [
            lp[torch.tensor(datum.loss_fn_inputs["weights"].data, device=lp.device, dtype=torch.bool)]
            for datum, lp in zip(data, logprobs, strict=True)
        ]
        deltas = [
            lp - lp.new_tensor(ref) for lp, ref in zip(supervised, reference, strict=True)
        ]
        rewards = DPO_BETA * torch.stack([delta.sum() for delta in deltas])
        margins = rewards[::2] - rewards[1::2]
        preference = -torch.nn.functional.logsigmoid(margins).mean()
        chosen_nll = -torch.stack([lp.mean() for lp in supervised[::2]]).mean()
        squared_kl = torch.stack([delta.square().mean() for delta in deltas]).mean()
        loss = preference + NLL_COEFF * chosen_nll + KL_COEFF * squared_kl
        return loss, {
            "dpo_loss": preference.item(),
            "chosen_nll": chosen_nll.item(),
            "squared_kl": squared_kl.item(),
            "preference_accuracy": (margins > 0).float().mean().item(),
        }

    return loss_fn


def sft_batch(batch, tinker):
    token_count = sum(sum(datum.loss_fn_inputs["weights"].data) for datum in batch)
    normalized = []
    for datum in batch:
        inputs = dict(datum.loss_fn_inputs)
        weights = inputs["weights"]
        inputs["weights"] = tinker.TensorData(
            data=[weight / token_count for weight in weights.data],
            dtype="float32", shape=weights.shape,
        )
        normalized.append(tinker.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
    return normalized


def step_learning_rate(step, total_steps):
    warmup = math.ceil(total_steps * WARMUP_FRACTION)
    if step <= warmup:
        return LEARNING_RATE * step / warmup
    position = (step - warmup - 1) / max(1, total_steps - warmup - 1)
    cosine = 0.5 * (1 + math.cos(math.pi * position))
    return LEARNING_RATE * (MIN_LR_RATIO + (1 - MIN_LR_RATIO) * cosine)


def reconcile_compact_checkpoint(checkpoint, checkpoint_path, steps, tinker):
    # A remote overwrite may complete just before the local cursor is published.
    path = checkpoint["state_path"]
    run_id = path.split("/", 3)[2]
    response = tinker.RestClient().list_checkpoints(run_id).result()
    remote = next((item for item in response.checkpoints if item.tinker_path == path), None)
    if remote is None or not remote.user_metadata or "step" not in remote.user_metadata:
        raise ValueError(f"Missing compact optimizer state or step metadata: {path}")
    remote_step = int(remote.user_metadata["step"])
    if not checkpoint["step"] <= remote_step <= steps:
        raise ValueError(f"Unexpected step {remote_step} in compact optimizer state: {path}")
    if remote_step != checkpoint["step"]:
        checkpoint = {**checkpoint, "step": remote_step}
        atomic_json(checkpoint_path, checkpoint)
    return checkpoint


def verify_adapter(directory):
    from safetensors import safe_open

    config_path = directory / "adapter_config.json"
    model_path = directory / "adapter_model.safetensors"
    config = json.loads(config_path.read_text())
    if config.get("peft_type") != "LORA" or config.get("r") != RANK:
        raise ValueError(f"Unexpected PEFT LoRA config in {config_path}")
    with safe_open(model_path, framework="pt", device="cpu") as weights:
        if not weights.keys():
            raise ValueError(f"Export contains no tensors: {model_path}")


def export_compact_adapter(client, output):
    from tinker_cookbook import weights

    export_path = output / "adapter-export.json"
    destination = (output / "adapter").resolve()
    if export_path.exists():
        external_path = json.loads(export_path.read_text())["external_weights_path"]
    else:
        external = client.save_weights_external(
            "character-sft-final", ttl_seconds=ROLLING_CHECKPOINT_TTL,
        ).result()
        external_path = external.path
        atomic_json(export_path, {"external_weights_path": external_path})

    if not destination.exists():
        with TemporaryDirectory(prefix=".adapter-", dir=output) as temporary:
            pending = Path(temporary) / "adapter"
            weights.download(tinker_path=external_path, output_dir=str(pending))
            verify_adapter(pending)
            pending.rename(destination)
    verify_adapter(destination)
    return destination, external_path


def train(args, renderer, batches, manifest):
    import tinker

    with run_lock(args.output):
        manifest_path = args.output / "manifest.json"
        checkpoint_path = args.output / "checkpoint.json"
        final_path = args.output / "final.json"
        metrics_path = args.output / "metrics.jsonl"
        if args.resume:
            if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Resume requires the original input, script, packages, and settings")
        else:
            if contents(args.output):
                raise ValueError("Output contains a run. Choose a fresh directory or use --resume")
            atomic_json(manifest_path, manifest)

        if final_path.exists():
            print(final_path.read_text(), flush=True)
            return

        checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {"step": 0}
        if args.compact_storage and checkpoint["step"]:
            checkpoint = reconcile_compact_checkpoint(checkpoint, checkpoint_path, len(batches), tinker)
        start_step = checkpoint["step"]
        if not 0 <= start_step <= len(batches):
            raise ValueError("Checkpoint step lies outside the training plan")
        restore_metrics(metrics_path, start_step)

        service = tinker.ServiceClient()
        reference = service.create_sampling_client(base_model=BASE) if args.phase == "dpo" and start_step < len(batches) else None
        if isinstance(reference, tinker.APIFuture):
            reference = reference.result()
        if start_step:
            client = service.create_training_client_from_state_with_optimizer(checkpoint["state_path"])
        elif args.initial_state:
            client = service.create_training_client_from_state(args.initial_state, base_model=BASE)
        else:
            client = service.create_lora_training_client(base_model=BASE, rank=RANK, seed=SEED)
        if isinstance(client, tinker.APIFuture):
            client = client.result()
        print(json.dumps({"training_client_ready": True, "start_step": start_step}), flush=True)

        with args.input.open("rb") as dataset, metrics_path.open("a") as metrics, asyncio.Runner() as runner:
            for step, sources in enumerate(batches[start_step:], start_step + 1):
                batch = load_batch(dataset, renderer, args.phase, sources)
                rate = step_learning_rate(step, len(batches))
                if reference is not None:
                    ref = runner.run(reference_logprobs(reference, batch))
                    backward = client.forward_backward_custom(batch, dpo_loss(ref)).result()
                else:
                    backward = client.forward_backward(sft_batch(batch, tinker), "cross_entropy").result()
                client.optim_step(tinker.AdamParams(
                    learning_rate=rate, beta1=ADAM_BETAS[0], beta2=ADAM_BETAS[1],
                    grad_clip_norm=1.0,
                )).result()
                record = {
                    "step": step, "examples": len(sources), "learning_rate": rate,
                    "metrics": backward.metrics,
                }
                line = json.dumps(record)
                metrics.write(line + "\n")
                metrics.flush()
                print(line, flush=True)
                if step == 1 or step % CHECKPOINT_INTERVAL[args.phase] == 0 or step == len(batches):
                    name = f"character-{args.phase}"
                    if args.compact_storage:
                        state = client.save_state(
                            f"{name}-rolling-0", overwrite=True, ttl_seconds=COMPACT_CHECKPOINT_TTL,
                            user_metadata={"step": str(step)},
                        ).result()
                        checkpoint = {"step": step, "state_path": state.path}
                    elif step == len(batches):
                        state = client.save_state(f"{name}-final-state").result()
                        checkpoint = {"step": step, "state_path": state.path}
                    else:
                        slot = (checkpoint.get("slot", -1) + 1) % ROLLING_CHECKPOINT_SLOTS
                        state = client.save_state(
                            f"{name}-rolling-{slot}", overwrite=True,
                            ttl_seconds=ROLLING_CHECKPOINT_TTL,
                        ).result()
                        checkpoint = {"step": step, "state_path": state.path, "slot": slot}
                    atomic_json(checkpoint_path, checkpoint)
                    print(json.dumps({"checkpoint": checkpoint}), flush=True)

        if args.compact_storage and args.phase == "sft":
            adapter, external = export_compact_adapter(client, args.output)
            final = {
                **checkpoint, "adapter_path": str(adapter), "external_weights_path": external,
                "cleanup_paths": [checkpoint["state_path"], external],
            }
        elif args.compact_storage:
            sampler = client.save_weights_for_sampler(
                f"character-{args.phase}-final", ttl_seconds=COMPACT_CHECKPOINT_TTL,
            ).result()
            final = {**checkpoint, "sampler_path": sampler.path,
                     "cleanup_paths": [checkpoint["state_path"], sampler.path]}
        else:
            sampler = client.save_weights_for_sampler(f"character-{args.phase}-final").result()
            final = {**checkpoint, "sampler_path": sampler.path}
        atomic_json(final_path, final)
        print(json.dumps(final), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dpo", "sft"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial-state", help="Tinker DPO training state for SFT")
    parser.add_argument("--compact-storage", action="store_true",
                        help="Use one ephemeral optimizer checkpoint and export the final SFT adapter locally")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Resume with the committed optimizer state")
    mode.add_argument("--validate-only", action="store_true", help="Render and count examples without a Tinker session")
    args = parser.parse_args()
    if args.initial_state and (args.phase != "sft" or not args.initial_state.startswith("tinker://")):
        parser.error("--initial-state requires an SFT phase and a tinker:// training state")
    if args.phase == "sft" and not (args.initial_state or args.validate_only):
        parser.error("SFT requires --initial-state from the corresponding DPO run")

    from dotenv import load_dotenv
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    load_dotenv(".env")
    renderer = renderers.get_renderer(RENDERER, get_tokenizer(TOKENIZER), model_name=TOKENIZER)
    batches, dataset = scan_dataset(args.input, renderer, args.phase)
    manifest = {
        "phase": args.phase, "input": dataset, "model": BASE, "renderer": RENDERER,
        "effort": EFFORT, "initial_state": args.initial_state, "epochs": 1, "seed": SEED,
        "rank": RANK, "max_length": MAX_TOKENS[args.phase], "batch_size": BATCH_SIZE,
        "steps": len(batches), "learning_rate": LEARNING_RATE, "warmup_fraction": WARMUP_FRACTION,
        "min_lr_ratio": MIN_LR_RATIO, "adam_betas": list(ADAM_BETAS), "grad_clip_norm": 1.0,
        "checkpoint_interval": CHECKPOINT_INTERVAL[args.phase],
        "rolling_checkpoint_ttl_seconds": ROLLING_CHECKPOINT_TTL,
        "rolling_checkpoint_slots": ROLLING_CHECKPOINT_SLOTS,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "packages": {name: version(name) for name in ("tinker", "tinker-cookbook", "tml-renderers")},
    }
    if args.phase == "dpo":
        manifest.update(dpo_beta=DPO_BETA, chosen_nll_coeff=NLL_COEFF, squared_kl_coeff=KL_COEFF)
    if args.compact_storage:
        manifest.update(
            compact_storage=True, rolling_checkpoint_slots=1,
            rolling_checkpoint_ttl_seconds=COMPACT_CHECKPOINT_TTL,
            compact_external_weights_ttl_seconds=ROLLING_CHECKPOINT_TTL,
        )
    print(json.dumps({"manifest": manifest}), flush=True)
    if not args.validate_only:
        train(args, renderer, batches, manifest)


if __name__ == "__main__":
    main()
