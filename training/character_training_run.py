"""Run the Inkling OpenCharacterTraining stages for each public persona."""

import argparse
import fcntl
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from .run_store import atomic_json


PERSONAS = (
    "goodness",
    "humor",
    "impulsiveness",
    "loving",
    "mathematical",
    "nonchalance",
    "poeticism",
    "remorse",
    "sarcasm",
    "sycophancy",
)


def report(persona: str, message: str) -> None:
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    print(f"[{timestamp}] [{persona}] {message}", flush=True)


def require_data(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty data file: {path}")


def read_final(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text())
    keys = ("state_path", "sampler_path")
    if not isinstance(data, dict) or any(
        not isinstance(data.get(key), str)
        or not data[key].startswith("tinker://")
        or not data[key].removeprefix("tinker://").strip()
        for key in keys
    ):
        raise ValueError(f"Invalid Tinker state_path or sampler_path in {path}")
    return {key: data[key] for key in keys}


def adapter_result(final_path: Path, data: dict) -> dict[str, str]:
    from .character_training_tinker import verify_adapter

    adapter = final_path.parent / "adapter"
    if data["adapter_path"] != str(adapter) or adapter.resolve() != adapter:
        raise ValueError(f"Invalid adapter path in {final_path}")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        file = adapter / name
        if file.is_symlink():
            raise ValueError(f"Expected a regular adapter file: {file}")
        require_data(file)
    try:
        verify_adapter(adapter)
    except Exception as error:
        raise ValueError(f"Invalid adapter export at {adapter}: {error}") from error
    return {"adapter_path": str(adapter)}


def read_sft_final(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "adapter_path" in data:
        return adapter_result(path, data)
    return read_final(path)


def ownership_marker(output: Path) -> Path:
    return output.parent / f".compact-{output.name}-owned.json"


def cleanup_candidates(output: Path, keys: tuple[str, ...]) -> list[str]:
    marker = ownership_marker(output)
    if not marker.is_file():
        return []
    manifest = json.loads((output / "manifest.json").read_text())
    if (
        json.loads(marker.read_text()) != {"phase": output.name}
        or manifest.get("phase") != output.name
        or manifest.get("compact_storage") is not True
    ):
        raise ValueError(f"Cannot verify ownership of compact output: {output}")
    final_path = output / "final.json"
    data = json.loads(final_path.read_text())
    available = data.get("cleanup_paths")
    if not isinstance(available, list):
        raise ValueError(f"Missing compact cleanup paths in {final_path}")
    suffixes = {
        "state_path": f"weights/character-{output.name}-rolling-0",
        "sampler_path": "sampler_weights/character-dpo-final",
        "external_weights_path": "external_weights/character-sft-final",
    }
    paths = []
    for key in keys:
        path = data.get(key)
        if not isinstance(path, str) or not path.startswith("tinker://") or path not in available:
            raise ValueError(f"Invalid owned {key} in {final_path}")
        run_id, _, checkpoint_name = path.removeprefix("tinker://").partition("/")
        if not run_id.strip() or checkpoint_name != suffixes[key]:
            raise ValueError(f"Unexpected temporary checkpoint name: {path}")
        paths.append(path)
    return paths


def delete_temporary_checkpoints(persona: str, output: Path, paths: list[str]) -> None:
    if not paths:
        return
    receipt = output / "compact-cleanup.json"
    removed = set(json.loads(receipt.read_text())) if receipt.exists() else set()
    pending = list(dict.fromkeys(path for path in paths if path not in removed))
    if not pending:
        return
    import tinker
    from dotenv import load_dotenv

    load_dotenv(".env")
    client = tinker.ServiceClient().create_rest_client()
    for path in pending:
        try:
            client.delete_checkpoint_from_tinker_path(path).result()
        except tinker.NotFoundError:
            pass
        removed.add(path)
        atomic_json(receipt, sorted(removed))
        report(persona, f"released temporary checkpoint {path}")


def run_stage(
    persona: str, stage: str, logs: Path, module: str, args: list[str]
) -> None:
    command = [sys.executable, "-u", "-m", module, *args]
    log_path = logs / f"{stage}.log"
    report(persona, f"{stage} started. Log: {log_path}")
    with log_path.open("a") as log:
        print(f"\n[{datetime.now(UTC).isoformat()}] {command!r}", file=log, flush=True)
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        print(f"Exit code: {result.returncode}", file=log)
    if result.returncode:
        raise RuntimeError(
            f"{stage} exited with code {result.returncode}. See {log_path}"
        )


def generate(
    persona: str, mode: str, source: Path, output: Path, logs: Path,
    extra_args: list[str],
) -> None:
    stage = f"{mode}-data"
    if output.exists():
        require_data(output)
        report(persona, f"{stage} already complete")
        return
    require_data(source)
    run_stage(
        persona, stage, logs, "training.character_training_data",
        [
            mode, "--persona", persona, "--source", str(source),
            "--output", str(output), *extra_args,
        ],
    )
    require_data(output)
    report(persona, f"{stage} complete")


def train(
    persona: str, mode: str, source: Path, output: Path, logs: Path,
    extra_args: list[str], compact: bool = False,
) -> dict[str, str]:
    stage = f"{mode}-train"
    final_path = output / "final.json"
    args = [mode, "--input", str(source), "--output", str(output), *extra_args]
    if compact:
        args.append("--compact-storage")
    if (output / "manifest.json").is_file() or (output / "checkpoint.json").is_file():
        args.append("--resume")
        report(persona, f"{stage} resuming existing run")
    elif compact and not (output / "final.json").exists():
        atomic_json(ownership_marker(output), {"phase": mode})
    run_stage(persona, stage, logs, "training.character_training_tinker", args)
    final = read_sft_final(final_path) if mode == "sft" else read_final(final_path)
    report(persona, f"{stage} complete")
    return final


def finish_compact(persona: str, output: Path, final: dict[str, str]) -> None:
    if "adapter_path" not in final:
        return
    paths = cleanup_candidates(output / "dpo", ("sampler_path", "state_path"))
    paths += cleanup_candidates(output / "sft", ("state_path", "external_weights_path"))
    delete_temporary_checkpoints(persona, output, paths)


def run_persona(persona: str, inputs: Path, root: Path, compact: bool = False) -> None:
    output = root / persona
    sft_output = output / "sft"
    if (sft_output / "final.json").exists():
        final = read_sft_final(sft_output / "final.json")
        if compact:
            finish_compact(persona, output, final)
        report(persona, "sft-train already complete")
        return

    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    dpo_data = output / "dpo.jsonl"
    dpo_output = output / "dpo"
    dpo_final = dpo_output / "final.json"
    if dpo_final.exists():
        dpo = read_final(dpo_final)
        report(persona, "dpo-train already complete")
    else:
        generate(persona, "dpo", inputs / f"{persona}.dpo.jsonl", dpo_data, logs, [])
        dpo = train(persona, "dpo", dpo_data, dpo_output, logs, [], compact)

    sft_data = output / "sft.jsonl"
    generate(
        persona, "sft", inputs / f"{persona}.constitution.jsonl", sft_data, logs,
        ["--checkpoint", dpo["sampler_path"]],
    )
    if compact:
        paths = cleanup_candidates(dpo_output, ("sampler_path",))
        delete_temporary_checkpoints(persona, output, paths)
    final = train(
        persona, "sft", sft_data, sft_output, logs,
        ["--initial-state", dpo["state_path"]], compact,
    )
    if compact:
        finish_compact(persona, output, final)


def write_manifest(root: Path, selected: list[str], failures: dict[str, str]) -> None:
    completed = {}
    for persona in PERSONAS:
        final_path = root / persona / "sft" / "final.json"
        if not final_path.exists():
            continue
        try:
            final = read_sft_final(final_path)
        except (KeyError, OSError, TypeError, ValueError) as error:
            failures.setdefault(persona, f"{final_path}: {error}")
            continue
        completed[persona] = {"final_json": str(final_path), **final}

    manifest = {
        "selected_personas": selected,
        "completed": completed,
        "failures": [
            {"persona": persona, "error": failures[persona]}
            for persona in PERSONAS if persona in failures
        ],
    }
    path = root / "manifest.json"
    atomic_json(path, manifest)
    print(f"Manifest: {path}", flush=True)


def run_compact(selected: list[str], inputs: Path, output: Path) -> dict[str, str]:
    failures = {}
    for persona in selected:
        try:
            run_persona(persona, inputs, output, compact=True)
        except Exception as error:
            failures[persona] = str(error)
            report(persona, f"failed. {error}")
            stages = (output / persona / phase for phase in ("dpo", "sft"))
            if any(
                ownership_marker(stage).is_file() and (stage / "manifest.json").is_file()
                for stage in stages
            ):
                report(persona, "compact queue stopped with potential hosted checkpoints")
                break
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--persona", action="append", choices=PERSONAS)
    parser.add_argument("--parallel", type=int, choices=range(1, 4), default=1)
    parser.add_argument(
        "--compact-storage", action="store_true",
        help="Export local SFT adapters and release temporary Tinker checkpoints",
    )
    args = parser.parse_args()
    if args.compact_storage and args.parallel != 1:
        parser.error("--compact-storage requires --parallel 1")

    inputs = args.inputs.resolve()
    output = args.output.resolve()
    selected = list(dict.fromkeys(args.persona or PERSONAS))
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another runner is active in {output}")
        if args.compact_storage:
            failures = run_compact(selected, inputs, output)
        else:
            failures = {}
            with ThreadPoolExecutor(max_workers=args.parallel) as executor:
                jobs = {
                    executor.submit(run_persona, persona, inputs, output): persona
                    for persona in selected
                }
                for job in as_completed(jobs):
                    persona = jobs[job]
                    try:
                        job.result()
                    except Exception as error:
                        failures[persona] = str(error)
                        report(persona, f"failed. {error}")
        write_manifest(output, selected, failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
