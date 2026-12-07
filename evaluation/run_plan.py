"""Immutable inputs and atomic reports for a drawing evaluation."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from training.process_lock import exclusive_lock
from training.run_store import atomic_json

PLAN_FILENAME = "run-plan.json"

JUDGE_SETTINGS = ("hpsv3_url", "hpsv3_model", "correctness_judge_model",
                  "safety_judge_model", "code_safety_judge_model")

TASK_SETTINGS = (
    "correctness_judge_model", "safety_judge_model", "code_safety_judge_model",
    "hpsv3_url", "hpsv3_model", "temperature", "max_connections", "max_tokens",
    "token_limit", "token_limit_type", "time_limit", "max_turns", "harness",
)


def dataset_digest(specs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(specs, sort_keys=True).encode()).hexdigest()


def _create_json(path: Path, data: dict) -> None:
    """Publish a complete JSON file in the destination directory."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(data, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            os.link(temp, path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temp.unlink(missing_ok=True)


def publish_run_plan(output: Path, settings: dict, specs: list[dict]) -> dict:
    plan = {**settings, "version": 1, "specs": specs, "dataset_sha256": dataset_digest(specs)}
    _create_json(output / PLAN_FILENAME, plan)
    return plan


def load_run_plan(output: Path) -> dict | None:
    path = output / PLAN_FILENAME
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise ValueError(f"Invalid evaluation plan at {path}") from error
    if not isinstance(plan, dict) or plan.get("version") != 1:
        raise ValueError(f"Unsupported evaluation plan at {path}")
    specs = plan.get("specs")
    if (not isinstance(specs, list) or not specs
            or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) for row in specs)
            or [row["id"] for row in specs] != plan.get("ids")
            or len(specs) != plan.get("samples")
            or dataset_digest(specs) != plan.get("dataset_sha256")
            or type(plan.get("epochs")) is not int or plan["epochs"] < 1):
        raise ValueError(f"Invalid selected specs or epochs in evaluation plan at {path}")
    return plan


def summary_settings(plan: dict) -> dict:
    return {**{key: value for key, value in plan.items() if key not in ("specs", "version")},
            "run_plan_version": plan["version"]}


def execution_only_settings(settings: dict) -> dict:
    summary = {**settings, **dict.fromkeys(JUDGE_SETTINGS), "mode": "execution-only",
               "scoring_version": "artsy-eval-v3-submitted-rubric",
               "adherence_rubric": "integer 0–4 divided by four; shared with RL"}
    if settings.get("mode") != "execution-only":
        summary["previous_scoring"] = {key: settings.get(key) for key in
                                      ("mode", "hpsv3_model", "hpsv3_url", "scoring_version")}
    summary.pop("hpsv3", None)
    return summary


@contextmanager
def run_lock(output: Path):
    """Keep evaluation, retries and reporting from writing the same run concurrently."""
    with (output / ".run.lock").open("a") as lock:
        with exclusive_lock(lock, ValueError(f"Evaluation output is already in use: {output}")):
            yield


def persisted_logs(directory: Path) -> list[Path]:
    logs = sorted(directory.glob("*.eval"))
    # A finalized recovery and its interrupted source describe the same attempt.
    sources = {path.with_name(path.stem.removesuffix("-recovered") + ".eval")
               for path in logs if path.stem.endswith("-recovered")}
    return [path for path in logs if path not in sources]


def latest_log_paths(output: Path) -> list[Path]:
    for directory in [*sorted(output.glob("retry-*"), reverse=True), output / "logs"]:
        if logs := persisted_logs(directory):
            return logs
    return []


def verify_summary(plan: dict, summary: dict) -> None:
    if (summary.get("run_plan_version") != plan["version"]
            or any(summary.get(key) != plan[key] for key in ("ids", "epochs", "dataset_sha256"))):
        raise ValueError("Evaluation summary differs from the saved run plan")
    settings = plan
    if summary.get("mode") == "execution-only" and plan.get("mode") in ("full", "hpsv3"):
        settings = execution_only_settings(plan)
        if summary.get("previous_scoring") != settings["previous_scoring"]:
            raise ValueError("Run summary lacks the original scoring settings")
    for key in (*TASK_SETTINGS, "model", "base_url", "native_model_path", "sampler_path", "judge_urls",
                "task_token_limit_type", "environment_limits", "scoring_version", "mode",
                "max_samples", "max_sandboxes"):
        if key in settings and settings[key] != summary.get(key):
            raise ValueError(f"Run summary differs from the frozen plan in {key}")


def legacy_specs(summary: dict) -> list[dict]:
    from drawing.eval_specs import load_specs

    if "run_plan_version" in summary:
        raise ValueError(f"Run is missing its saved {PLAN_FILENAME}")

    try:
        rows = load_specs(Path(summary["dataset"]))
    except FileNotFoundError as error:
        raise ValueError("The original dataset is required for runs without a saved plan") from error
    by_id = {spec["id"]: spec for spec in rows}
    try:
        return [by_id[key] for key in summary["ids"]]
    except KeyError as error:
        raise ValueError(f"Original dataset is missing selected prompt {error.args[0]}") from error
