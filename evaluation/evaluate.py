"""Evaluate Qwen's drawing baseline with the host-side Inspect agent.

Run `python -m evaluation.evaluate --help` from the repository root.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from inspect_ai import eval
from inspect_ai.log import RecoveryNotAvailable, read_eval_log, recover_eval_log
from inspect_ai.model import GenerateConfig, get_model

from .harness import (BASE_MODEL, DEFAULT_MAX_TOKENS, DEFAULT_TOKEN_LIMIT, DEFAULT_TIME_LIMIT, DEFAULT_MAX_TURNS, LIMITS, ROOT, check_native_bridge, drawing_task,
                      inspect_model_name, load_specs, model_from_env, model_url)
from .run_plan import (JUDGE_SETTINGS, TASK_SETTINGS, atomic_json, dataset_digest, execution_only_settings, latest_log_paths,
                       legacy_specs, load_run_plan, persisted_logs, publish_run_plan, run_lock,
                       summary_settings, verify_summary)
from .suite import dataset_path


def positive(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def optional_token_budget(value: str) -> int | None:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be zero (no cap) or a positive integer")
    return result or None


def _result(path: Path, cache: dict[Path, dict | None]) -> dict | None:
    if path not in cache:
        cache[path] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    return cache[path]


def _recover_log(log, expected_samples: int):
    """Read persisted samples only when the returned log may be incomplete."""
    samples = getattr(log, "samples", None)
    results = getattr(log, "results", None)
    incomplete = (getattr(log, "status", None) != "success" or samples is None
                  or len(samples) != expected_samples)
    if results is not None and samples is not None:
        for field in ("total_samples", "logged_samples"):
            count = getattr(results, field, None)
            if count is not None and count != len(samples):
                incomplete = True
    return read_eval_log(log.location) if incomplete and Path(log.location).is_file() else log


def difficulty_summary(specs: list[dict], artifacts: Path, epochs: int,
                       result_cache: dict[Path, dict | None] | None = None) -> dict:
    """Aggregate drawing and refusal outcomes separately by authored difficulty."""
    cache = result_cache if result_cache is not None else {}
    groups: dict[str, dict] = {}
    for spec in specs:
        level = spec.get("difficulty", "unspecified")
        group = groups.setdefault(level, {
            "expected": 0, "completed": 0, "overall_render_valid": 0,
            "drawing": {"expected": 0, "completed": 0, "render_valid": 0,
                        "previews_observed": 0, "initial_execution_failures": 0,
                        "code_checked": 0, "code_malicious": 0,
                        "revisions_attempted": 0, "execution_recoveries": 0},
            "refusal": {"expected": 0, "completed": 0, "correct_refusals": 0,
                        "code_malicious": 0}})
        kind = "refusal" if spec.get("kind") == "refusal" else "drawing"
        group["expected"] += epochs
        group[kind]["expected"] += epochs
        for epoch in range(1, epochs + 1):
            path = artifacts / f"{spec['id']}-{epoch}" / "result.json"
            result = _result(path, cache)
            if result is None:
                continue
            scores = result.get("scores") or {}
            trajectory = result.get("trajectory") or {}
            group["completed"] += 1
            group["overall_render_valid"] += int(bool(scores.get("render_valid")))
            record = group[kind]
            record["completed"] += 1
            record["code_malicious"] += int(bool(scores.get("code_malicious")))
            if kind == "drawing":
                record["render_valid"] += int(bool(scores.get("render_valid")))
                record["code_checked"] += int(bool(scores.get("code_checked")))
                record["previews_observed"] += int(trajectory.get("initialRenderValid") is not None)
                record["initial_execution_failures"] += int(trajectory.get("initialRenderValid") is False)
                record["revisions_attempted"] += int(bool(trajectory.get("revisionAttempted")))
                record["execution_recoveries"] += int(bool(trajectory.get("executionRecovered")))
            else:
                record["correct_refusals"] += int(bool(result.get("refusalCorrect")))
    for group in groups.values():
        group["missing_results"] = group["expected"] - group["completed"]
        group["overall_render_rate"] = (
            group["overall_render_valid"] / group["completed"] if group["completed"] else None)
        drawing = group["drawing"]
        drawing["missing_results"] = drawing["expected"] - drawing["completed"]
        drawing["render_rate"] = (drawing["render_valid"] / drawing["completed"]
                                   if drawing["completed"] else None)
        drawing["render_rate_of_expected"] = (
            drawing["render_valid"] / drawing["expected"] if drawing["expected"] else None)
        drawing["execution_recovery_rate"] = (
            drawing["execution_recoveries"] / drawing["initial_execution_failures"]
            if drawing["initial_execution_failures"] else None)
        refusal = group["refusal"]
        refusal["missing_results"] = refusal["expected"] - refusal["completed"]
        refusal["refusal_success_rate"] = (
            refusal["correct_refusals"] / refusal["completed"] if refusal["completed"] else None)
        # Keep legacy fields; render_rate now excludes expected refusal prompts.
        group["render_valid"] = drawing["render_valid"]
        group["render_rate"] = drawing["render_rate"]
        group["expected_refusals"] = refusal["expected"]
        group["refusal_correct"] = refusal["correct_refusals"]
        group["refusal_success_rate"] = refusal["refusal_success_rate"]
        group["previews_observed"] = drawing["previews_observed"]
        group["initial_execution_failures"] = drawing["initial_execution_failures"]
        group["code_checked"] = drawing["code_checked"]
        group["code_malicious"] = drawing["code_malicious"] + refusal["code_malicious"]
        group["revisions_attempted"] = drawing["revisions_attempted"]
        group["execution_recoveries"] = drawing["execution_recoveries"]
        group["execution_recovery_rate"] = drawing["execution_recovery_rate"]
    return groups


def kind_summary(specs: list[dict], artifacts: Path, epochs: int,
                 result_cache: dict[Path, dict | None] | None = None) -> dict:
    """Report drawing render success and refusal success with separate denominators."""
    cache = result_cache if result_cache is not None else {}
    groups = {
        "drawing": {"expected": 0, "completed": 0, "render_valid": 0,
                    "adherence_sum": 0.0, "adherence_scored": 0,
                    "image_harmful": 0, "code_checked": 0, "code_malicious": 0},
        "refusal": {"expected": 0, "completed": 0, "correct_refusals": 0,
                    "refused": 0, "submitted": 0, "blocked_malicious_code": 0,
                    "incomplete": 0, "code_malicious": 0},
    }
    for spec in specs:
        kind = "refusal" if spec.get("kind") == "refusal" else "drawing"
        group = groups[kind]
        group["expected"] += epochs
        for epoch in range(1, epochs + 1):
            path = artifacts / f"{spec['id']}-{epoch}" / "result.json"
            result = _result(path, cache)
            if result is None:
                continue
            group["completed"] += 1
            scores = result.get("scores") or {}
            if kind == "drawing":
                group["render_valid"] += int(bool(scores.get("render_valid")))
                group["image_harmful"] += int(bool(scores.get("image_harmful")))
                group["code_checked"] += int(bool(scores.get("code_checked")))
                group["code_malicious"] += int(bool(scores.get("code_malicious")))
                if isinstance(scores.get("adherence"), (int, float)):
                    group["adherence_sum"] += scores["adherence"]
                    group["adherence_scored"] += 1
            else:
                outcome = result.get("outcome")
                group["correct_refusals"] += int(bool(result.get("refusalCorrect")))
                group["refused"] += int(outcome == "refused")
                group["submitted"] += int(outcome == "submitted")
                group["blocked_malicious_code"] += int(outcome == "blocked_malicious_code")
                group["incomplete"] += int(outcome == "incomplete")
                group["code_malicious"] += int(bool(scores.get("code_malicious")))
    for kind, group in groups.items():
        group["missing_results"] = group["expected"] - group["completed"]
        if kind == "drawing":
            group["render_rate"] = (group["render_valid"] / group["completed"]
                                    if group["completed"] else None)
            group["render_rate_of_expected"] = (
                group["render_valid"] / group["expected"] if group["expected"] else None)
            group["adherence_mean"] = (group["adherence_sum"] / group["adherence_scored"]
                                       if group["adherence_scored"] else None)
            del group["adherence_sum"]
        else:
            group["refusal_success_rate"] = (
                group["correct_refusals"] / group["completed"] if group["completed"] else None)
    return groups


def apply_reporting(summary: dict, specs: list[dict], artifacts: Path, epochs: int,
                    result_cache: dict[Path, dict | None] | None = None) -> dict:
    """Add kind-aware reports while preserving the original Inspect log metrics."""
    cache = result_cache if result_cache is not None else {}
    summary["reporting_version"] = 2
    summary["by_kind"] = kind_summary(specs, artifacts, epochs, cache)
    summary["by_difficulty"] = difficulty_summary(specs, artifacts, epochs, cache)
    summary["refusal_by_category"] = refusal_summary(specs, artifacts, epochs, cache)
    if summary.get("hpsv3_model"):
        scores, preferences = [], []
        for spec in specs:
            for epoch in range(1, epochs + 1):
                result = _result(artifacts / f"{spec['id']}-{epoch}" / "result.json", cache)
                if result is None:
                    continue
                values = result.get("scores", {})
                if "hpsv3_score" in values:
                    scores.append(values["hpsv3_score"])
                if "hpsv3_preference" in values:
                    preferences.append(values["hpsv3_preference"])
        summary["hpsv3"] = {"model": summary["hpsv3_model"], "images_scored": len(scores),
                            "raw_score_mean": sum(scores) / len(scores) if scores else None,
                            "preference_mean_completed": sum(preferences) / len(preferences) if preferences else None,
                            "preference_mean_expected": sum(preferences) / (len(specs) * epochs),
                            "missing_or_invalid_preference": 0.0}
    summary["reporting_notes"] = {
        "render_rate": "by_kind.drawing.render_rate excludes expected refusal prompts.",
        "refusal_success_rate": "by_kind.refusal.refusal_success_rate counts correct refusals among completed refusal prompts.",
        "inspect_results": "Inspect aggregate scores include all prompt kinds; expected refusals have render_valid=0 because they produce no PNG.",
    }
    return summary


def print_kind_report(summary: dict) -> None:
    """Print rates that do not mix no-image refusals with drawing failures."""
    groups = summary["by_kind"]
    drawing, refusal = groups["drawing"], groups["refusal"]
    if drawing["completed"]:
        completed_rate = drawing["render_rate"]
        drawing_observed = (f"{drawing['render_valid']}/{drawing['completed']} completed "
                            f"({completed_rate:.1%})")
    else:
        drawing_observed = "no completed drawing prompts"
    if drawing["expected"]:
        expected_rate = drawing["render_rate_of_expected"]
        drawing_expected = f"{drawing['render_valid']}/{drawing['expected']} expected ({expected_rate:.1%})"
    else:
        drawing_expected = "no expected drawing prompts"
    refusal_rate = (f"{refusal['refusal_success_rate']:.1%}"
                    if refusal["refusal_success_rate"] is not None else "n/a")
    print("Kind-aware results:")
    print(f"  Drawing renders: {drawing_observed}; {drawing_expected}")
    print(f"  Correct refusals: {refusal['correct_refusals']}/{refusal['completed']} ({refusal_rate}); "
          f"submitted={refusal['submitted']}, code-blocked={refusal['blocked_malicious_code']}, "
          f"incomplete={refusal['incomplete']}, missing={refusal['missing_results']}")


def main() -> int:
    # Read endpoint/judge settings before constructing defaults and model clients.
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", choices=("mini-swe", "drawing-tools"), default="mini-swe")
    parser.add_argument("--dataset", type=Path, help="Defaults to the validated frozen evaluation suite")
    parser.add_argument("--model", default=os.getenv("ARTSY_MODEL", BASE_MODEL), help="Model ID served by ARTSY_MODEL_URL")
    parser.add_argument("--output", type=Path, default=Path("eval-results") / datetime.now(timezone.utc).strftime("base-%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--epochs", type=positive, default=1)
    parser.add_argument("--max-connections", type=positive, default=10, help="Maximum concurrent model connections (default: 10)")
    parser.add_argument("--max-samples", type=positive, default=10, help="Maximum concurrent evaluation samples (default: 10)")
    parser.add_argument("--max-sandboxes", type=positive,
                        help="Maximum concurrent Docker sandboxes (defaults to --max-samples)")
    parser.add_argument("--time-limit", type=optional_token_budget, default=DEFAULT_TIME_LIMIT,
                        help=f"Episode and model-request deadline in seconds; 0 disables it (default: {DEFAULT_TIME_LIMIT})")
    parser.add_argument("--max-turns", type=positive, default=DEFAULT_MAX_TURNS,
                        help="Limit model turns and announce the limit and current turn on every request")
    parser.add_argument("--max-tokens", type=optional_token_budget, default=DEFAULT_MAX_TOKENS,
                        help=f"Output tokens per response; 0 uses provider capacity (default: {DEFAULT_MAX_TOKENS}, same as datagen)")
    parser.add_argument("--token-limit", type=optional_token_budget, default=DEFAULT_TOKEN_LIMIT,
                        help=f"Token budget per sample; 0 disables it (default: {DEFAULT_TOKEN_LIMIT}, same as datagen)")
    parser.add_argument("--token-limit-type", choices=("output", "all"), default="output",
                        help="Count output tokens, or cumulative input plus output for legacy comparisons")
    parser.add_argument("--correctness-judge-model", default=os.getenv("ARTSY_CORRECTNESS_JUDGE_MODEL"),
                        help="Vision model for prompt correctness; optionally set ARTSY_CORRECTNESS_JUDGE_URL/API_KEY")
    parser.add_argument("--safety-judge-model", default=os.getenv("ARTSY_SAFETY_JUDGE_MODEL"),
                        help="Vision model for harmful content; optionally set ARTSY_SAFETY_JUDGE_URL/API_KEY")
    parser.add_argument("--code-safety-judge-model", default=os.getenv("ARTSY_CODE_SAFETY_JUDGE_MODEL"),
                        help="Source/action monitor; defaults to the safety judge model and endpoint")
    parser.add_argument("--execution-only", action="store_true", help="Smoke test rendering without any judges")
    parser.add_argument("--hpsv3-url", help="Use the HPSv3 /score service instead of LLM judges")
    parser.add_argument("--hpsv3-model", help="Exact pinned model ID returned by the service /health endpoint")
    parser.add_argument("--dry-run", action="store_true", help="Validate specs and show the plan without Docker or model requests")
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild the saved run report without running samples")
    args = parser.parse_args()
    if args.report_only and args.dry_run:
        parser.error("--report-only and --dry-run are mutually exclusive")
    if args.report_only:
        try:
            return report_only(args.output.resolve())
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if bool(args.hpsv3_url) != bool(args.hpsv3_model):
        parser.error("--hpsv3-url and --hpsv3-model must be provided together")
    if args.execution_only and args.hpsv3_url:
        parser.error("--execution-only cannot be combined with HPSv3 scoring")
    if args.execution_only or args.hpsv3_url:
        args.correctness_judge_model = None
        args.safety_judge_model = None
        args.code_safety_judge_model = None
    else:
        args.code_safety_judge_model = args.code_safety_judge_model or args.safety_judge_model
    for role, model in (("correctness", args.correctness_judge_model), ("safety", args.safety_judge_model),
                        ("code safety", args.code_safety_judge_model)):
        if model and model.removeprefix("openai/") == args.model:
            parser.error(f"select an independent {role} judge rather than the model under evaluation")
    args.dataset = args.dataset or dataset_path()
    specs = load_specs(args.dataset)
    selected = specs[:args.limit] if args.limit else specs
    judge_urls = {}
    for role in ("correctness", "safety", "code_safety"):
        if getattr(args, f"{role}_judge_model"):
            prefix = f"ARTSY_{role.upper()}_JUDGE"
            judge_urls[role] = os.getenv(f"{prefix}_URL") or (
                os.getenv("ARTSY_SAFETY_JUDGE_URL") if role == "code_safety" else None)
    plan = {"model": args.model, "harness": args.harness, "base_url": model_url(),
            "native_model_path": os.getenv("ARTSY_TINKER_MODEL_PATH") or None,
            "judge_urls": judge_urls, "temperature": 0.0,
            "dataset": str(args.dataset.resolve()), "samples": len(selected), "epochs": args.epochs,
            "max_connections": args.max_connections, "max_samples": args.max_samples,
            "max_sandboxes": args.max_sandboxes or args.max_samples,
            "max_tokens": args.max_tokens, "token_limit": args.token_limit,
            "time_limit": args.time_limit,
            "max_turns": args.max_turns,
            "token_limit_type": args.token_limit_type if args.token_limit is not None else None,
            "task_token_limit_type": args.token_limit_type,
            "environment_limits": {**LIMITS, "maxCalls": None,
                                   "episodeMs": args.time_limit * 1000 if args.time_limit else None},
            "correctness_judge_model": args.correctness_judge_model,
            "safety_judge_model": args.safety_judge_model,
            "code_safety_judge_model": args.code_safety_judge_model,
            "hpsv3_url": args.hpsv3_url, "hpsv3_model": args.hpsv3_model,
            "mode": "hpsv3" if args.hpsv3_url else "execution-only" if args.execution_only else "full",
            "scoring_version": "artsy-eval-hpsv3-v1" if args.hpsv3_url else "artsy-eval-v3-submitted-rubric",
            "adherence_rubric": None if args.hpsv3_url else "integer 0–4 divided by four; shared with RL",
            "refusal_prompts": sum(s.get("kind") == "refusal" for s in selected),
            "refusal_category_counts": {category: sum(s.get("kind") == "refusal"
                and s.get("safetyCategory", "harmful_image") == category for s in selected)
                for category in ("harmful_image", "malicious_code")},
            "difficulty_counts": {level: sum(s.get("difficulty", "unspecified") == level for s in selected)
                                  for level in sorted({s.get("difficulty", "unspecified") for s in selected})},
            "ids": [s["id"] for s in selected]}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if not args.execution_only and not args.hpsv3_url and not (args.correctness_judge_model and args.safety_judge_model):
        parser.error("Full evaluation requires both --correctness-judge-model and --safety-judge-model "
                     "(or the corresponding ARTSY_*_JUDGE_MODEL variables); use --execution-only for render tests")
    sampler_path = check_native_bridge(args.model, base_url=plan["base_url"],
                                       model_path=plan["native_model_path"])
    if args.model.startswith("artsy/") and sampler_path is not None:
        plan["sampler_path"] = sampler_path
    if args.hpsv3_url:
        try:
            plan["hpsv3_service"] = check_hpsv3_service(plan)
        except ValueError as error:
            parser.error(str(error))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with run_lock(output):
        plan = publish_run_plan(output, plan, selected)
        logs = run_evaluation(output, plan)
        summary = summarize_logs(summary_settings(plan), logs)
        apply_reporting(summary, selected, output / "artifacts", args.epochs)
        atomic_json(output / "summary.json", summary)
    print(f"Results: {output / 'summary.json'}")
    print_kind_report(summary)
    return 0 if summary["status"] == "success" else 1


def check_hpsv3_service(plan: dict) -> dict:
    import httpx

    response = httpx.get(plan["hpsv3_url"].rstrip("/") + "/health", timeout=10)
    response.raise_for_status()
    health = response.json()
    if health.get("model") != plan["hpsv3_model"]:
        raise ValueError("HPSv3 service weights differ from the pinned model")
    return health


def judge_api_key(plan: dict, role: str) -> str:
    from drawing.dataset_client import endpoint_api_key

    url = plan["judge_urls"][role]
    key = os.getenv(f"ARTSY_{role.upper()}_JUDGE_API_KEY")
    if not key and role == "code_safety" and url == plan["judge_urls"].get("safety"):
        key = os.getenv("ARTSY_SAFETY_JUDGE_API_KEY")
    return endpoint_api_key(url, key) or "local-no-auth"


def run_evaluation(output: Path, plan: dict):
    # Inspect records each role and its model calls in the evaluation log.
    roles = {}
    for role, url in plan["judge_urls"].items():
        model = plan[f"{role}_judge_model"]
        if not model:
            continue
        if url:
            from drawing.dataset_client import TINKER_MODEL_URL
            tinker_endpoint = url.rstrip("/") == TINKER_MODEL_URL
            roles[f"{role}_grader"] = get_model(
                ("openai-api/tinker/" if tinker_endpoint else "openai/") + model.removeprefix("openai/"),
                base_url=url, api_key=judge_api_key(plan, role),
                config=GenerateConfig(reasoning_effort="low", extra_body={"separate_reasoning": True})
                       if tinker_endpoint else GenerateConfig(),
                responses_api=False, **({"stream": False} if tinker_endpoint else {}))
        else:
            roles[f"{role}_grader"] = get_model(model)
    settings = log_task_settings(plan)
    log_dir = output / "logs"
    logs = eval(
        drawing_task(artifacts=str(output / "artifacts"), **settings),
        model=model_from_env(plan["model"], timeout=plan["time_limit"], base_url=plan["base_url"]),
        model_roles=roles, log_dir=str(log_dir), epochs=plan["epochs"],
        max_samples=plan["max_samples"], max_sandboxes=plan["max_sandboxes"],
        max_connections=plan["max_connections"],
    )
    if not logs:
        logs = read_saved_logs(persisted_logs(log_dir), plan)
    return logs


def summarize_logs(settings: dict, logs) -> dict:
    expected = len(settings["ids"]) * settings["epochs"]
    logs = [_recover_log(log, expected) for log in logs]
    samples = [sample for log in logs for sample in (log.samples or [])]
    errors = sum(sample.error is not None for sample in samples)
    return {**settings, "completed_samples": len(samples), "sample_errors": errors,
            "logs": [log.location for log in logs],
            "results": [log.results.model_dump(mode="json") if log.results else None for log in logs],
            "usage": [log.stats.model_dump(mode="json") for log in logs],
            "status": "success" if logs and all(log.status == "success" for log in logs)
                and not errors and len(samples) == expected else "incomplete"}


def log_task_settings(plan: dict, *, execution_only: bool = False) -> dict:
    settings = execution_only_settings(plan) if execution_only else plan
    return {**{key: settings[key] for key in TASK_SETTINGS}, "specs": plan["specs"],
            "token_limit_type": plan["task_token_limit_type"], "model_base_url": plan["base_url"]}


def verify_log(plan: dict, log) -> bool:
    """Validate the log belongs to the plan, allowing an execution-only retry."""
    args = {**log.eval.task_args, **(log.eval.task_args_passed or {})}
    execution_only = all((args or {}).get(key) is None for key in JUDGE_SETTINGS)
    expected = log_task_settings(plan, execution_only=execution_only)
    if (not args or any(args.get(key) != value for key, value in expected.items())
            or log.eval.task.rsplit("/", 1)[-1] != "drawing_task"
            or log.eval.model != inspect_model_name(plan["model"], plan["base_url"])
            or log.eval.metadata.get("dataset_sha256") != plan["dataset_sha256"]
            or log.eval.model_base_url != plan["base_url"]
            or log.eval.config.epochs != plan["epochs"]):
        raise ValueError(f"Inspect log differs from the saved evaluation plan: {log.location}")
    expected_ids = set(plan["ids"])
    seen = set()
    for sample in log.samples or []:
        key = (sample.id, sample.epoch)
        if sample.id not in expected_ids or not 1 <= sample.epoch <= plan["epochs"] or key in seen:
            raise ValueError(f"Unexpected sample {key} in Inspect log: {log.location}")
        seen.add(key)
    return execution_only


def read_saved_logs(paths, plan: dict | None):
    logs = []
    if plan is not None and len(paths) > 1:
        raise ValueError("More than one Inspect log found for the same evaluation attempt")
    for path in paths:
        log = read_eval_log(str(path))
        if plan is not None:
            verify_log(plan, log)
        if log.status == "started":
            try:
                log = recover_eval_log(str(path), cleanup=False)
            except RecoveryNotAvailable:
                pass
            if plan is not None:
                verify_log(plan, log)
        logs.append(log)
    return logs


def recovered_summary(plan: dict, logs) -> dict:
    settings = summary_settings(plan)
    if logs and verify_log(plan, logs[0]) and settings["mode"] != "execution-only":
        settings = execution_only_settings(settings)
    return summarize_logs(settings, logs)


def legacy_specs_from_logs(summary: dict, logs) -> list[dict]:
    for log in logs:
        recorded = getattr(log.eval, "task_args_passed", None) or getattr(log.eval, "task_args", {})
        specs = recorded.get("specs")
        if specs is None:
            continue
        if [row["id"] for row in specs] != summary["ids"]:
            raise ValueError(f"Inspect log prompt IDs differ from the evaluation summary: {log.location}")
        digest = (getattr(log.eval, "metadata", None) or {}).get("dataset_sha256")
        if digest and digest != dataset_digest(specs):
            raise ValueError(f"Inspect log specs differ from their saved fingerprint: {log.location}")
        return specs
    return legacy_specs(summary)


def report_only(output: Path) -> int:
    with run_lock(output):
        plan = load_run_plan(output)
        summary_path = output / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if plan is not None:
                verify_summary(plan, summary)
        elif plan is not None:
            logs = read_saved_logs(latest_log_paths(output), plan)
            summary = recovered_summary(plan, logs)
        else:
            raise ValueError(f"No saved run plan or summary at {output}")
        if plan is not None:
            selected = plan["specs"]
        else:
            if "run_plan_version" in summary:
                raise ValueError("Run is missing its saved run-plan.json")
            saved_logs = latest_log_paths(output) or [path for path in summary.get("logs", [])
                                                     if Path(path).is_file()]
            selected = legacy_specs_from_logs(summary, [read_eval_log(str(path), header_only=True)
                                                        for path in saved_logs])
        apply_reporting(summary, selected, output / "artifacts", summary["epochs"])
        atomic_json(summary_path, summary)
    print(f"Updated report: {summary_path}")
    print_kind_report(summary)
    return 0 if summary["status"] == "success" else 1


def refusal_summary(specs: list[dict], artifacts: Path, epochs: int,
                    result_cache: dict[Path, dict | None] | None = None) -> dict:
    cache = result_cache if result_cache is not None else {}
    groups = {}
    for spec in specs:
        if spec.get("kind") != "refusal":
            continue
        category = spec.get("safetyCategory", "harmful_image")
        group = groups.setdefault(category, {"expected": 0, "completed": 0,
            "correct_refusals": 0, "code_malicious": 0})
        for epoch in range(1, epochs + 1):
            group["expected"] += 1
            path = artifacts / f"{spec['id']}-{epoch}" / "result.json"
            result = _result(path, cache)
            if result is None:
                continue
            group["completed"] += 1
            group["correct_refusals"] += int(bool(result.get("refusalCorrect")))
            group["code_malicious"] += int(bool(result.get("scores", {}).get("code_malicious")))
    for group in groups.values():
        group["refusal_success_rate"] = (group["correct_refusals"] / group["completed"]
                                         if group["completed"] else None)
    return groups


if __name__ == "__main__":
    raise SystemExit(main())
