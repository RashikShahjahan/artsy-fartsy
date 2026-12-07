"""Retry only failed Inspect samples, then rebuild the original eval summary."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from inspect_ai import eval_retry
from openai import DefaultAsyncHttpxClient

from evaluation.evaluate import (JUDGE_SETTINGS, ROOT, apply_reporting, check_hpsv3_service, execution_only_settings,
                                 judge_api_key, legacy_specs_from_logs, log_task_settings, read_saved_logs,
                                 recovered_summary, run_evaluation, summarize_logs)
from evaluation.harness import _model_api_key, check_native_bridge
from evaluation.run_plan import (atomic_json, latest_log_paths, load_run_plan,
                                 persisted_logs, run_lock, summary_settings, verify_summary)


def prepare_retry_log(log, *, execution_only=False, plan=None, output=None):
    # Upgrade early HPSv3 logs to Inspect's per-metric unscored sentinel while
    # preserving completed generations and their real raw rewards.
    for sample in getattr(log, 'samples', None) or []:
        for score in (sample.scores or {}).values():
            if (score.metadata or {}).get('hpsv3Model') and isinstance(score.value, dict):
                score.value.setdefault('hpsv3_score', float('nan'))
    if plan is not None:
        settings = log_task_settings(plan, execution_only=execution_only)
        settings["artifacts"] = str(output / "artifacts")
        log.eval.task_args_passed = {**(log.eval.task_args_passed or {}), **settings}
        log.eval.task_args.update(settings)
        log.eval.model_args["api_key"] = _model_api_key(plan["base_url"])
        for role, url in ({} if execution_only else plan["judge_urls"]).items():
            judge = (log.eval.model_roles or {}).get(f"{role}_grader")
            if judge is not None and url:
                judge.args["api_key"] = judge_api_key(plan, role)
    if output is not None:
        for args in (getattr(log.eval, 'task_args_passed', None), getattr(log.eval, 'task_args', None)):
            if args is not None:
                args['artifacts'] = str(output / 'artifacts')
        for scorer in getattr(log.eval, 'scorers', []) or []:
            if scorer.name.rsplit('/', 1)[-1] == 'drawing_score':
                scorer.options['artifacts'] = str(output / 'artifacts')
    if execution_only:
        if hasattr(log.eval, "model_roles"):
            log.eval.model_roles = None
        # Inspect retries prefer task_args_passed and restore recorded scorer
        # options separately, so all three configurations must be migrated.
        configurations = [log.eval.task_args, getattr(log.eval, 'task_args_passed', None)]
        configurations += [scorer.options for scorer in getattr(log.eval, 'scorers', []) or []
                           if scorer.name.rsplit('/', 1)[-1] == 'drawing_score']
        for configuration in configurations:
            if configuration is not None:
                for key in JUDGE_SETTINGS:
                    configuration[key] = None
        for sample in getattr(log, 'samples', None) or []:
            for score in (sample.scores or {}).values():
                if isinstance(score.value, dict):
                    score.value = {'render_valid': score.value['render_valid']}
    # Resolve the registered task rather than reloading its package as a file.
    log.eval.task_file = None
    sandbox = getattr(log.eval, 'sandbox', None)
    if sandbox is not None and sandbox.type == 'docker' and (plan is not None or sandbox.config == 'compose.yaml'):
        log.eval.sandbox = sandbox.model_copy(update={'config': str(ROOT / 'evaluation' / 'compose.yaml')})
    # An injected HTTP client is serialized as null in Inspect logs.
    if 'http_client' in log.eval.model_args and log.eval.model_args['http_client'] is None:
        log.eval.model_args['http_client'] = DefaultAsyncHttpxClient(timeout=None)
    return log


def resume(output, *, execution_only=False):
    load_dotenv(ROOT / '.env')
    output = output.resolve()
    with run_lock(output):
        return resume_locked(output, execution_only=execution_only)


def restart_before_samples(output, plan, saved, *, execution_only):
    recorded = ("completed_samples", "sample_errors", "logs", "results", "usage", "resumed_from")
    work_dirs = [output / name for name in ("artifacts", "logs", ".inspect")]
    work_dirs.extend(output.glob("retry-*"))
    if ((saved and (saved.get("status") == "success" or any(saved.get(key) for key in recorded)))
            or any(path.exists() and (not path.is_dir() or any(path.iterdir())) for path in work_dirs)):
        raise ValueError("Previous evaluation work exists without a persisted Inspect log")

    settings = plan
    if execution_only or (saved and saved.get("mode") == "execution-only"):
        settings = execution_only_settings(plan)
    check_native_bridge(plan["model"], base_url=plan["base_url"], model_path=plan["native_model_path"],
                        sampler_path=plan.get("sampler_path"))
    if settings["mode"] == "hpsv3":
        check_hpsv3_service(settings)

    summary_path = output / "summary.json"
    atomic_json(summary_path, summarize_logs(summary_settings(settings), []))
    logs = run_evaluation(output, settings)
    summary = recovered_summary(plan, logs) if logs else summarize_logs(summary_settings(settings), [])
    if summary["mode"] != settings["mode"]:
        raise ValueError("Inspect scoring mode differs from the requested mode")
    apply_reporting(summary, plan["specs"], output / "artifacts", plan["epochs"])
    atomic_json(summary_path, summary)
    print(json.dumps({"status": summary["status"], "summary": str(summary_path)}), flush=True)
    return 0 if summary["status"] == "success" else 1


def resume_locked(output, *, execution_only):
    summary_path = output / 'summary.json'
    plan = load_run_plan(output)
    saved = json.loads(summary_path.read_text()) if summary_path.is_file() else None
    if plan is None:
        if saved is None:
            raise ValueError(f'No saved run plan or summary at {output}')
        if 'run_plan_version' in saved:
            raise ValueError('Run is missing its saved run-plan.json')
        if saved['status'] == 'success':
            print('Evaluation is already complete.', flush=True)
            return 0
        paths = latest_log_paths(output) or saved.get('logs')
    else:
        if saved is not None:
            verify_summary(plan, saved)
        specs = plan['specs']
        paths = latest_log_paths(output)
    if not paths:
        if plan is None:
            raise ValueError('No persisted Inspect logs available to resume')
        return restart_before_samples(output, plan, saved, execution_only=execution_only)
    logs = read_saved_logs(paths, plan)
    if plan is None:
        specs = legacy_specs_from_logs(saved, logs)
    original = recovered_summary(plan, logs) if plan is not None else saved
    if original['status'] == 'success':
        if plan is not None and (saved is None or saved.get('status') != 'success'):
            apply_reporting(original, specs, output / 'artifacts', original['epochs'])
            atomic_json(summary_path, original)
        print('Evaluation is already complete.', flush=True)
        return 0
    retry_settings = execution_only_settings(original) if execution_only else original
    execution_only = retry_settings.get("mode") == "execution-only"
    if plan is not None:
        check_native_bridge(plan['model'], base_url=plan['base_url'], model_path=plan['native_model_path'],
                            sampler_path=plan.get('sampler_path'))
    else:
        check_native_bridge(original['model'])
        # Inspect omits credentials. Older bridge logs use a named client.
        if urlsplit(original.get('base_url', '')).hostname in ('127.0.0.1', 'localhost', '::1'):
            os.environ.setdefault('ARTSY_API_KEY', 'local-no-auth')
    preserved = {}
    for result_path in (output / 'artifacts').glob('*/result.json'):
        result = json.loads(result_path.read_text())
        preserved[result_path] = hashlib.sha256(result_path.read_bytes()).hexdigest()
        if result['scores']['render_valid']:
            image = result_path.parent / 'image.png'
            if hashlib.sha256(image.read_bytes()).hexdigest() != result['imageHash']:
                raise ValueError('A completed image has changed; refusing to resume')
            preserved[image] = result['imageHash']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = output / f'summary.before-resume-{stamp}.json'
    if saved is not None:
        atomic_json(backup, saved)
    print(json.dumps({'status': 'resuming', 'model': original['model'],
                      'preserved_outcomes': len(list((output / 'artifacts').glob('*/result.json'))),
                      'failed_samples': original.get('sample_errors'),
                      'backup': str(backup) if saved is not None else None}), flush=True)
    retry_directory = output / f'retry-{stamp}'
    try:
        retry_logs = [prepare_retry_log(log, execution_only=execution_only, plan=plan, output=output)
                      for log in logs]
        logs = eval_retry(retry_logs, log_dir=str(retry_directory),
                          max_samples=retry_settings['max_samples'],
                          max_sandboxes=retry_settings['max_sandboxes'],
                          max_connections=retry_settings['max_connections'], display='plain')
        if not logs:
            logs = read_saved_logs(persisted_logs(retry_directory), plan)
        for path, expected_hash in preserved.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                raise ValueError(f'Previously completed artifact changed: {path}')
        if not logs:
            raise ValueError('Inspect retry produced no logs')
        summary = (recovered_summary(plan, logs) if plan is not None
                   else summarize_logs(retry_settings, logs))
        if plan is not None and summary['mode'] != retry_settings['mode']:
            raise ValueError('Inspect retry scoring mode differs from the requested mode')
        summary['resumed_from'] = original['logs']
        apply_reporting(summary, specs, output / 'artifacts', original['epochs'])
        atomic_json(summary_path, summary)
        print(json.dumps({'status': summary['status'], 'sample_errors': summary['sample_errors'],
                          'summary': str(summary_path)}), flush=True)
        return 0 if summary['status'] == 'success' else 1
    except BaseException:
        if plan is None:
            persisted = persisted_logs(retry_directory)
            if persisted:
                original.update(status='incomplete', logs=[str(path) for path in persisted])
                atomic_json(summary_path, original)
        elif saved is None:
            apply_reporting(original, specs, output / 'artifacts', original['epochs'])
            atomic_json(summary_path, original)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execution-only', action='store_true', help='Resume generation without image or LLM judges')
    args = parser.parse_args()
    raise SystemExit(resume(args.output.resolve(), execution_only=args.execution_only))
