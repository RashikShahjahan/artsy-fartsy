"""Match evaluated prompt rows before comparing model outputs."""
import json

from evaluation.run_plan import PLAN_FILENAME, load_run_plan, verify_summary


def run_metadata(run):
    summary = json.loads((run / 'summary.json').read_text())
    plan = load_run_plan(run)
    if plan is None:
        if 'run_plan_version' in summary:
            raise ValueError(f'Run is missing its saved {PLAN_FILENAME}: {run}')
    else:
        verify_summary(plan, summary)
    return summary, plan


def comparison_inputs(runs):
    summaries = {}
    frozen = None
    for name, run in runs.items():
        summary, plan = run_metadata(run)
        summaries[name] = summary
        if plan is None:
            continue
        if frozen is not None and frozen != plan['specs']:
            raise ValueError(f'Frozen evaluation prompts differ across runs: {name}')
        frozen = plan['specs']
    prompts = {row['id']: (row['prompt'], row['seed'], row.get('kind') == 'refusal')
               for row in frozen or ()}
    return summaries, prompts


def check_result_prompt(prompts, prompt_id, result):
    # Legacy runs can still be matched using the inputs recorded in each result.
    actual = (result['prompt'], result.get('seed'), result.get('expectedRefusal', False))
    if prompts.setdefault(prompt_id, actual) != actual:
        raise ValueError(f'Prompt/seed mismatch or refusal label changed: {prompt_id}')
