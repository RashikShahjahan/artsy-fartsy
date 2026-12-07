"""Run the existing drawing CLI and export its complete recorded Inspect trace."""
import base64
import hashlib
import json
import re
import shutil
from pathlib import Path
import sys


RUN_ID = re.compile(r'[a-f0-9]{32}')


def content_hash(path):
    if path is None:
        return None
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def validate_parent(root, ident):
    if not isinstance(ident, str) or not RUN_ID.fullmatch(ident):
        raise ValueError('Choose a completed drawing to edit.')
    directory = root / ident
    try:
        job = json.loads((directory / 'job.json').read_text())
        result = json.loads((directory / 'output/result.json').read_text())
        source, image = directory / 'output/program.py', directory / 'output/image.png'
        paused = result.get('outcome') == 'incomplete' and result.get('turnLimitReached') is True
        if (job.get('state') != 'completed'
                or not (result.get('outcome') == 'submitted' or paused)
                or not source.is_file() or source.stat().st_size > 64 * 1024
                or (not paused and not image.is_file())
                or content_hash(source) != result.get('sourceHash')
                or content_hash(image) != result.get('imageHash')):
            raise ValueError('The original drawing is incomplete or has changed. Start a new drawing.')
    except (OSError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError('That drawing is unavailable. Start a new drawing.') from error
    return directory


def main():
    directory, prompt, seed, model = sys.argv[1:]
    directory = Path(directory)
    output = directory / 'output'
    sys.argv = ['evaluation.draw', prompt, '--seed', seed, '--model', model, '--episode', str(output)]
    job = json.loads((directory / 'job.json').read_text())
    steps = {}

    def progress(event):
        event = dict(event)
        step = event.pop('step', None)
        if step is not None:
            step = dict(step)
            previous = steps.get(step['id'], {})
            # Store PNGs once, rather than sending base64 on every status poll.
            if 'previews' in step:
                previews = []
                output.mkdir(parents=True, exist_ok=True)
                number = list(steps).index(step['id']) if step['id'] in steps else len(steps)
                for index, url in enumerate(step['previews']):
                    name = f'preview-{number}-{index}.png'
                    temporary = output / (name + '.tmp')
                    temporary.write_bytes(base64.b64decode(url.split(',', 1)[1], validate=True))
                    temporary.replace(output / name)
                    previews.append(name)
                step['previews'] = previews
            steps[step['id']] = {**previous, **step}
        temporary = directory / 'progress.tmp'
        temporary.write_text(json.dumps({**event, 'steps': list(steps.values())}))
        temporary.replace(directory / 'progress.json')

    if job.get('experience') == 'artsy':
        sys.argv += ['--max-turns', '10']
        if job.get('parent_id'):
            # Revalidate hashes immediately before passing completed source to the model.
            parent = validate_parent(directory.parent, job['parent_id'])
            previous = json.loads((parent / 'job.json').read_text())
            sys.argv[1] = f"Previous request: {previous['prompt']}\n\nRequested change: {prompt}"
            sys.argv += ['--reference-source', str(parent / 'output/program.py')]

    try:
        from evaluation.draw import main as draw
        status = draw(progress=progress)
        result_file = output / 'result.json'
        if job.get('experience') == 'artsy' and result_file.is_file():
            result = json.loads(result_file.read_text())
            if result.get('outcome') == 'incomplete' and result.get('turnLimitReached'):
                # Keep the latest successful preview and current source for the next prompt.
                preview = next((output / name for step in reversed(list(steps.values()))
                                for name in reversed(step.get('previews', []))
                                if (output / name).is_file()), None)
                if preview:
                    shutil.copyfile(preview, output / 'image.png')
                result.update(sourceHash=content_hash(output / 'program.py'),
                              imageHash=content_hash(output / 'image.png'))
                result_file.write_text(json.dumps(result))
                return 0
        return status
    finally:
        logs = sorted((output / 'logs').glob('*.eval'))
        if logs:
            try:
                from inspect_ai.log import read_eval_log
                records = [read_eval_log(str(path), resolve_attachments=True).model_dump(mode='json') for path in logs]
                target = output / 'trace.tmp'
                target.write_text(json.dumps(records))
                target.replace(output / 'trace.json')
            except Exception as error:
                print(f'Trace export failed: {error}', file=sys.stderr)
