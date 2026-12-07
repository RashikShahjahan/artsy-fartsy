"""Offline workflow ownership tests using competing processes and SIGKILL."""
import asyncio
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


def run_fixture(workflow, output, block):
    """Pause a real workflow inside its write phase using only local fixtures."""
    output = Path(output)

    def pause():
        if block:
            print('owner ready', flush=True)
            sys.stdin.read()

    if workflow == 'dataset':
        from drawing.dataset import generate_dataset
        from tests.test_dataset import example_spec

        async def candidate(options, spec, index, api_doc):
            pause()
            return {'id': f"{spec['id']}-c{index}", 'spec': spec, 'candidate': index,
                    'status': 'review'}

        with patch('drawing.dataset._candidate', candidate):
            asyncio.run(generate_dataset({'output': output, 'specs': [example_spec()], 'candidates': 1}))
    elif workflow == 'online':
        from drawing.dataset import _write_jsonl_atomic
        from drawing.generate_dataset import main
        from tests.test_llm_prompts import PromptClient

        def publish(path, specs):
            pause()
            _write_jsonl_atomic(path, specs)

        args = ['--prompts-only', '--output', str(output), '--count', '1', '--prompt-model', 'fixture',
                '--prompt-url', 'https://openrouter.ai/api/v1']
        with patch('drawing.dataset_client.chat_client', return_value=PromptClient()), \
             patch('drawing.dataset._write_jsonl_atomic', publish):
            asyncio.run(main(args))
    elif workflow == 'batch':
        from drawing.dataset import _write_jsonl_atomic
        from drawing.generate_batch_prompts import main

        def publish(path, specs):
            pause()
            _write_jsonl_atomic(path, specs)

        with patch('sys.argv', ['batch', '--output', str(output)]), \
             patch.dict(os.environ, {'OPENROUTER_API_KEY': 'fixture'}), \
             patch('drawing.generate_batch_prompts._load_env_file'), \
             patch('drawing.generate_batch_prompts._request', side_effect=AssertionError('network call')), \
             patch('drawing.generate_batch_prompts._write_jsonl_atomic', publish):
            main()
    elif workflow == 'maintenance':
        from drawing.dataset import _write_json
        from drawing.remove_splits import remove_splits

        def publish(path, value):
            pause()
            _write_json(path, value)

        with patch('drawing.remove_splits._write_json', publish):
            remove_splits(output)
    elif workflow == 'score':
        from evaluation.score_hpsv3 import score_runs

        def compare(*args, **kwargs):
            pause()
            return {}

        row = {'run': 'fixture', 'id': 'one', 'epoch': 1, 'valid': False,
               'result': {'prompt': 'Draw a circle'}}
        with patch('evaluation.score_hpsv3.prepare_images', return_value=[row]), \
             patch('evaluation.score_hpsv3.compare', compare):
            score_runs({}, output, 'fixture', lambda: None)
    else:
        raise ValueError(workflow)


class WorkflowLockTests(unittest.TestCase):
    def test_competing_workflows_reject_active_owners_and_resume_after_kill(self):
        cases = [
            ('dataset', 'maintenance', 'dataset', '.generation.lock', 'summary.json'),
            ('online', 'batch', 'batch', '.prompt-generation.lock', 'prompts.jsonl'),
            ('batch', 'online', 'online', '.prompt-generation.lock', 'prompts.jsonl'),
            ('maintenance', 'dataset', 'maintenance', '.generation.lock', 'manifest.json'),
            ('score', 'score', 'score', '.hpsv3-score.lock', 'scoring-status.json'),
        ]
        for owner, contender, retry, lock_name, artifact in cases:
            with self.subTest(owner=owner), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                if owner == 'maintenance':
                    (output / 'manifest.json').write_text('{"split":"train"}')
                def command(workflow, block=False):
                    return [sys.executable, '-c',
                            'import sys; from tests.test_workflow_locks import run_fixture; '
                            'run_fixture(sys.argv[1], sys.argv[2], sys.argv[3] == "hold")',
                            workflow, str(output), 'hold' if block else 'finish']

                if owner == 'batch':
                    result = subprocess.run(command('online'), capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)

                with subprocess.Popen(command(owner, block=True), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True) as proc:
                    try:
                        ready, _, _ = select.select([proc.stdout], [], [], 10)
                        self.assertTrue(ready, 'Owner did not enter its write phase')
                        if proc.stdout.readline().strip() != 'owner ready':
                            self.fail(proc.communicate(timeout=10)[1])
                        result = subprocess.run(command(contender), capture_output=True, text=True, timeout=10)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn('is locked:', result.stderr)
                    finally:
                        proc.kill()
                        proc.wait(timeout=10)
                lock = output / lock_name
                inode = lock.stat().st_ino
                with self.assertRaises(FileExistsError):
                    os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                result = subprocess.run(command(retry), capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue((output / artifact).is_file())
                self.assertEqual(lock.stat().st_ino, inode)
