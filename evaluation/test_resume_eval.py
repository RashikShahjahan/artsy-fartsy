"""Resume preserves completed artifacts and retains a summary on failure."""
import hashlib
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation import evaluate, resume_eval
from evaluation.harness import inspect_model_name
from evaluation.run_plan import PLAN_FILENAME, load_run_plan, publish_run_plan, run_lock
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.util import SandboxEnvironmentSpec


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.directory = self.output / 'artifacts/finished-1'
        self.directory.mkdir(parents=True)
        png = b'saved final image'
        (self.directory / 'image.png').write_bytes(png)
        (self.directory / 'result.json').write_text(json.dumps({
            'scores': {'render_valid': True}, 'imageHash': hashlib.sha256(png).hexdigest()}))
        self.original = {'status': 'incomplete', 'model': 'rank64', 'sample_errors': 1,
            'ids': ['finished', 'failed'], 'epochs': 1, 'max_samples': 10,
            'max_sandboxes': 10, 'max_connections': 10, 'logs': ['original.eval'], 'dataset': 'unused'}
        (self.output / 'summary.json').write_text(json.dumps(self.original))
        self.retry_source = SimpleNamespace(eval=SimpleNamespace(model_args={}, task_args={'specs': [
            {'id': 'finished'}, {'id': 'failed'}]}))
        patcher = patch.object(resume_eval, 'read_saved_logs', return_value=[self.retry_source])
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch.object(resume_eval, 'check_native_bridge')
    def test_retry_rebuilds_summary_without_replacing_completed_artifacts(self, bridge):
        saved = (self.directory / 'result.json').read_bytes()
        serializer = SimpleNamespace(model_dump=lambda **kwargs: {})
        log = SimpleNamespace(status='success', samples=[SimpleNamespace(error=None)] * 2,
                              location='retried.eval', results=serializer, stats=serializer)
        with patch.object(resume_eval, 'eval_retry', return_value=[log]) as retry, \
                patch.object(resume_eval, 'apply_reporting'), patch('builtins.print'):
            self.assertEqual(resume_eval.resume(self.output), 0)
        self.assertEqual(retry.call_args.args[0], [self.retry_source])
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['status'], 'success')
        self.assertEqual(summary['logs'], ['retried.eval'])
        self.assertEqual((self.directory / 'result.json').read_bytes(), saved)
        self.assertEqual(len(list(self.output.glob('summary.before-resume-*.json'))), 1)

    @patch.object(resume_eval, 'check_native_bridge')
    def test_startup_failure_retains_incomplete_summary(self, bridge):
        with patch.object(resume_eval, 'eval_retry', side_effect=RuntimeError('connection failed')), \
                patch('builtins.print'):
            with self.assertRaises(RuntimeError):
                resume_eval.resume(self.output)
        self.assertEqual(json.loads((self.output / 'summary.json').read_text()), self.original)

    def test_serialized_transport_and_frozen_relative_sandbox_are_restored(self):
        sandbox = SandboxEnvironmentSpec('docker', 'compose.yaml')
        log = SimpleNamespace(eval=SimpleNamespace(task_file='evaluation/harness.py',
            sandbox=sandbox, model_args={'http_client': None, 'client_timeout': None}))
        result = resume_eval.prepare_retry_log(log)
        self.assertIsNone(result.eval.task_file)
        self.assertEqual(result.eval.sandbox.config, str(resume_eval.ROOT / 'evaluation/compose.yaml'))
        self.assertEqual(sandbox.config, 'compose.yaml')
        self.assertIsNotNone(result.eval.model_args['http_client'])
        asyncio.run(result.eval.model_args['http_client'].aclose())


class FrozenRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name).resolve()
        self.output = self.directory / 'run'
        self.dataset = self.directory / 'prompts.jsonl'
        self.rows = [
            {'id': 'first', 'prompt': 'A red square', 'seed': 4, 'difficulty': 'easy',
             'reference_source': "print('old source')", 'custom': {'keep': [True, 4]}},
            {'id': 'second', 'prompt': 'Blue stripes', 'seed': 8, 'difficulty': 'hard'},
        ]
        self.dataset.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))

    def write_log(self, path, plan, keys, status):
        path.parent.mkdir(exist_ok=True)
        arguments = evaluate.log_task_settings(plan)
        arguments['artifacts'] = '/original/checkout/artifacts'
        log = EvalLog(
            status=status,
            eval=EvalSpec(created='2026-01-01T00:00:00Z', task='drawing_task',
                          task_file='old/evaluation/harness.py', task_args=arguments,
                          task_args_passed=arguments, model=inspect_model_name(plan['model'], plan['base_url']),
                          model_base_url=plan['base_url'], metadata={'dataset_sha256': plan['dataset_sha256']},
                          config=EvalConfig(epochs=plan['epochs']), dataset=EvalDataset(samples=len(self.rows))),
            samples=[EvalSample(id=id_, epoch=epoch, input='sample', target='') for id_, epoch in keys],
        )
        write_eval_log(log, path)
        return evaluate.read_eval_log(str(path))

    def interrupt(self, *, keys, status='error', base_url='http://127.0.0.1:8080/v1', hpsv3=False):
        def crash(output, plan):
            self.assertEqual(load_run_plan(output), plan)
            self.assertFalse((output / 'summary.json').exists())
            self.assertEqual(plan['specs'], self.rows)
            self.assertEqual(plan['max_turns'], 7)
            self.assertEqual(plan['epochs'], 2)
            with self.assertRaisesRegex(ValueError, 'already in use'):
                with run_lock(output):
                    self.fail('concurrent writer acquired the evaluation lock')
            if keys is not None:
                self.write_log(output / 'logs/initial.eval', plan, keys, status)
            raise RuntimeError('interrupted after saving Inspect log')

        argv = ['evaluation.evaluate', '--output', str(self.output), '--dataset', str(self.dataset),
                '--epochs', '2', '--max-turns', '7', '--max-samples', '3', '--max-sandboxes', '2',
                '--max-connections', '4', '--model', 'artsy/rank64']
        argv += ['--hpsv3-url', 'https://score.invalid', '--hpsv3-model', 'pinned'] if hpsv3 else ['--execution-only']
        with patch('sys.argv', argv), patch.object(evaluate, 'run_evaluation', side_effect=crash), \
                patch.object(evaluate, 'model_url', return_value=base_url), \
                patch.object(evaluate, 'check_hpsv3_service', return_value={'model': 'pinned'}), \
                patch.object(evaluate, 'check_native_bridge', return_value=(
                    'tinker://training/sampler_weights/rank64' if base_url.startswith('http://127.0.0.1') else None)):
            with self.assertRaisesRegex(RuntimeError, 'interrupted after saving'):
                evaluate.main()

    def test_resume_from_partial_log_uses_frozen_rows_and_settings(self):
        self.interrupt(keys=[('first', 1)], status='started')
        plan_path = self.output / PLAN_FILENAME
        plan_contents = plan_path.read_bytes()
        self.dataset.write_text(json.dumps({'id': 'first', 'prompt': 'changed', 'seed': 1}))
        plan = load_run_plan(self.output)

        def retry(source, **settings):
            self.assertEqual(settings['max_samples'], 3)
            self.assertEqual(settings['max_sandboxes'], 2)
            self.assertEqual(settings['max_connections'], 4)
            self.assertEqual(source[0].eval.task_args_passed['specs'], self.rows)
            self.assertEqual(source[0].eval.task_args_passed['max_turns'], 7)
            self.assertIsNone(source[0].eval.task_file)
            self.assertEqual(source[0].eval.task_args_passed['artifacts'], str(self.output / 'artifacts'))
            self.assertEqual([(s.id, s.epoch) for s in source[0].samples], [('first', 1)])
            return [self.write_log(Path(settings['log_dir']) / 'retry.eval', plan,
                                   [('first', 1), ('second', 1), ('first', 2), ('second', 2)], 'success')]

        with patch.object(resume_eval, 'eval_retry', side_effect=retry), \
                patch.object(resume_eval, 'check_native_bridge', return_value=None) as bridge, patch('builtins.print'):
            self.assertEqual(resume_eval.resume(self.output), 0)
        bridge.assert_called_once_with('artsy/rank64', base_url=plan['base_url'],
                                       model_path=plan['native_model_path'],
                                       sampler_path='tinker://training/sampler_weights/rank64')
        self.assertEqual(plan_path.read_bytes(), plan_contents)
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['status'], 'success')
        self.assertEqual(summary['completed_samples'], 4)
        self.assertEqual(summary['ids'], ['first', 'second'])

    def test_report_only_recovers_success_with_deleted_dataset(self):
        self.interrupt(keys=[('first', 1), ('second', 1), ('first', 2), ('second', 2)],
                       status='success', base_url='https://example.invalid/v1')
        self.dataset.unlink()
        argv = ['evaluation.evaluate', '--report-only', '--output', str(self.output)]
        with patch('sys.argv', argv), patch.object(evaluate, 'dataset_path', side_effect=AssertionError), \
                patch.object(evaluate, 'model_url', side_effect=AssertionError), patch('builtins.print'):
            self.assertEqual(evaluate.main(), 0)
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['epochs'], 2)
        self.assertEqual(summary['status'], 'success')
        self.assertEqual(summary['completed_samples'], 4)
        self.assertEqual(set(summary['by_difficulty']), {'easy', 'hard'})

    def test_resume_recovers_completed_log_without_contacting_model(self):
        self.interrupt(keys=[('first', 1), ('second', 1), ('first', 2), ('second', 2)], status='success')
        self.dataset.unlink()
        with patch.object(resume_eval, 'eval_retry', side_effect=AssertionError), \
                patch.object(resume_eval, 'check_native_bridge', side_effect=AssertionError), \
                patch('builtins.print'):
            self.assertEqual(resume_eval.resume(self.output), 0)
        self.assertEqual(json.loads((self.output / 'summary.json').read_text())['status'], 'success')

    def test_missing_plan_with_snapshot_summary_rejects_legacy_fallback(self):
        self.interrupt(keys=[('first', 1)])
        with patch('builtins.print'):
            self.assertEqual(evaluate.report_only(self.output), 1)
        (self.output / PLAN_FILENAME).unlink()
        with self.assertRaisesRegex(ValueError, 'missing its saved'):
            evaluate.report_only(self.output)
        with self.assertRaisesRegex(ValueError, 'missing its saved'):
            resume_eval.resume(self.output)

    def test_resume_from_plan_before_inspect_started(self):
        self.interrupt(keys=None)
        plan = load_run_plan(self.output)
        self.dataset.unlink()

        def begin(output, settings):
            self.assertEqual(settings, plan)
            return [self.write_log(output / 'logs/restarted.eval', plan,
                                   [('first', 1), ('second', 1), ('first', 2), ('second', 2)], 'success')]

        with patch.object(resume_eval, 'run_evaluation', side_effect=begin) as run, \
                patch.object(resume_eval, 'check_native_bridge', return_value=None), \
                patch.object(resume_eval, 'eval_retry', side_effect=AssertionError), \
                patch.dict('os.environ', {'ARTSY_MODEL': 'changed', 'ARTSY_MODEL_URL': 'changed'}), \
                patch('builtins.print'):
            self.assertEqual(resume_eval.resume(self.output), 0)
        run.assert_called_once()
        self.assertEqual(load_run_plan(self.output), plan)

    def test_plan_only_hpsv3_restart_checks_health_or_explicitly_disables_scoring(self):
        self.interrupt(keys=None, hpsv3=True)
        plan = load_run_plan(self.output)
        self.dataset.unlink()
        with patch.object(resume_eval, 'check_native_bridge', return_value=None), \
                patch.object(resume_eval, 'check_hpsv3_service', side_effect=ValueError('wrong weights')) as health, \
                patch.object(resume_eval, 'run_evaluation', side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'wrong weights'):
                resume_eval.resume(self.output)
        health.assert_called_once_with(plan)

        def begin(output, settings):
            self.assertEqual(settings['mode'], 'execution-only')
            self.assertIsNone(settings['hpsv3_model'])
            return [self.write_log(output / 'logs/restarted.eval', settings,
                                   [('first', 1), ('second', 1), ('first', 2), ('second', 2)], 'success')]

        with patch.object(resume_eval, 'check_native_bridge', return_value=None), \
                patch.object(resume_eval, 'check_hpsv3_service', side_effect=AssertionError), \
                patch.object(resume_eval, 'run_evaluation', side_effect=begin), patch('builtins.print'):
            self.assertEqual(resume_eval.resume(self.output, execution_only=True), 0)
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['mode'], 'execution-only')
        self.assertEqual(summary['previous_scoring']['hpsv3_model'], 'pinned')

    def test_plan_only_restart_refuses_existing_artifacts_or_partial_inspect_data(self):
        for directory in ('artifacts/first-1', 'logs/.buffer'):
            with self.subTest(directory=directory):
                self.output = self.directory / directory.split('/')[0]
                self.interrupt(keys=None)
                evidence = self.output / directory
                evidence.mkdir(parents=True)
                (evidence / 'evidence').touch()
                with patch.object(resume_eval, 'run_evaluation', side_effect=AssertionError):
                    with self.assertRaisesRegex(ValueError, 'Previous evaluation work'):
                        resume_eval.resume(self.output)

    def test_report_rejects_log_using_another_prompt(self):
        self.interrupt(keys=[('unselected', 1)])
        with self.assertRaisesRegex(ValueError, 'Unexpected sample'):
            evaluate.report_only(self.output)
        self.assertFalse((self.output / 'summary.json').exists())

    def test_plan_cannot_be_republished(self):
        self.interrupt(keys=[('first', 1)])
        plan = load_run_plan(self.output)
        with self.assertRaises(FileExistsError):
            publish_run_plan(self.output, plan, [self.rows[0]])
        self.assertEqual(load_run_plan(self.output), plan)

    def test_legacy_report_uses_embedded_rows_when_dataset_is_gone(self):
        self.interrupt(keys=[('first', 1)])
        (self.output / PLAN_FILENAME).unlink()
        self.dataset.unlink()
        summary_path = self.output / 'summary.json'
        summary_path.write_text(json.dumps({'status': 'incomplete', 'dataset': str(self.dataset),
                                            'ids': ['first', 'second'], 'epochs': 2}))
        with patch('builtins.print'):
            self.assertEqual(evaluate.report_only(self.output), 1)
        self.assertEqual(set(json.loads(summary_path.read_text())['by_difficulty']), {'easy', 'hard'})


if __name__ == '__main__':
    unittest.main()
