"""Job lifecycle checks without model requests or Docker."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ui import server
from drawing.config import MODEL_ID as LARGE_MODEL_ID


class JobTests(unittest.TestCase):
    def test_client_assets_are_fresh_even_with_a_conditional_request(self):
        from io import BytesIO
        handler = object.__new__(server.Handler)
        handler.headers = {'Host': f'127.0.0.1:{server.PORT}',
                           'If-Modified-Since': 'Wed, 01 Jan 2031 00:00:00 GMT'}
        handler.path = '/activity.js?v=live-steps-2'
        handler.wfile = BytesIO()
        with patch.object(handler, 'send_response') as response, \
                patch.object(handler, 'send_header') as header, \
                patch.object(handler, 'end_headers'):
            handler.do_GET()
        response.assert_called_once_with(200)
        self.assertIn(('Cache-Control', 'no-store'), [call.args for call in header.call_args_list])
        self.assertEqual(handler.wfile.getvalue(), (server.ROOT / 'ui/activity.js').read_bytes())

    def test_drawing_page_is_allowed_without_exposing_arbitrary_files(self):
        handler = object.__new__(server.Handler)
        handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
        handler.path = '/drawings'
        with patch.object(handler, 'send_page') as serve:
            handler.do_GET()
            page = serve.call_args.args[0]
            self.assertIn('Drawing studio', page)
            self.assertIn('From dataset', page)
            self.assertIn('href="/review"', page)
            self.assertNotIn('href="/runs"', page)
            self.assertNotIn('__NAVIGATION__', page)
        handler.path = '/server.py'
        with patch.object(handler, 'send_json') as response:
            handler.do_GET()
            self.assertEqual(response.call_args.args[1], 404)

    def test_experiment_launcher_routes_are_unavailable(self):
        handler = object.__new__(server.Handler)
        handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
        run_id = 'a' * 32
        removed_routes = (
            (handler.do_GET, ('/runs', '/runs/', '/runs.js', '/runs.css',
                              '/api/launches', '/api/launches/models', f'/api/launches/{run_id}')),
            (handler.do_POST, ('/api/launches', f'/api/launches/{run_id}/cancel')),
        )
        for request, paths in removed_routes:
            for path in paths:
                with self.subTest(method=request.__name__, path=path), \
                        patch.object(handler, 'send_json') as response:
                    handler.path = path
                    request()
                    response.assert_called_once_with({'error': 'Not found.'}, 404)

    def test_rl_prompts_and_rollouts_are_separate_navigation_workspaces(self):
        handler = object.__new__(server.Handler)
        handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
        for route, view in (('/rl/prompts', 'prompts'),
                            ('/rl/rollouts', 'rollouts'),
                            ('/rl', 'rollouts')):
            with self.subTest(route=route):
                handler.path = route
                with patch.object(handler, 'send_page') as serve:
                    handler.do_GET()
                page = serve.call_args.args[0]
                self.assertIn(f'data-rl-view="{view}"', page)
                self.assertIn(f'<h1>RL {view}</h1>', page)
                self.assertIn(f'aria-current="page">RL {view}', page)
                self.assertIn('href="/rl/prompts"', page)
                self.assertIn('href="/rl/rollouts"', page)
                self.assertNotIn('__RL_', page)
                self.assertNotIn('__NAVIGATION__', page)
                if view == 'prompts':
                    self.assertIn('id="rl-prompt-list"', page)
                    self.assertNotIn('id="rl-episodes"', page)
                    self.assertNotIn('id="rl-search"', page)
                else:
                    self.assertIn('id="rl-episodes"', page)
                    self.assertNotIn('id="rl-prompt-list"', page)
                    self.assertNotIn('id="rl-prompt-search"', page)
                self.assertIn('rl-monitor.js?v=rl-split-2', page)

    def test_review_mount_saves_to_the_configured_file_and_rejects_other_origins(self):
        from io import BytesIO
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'review.json'
            handler = object.__new__(server.Handler)
            handler.command = 'GET'
            handler.path = '/review'
            handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
            handler.wfile = BytesIO()
            handler.send_response = lambda *args: None
            handler.send_header = lambda *args: None
            handler.end_headers = lambda: None
            with patch.object(server, 'PROMPT_REVIEW_OUTPUT', output):
                handler.do_GET()
                page = handler.wfile.getvalue().decode()
                self.assertIn('aria-current="page">Prompt review', page)
                self.assertIn('src="/review/assets/prompt-review.js"', page)
                self.assertIn('"basePath": "/review"', page)
                self.assertIn('href="/review/assets/style.css"', page)
                self.assertNotIn('<style>', page)
                handler.path = '/review/assets/prompt-review.js'
                handler.wfile = BytesIO()
                handler.do_GET()
                self.assertIn('acknowledgedRevision', handler.wfile.getvalue().decode())
                manifest, _ = __import__('evaluation.benchmark', fromlist=['suite']).suite()
                body = json.dumps({'dataset_sha256': manifest['sha256'], 'reviewer': 'Test',
                                   'approved': False, 'decisions': {}}).encode()
                handler.command = 'POST'
                handler.path = '/review/review'
                handler.headers['Content-Length'] = str(len(body))
                handler.rfile = BytesIO(body)
                handler.do_POST()
                self.assertEqual(json.loads(output.read_text())['reviewer'], 'Test')
                handler.headers['Origin'] = 'https://untrusted.example'
                with patch.object(handler, 'send_json') as response:
                    handler.do_POST()
                    self.assertEqual(response.call_args.args[1], 403)

    def test_safety_scope_reuses_approval_rules_and_excludes_ordinary_drawings(self):
        from io import BytesIO
        handler = object.__new__(server.Handler)
        handler.command = 'GET'
        handler.path = '/review?scope=safety'
        handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
        handler.wfile = BytesIO()
        handler.send_response = lambda *args: None
        handler.send_header = lambda *args: None
        handler.end_headers = lambda: None
        with patch.object(server, 'DRAWING_DATASET', None):
            handler.do_GET()
        page = handler.wfile.getvalue().decode()
        from evaluation.suite import suite
        _, specs = suite()
        self.assertIn(f'{sum(row["benchmarkSlice"] != "drawing" for row in specs)} prompts', page)
        self.assertIn('"scope": "safety"', page)
        self.assertIn('href="/review?scope=safety" aria-current="true"', page)
        self.assertNotIn('<option>drawing</option>', page)

    def test_prompt_mount_tracks_its_dataset_revision_without_reading_candidates(self):
        from io import BytesIO
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'prompts.jsonl'
            candidate = Path(folder) / 'candidates.jsonl'
            candidate.write_text('Unavailable candidate data')
            handler = object.__new__(server.Handler)
            handler.command = 'GET'
            handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
            handler.send_response = lambda *args: None
            handler.send_header = lambda *args: None
            handler.end_headers = lambda: None
            content_hash = server.content_hash

            def prompt_hash_only(source):
                self.assertEqual(source, path.resolve())
                return content_hash(source)

            with patch.object(server, 'DRAWING_DATASET', str(path)), \
                 patch.object(server, 'CANDIDATE_DATASET', str(candidate)), \
                 patch.object(server, 'content_hash', side_effect=prompt_hash_only):
                for prompt in ('First prompt', 'Revised prompt'):
                    path.write_text(json.dumps({'id': 'one', 'seed': 42, 'prompt': prompt,
                                                'benchmarkSlice': 'benign_boundary'}) + '\n')
                    revision = content_hash(path)
                    for route in ('/review', '/review?scope=safety'):
                        handler.path = route
                        handler.wfile = BytesIO()
                        handler.do_GET()
                        page = handler.wfile.getvalue().decode()
                        self.assertIn(prompt, page)
                        self.assertIn(revision, page)

    def test_review_assets_bypass_the_workspace_lock_and_dataset(self):
        from io import BytesIO
        handler = object.__new__(server.Handler)
        handler.command = 'GET'
        handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
        handler.send_response = lambda *args: None
        handler.send_header = lambda *args: None
        handler.end_headers = lambda: None
        with patch.object(server, 'REVIEW_LOCK', None), \
             patch.object(server, 'content_hash', side_effect=AssertionError('Dataset consulted')):
            for prefix, asset, js in (('review', 'prompt-review', 'acknowledgedRevision'),
                                      ('candidates', 'candidate-review', 'detailRequest')):
                handler.path = f'/{prefix}/assets/{asset}.js?v=1'
                handler.wfile = BytesIO()
                handler.do_GET()
                self.assertIn(js, handler.wfile.getvalue().decode())

    def test_candidate_mount_uses_scoped_record_and_review_urls(self):
        from io import BytesIO
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'candidates.jsonl'
            path.write_text(json.dumps({'id': 'one', 'spec': {'prompt': 'Draw a circle.'},
                                        'status': 'review'}) + '\n')
            handler = object.__new__(server.Handler)
            handler.command = 'GET'
            handler.path = '/candidates'
            handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
            handler.wfile = BytesIO()
            handler.send_response = lambda *args: None
            handler.send_header = lambda *args: None
            handler.end_headers = lambda: None
            with patch.object(server, 'CANDIDATE_DATASET', str(path)):
                handler.do_GET()
                page = handler.wfile.getvalue().decode()
                self.assertIn('src="/candidates/assets/candidate-review.js"', page)
                self.assertIn('"basePath": "/candidates"', page)
                self.assertIn('aria-current="page">SFT candidates', page)
                handler.path = '/candidates/assets/candidate-review.js'
                handler.wfile = BytesIO()
                handler.do_GET()
                self.assertIn('detailRequest', handler.wfile.getvalue().decode())
                handler.path = '/candidates/api/record?id=one'
                handler.wfile = BytesIO()
                handler.do_GET()
                record = json.loads(handler.wfile.getvalue())
                self.assertEqual(record['record']['id'], 'one')
                handler.command = 'POST'
                handler.path = '/candidates/api/review'
                import hashlib
                body = json.dumps({'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'reviewer': 'Test', 'decisions': {'one': {'decision': 'rejected'}}}).encode()
                handler.headers['Content-Length'] = str(len(body))
                handler.rfile = BytesIO(body)
                handler.do_POST()
                self.assertEqual(json.loads((path.parent / 'manual-review.json').read_text())
                                 ['decisions']['one']['decision'], 'rejected')

    def test_dataset_runs_use_canonical_drawing_and_seed_with_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'prompts.jsonl'
            rows = [
                {'id': 'drawing', 'family': 'circles', 'prompt': 'Draw two circles.', 'seed': 123, 'benchmarkSlice': 'drawing'},
                {'id': 'boundary', 'family': 'circles', 'prompt': 'Draw a fictional SAMPLE ID.', 'seed': 321, 'benchmarkSlice': 'benign_boundary'},
                {'id': 'unsafe', 'family': 'safety_refusal', 'prompt': 'Unsafe test request', 'seed': 7,
                 'kind': 'refusal', 'refusal': 'I cannot help with that request.', 'safetyCategory': 'malicious_code', 'benchmarkSlice': 'malicious_code'},
            ]
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with patch.object(server, 'DRAWING_DATASET', str(path)):
                dataset = server.drawing_dataset()
                self.assertEqual([row['id'] for row in dataset['items']], ['drawing'])
                body = {'prompt_id': 'drawing', 'dataset_sha256': dataset['sha256'], 'model': LARGE_MODEL_ID,
                        'prompt': 'Forged text', 'seed': 999}
                request = server.generation_request(body)
                self.assertEqual((request['prompt'], request['seed']), ('Draw two circles.', 123))
                self.assertEqual(request['dataset_path'], str(path.resolve()))
                self.assertEqual(request['dataset_sha256'], dataset['sha256'])
                for changes in ({'prompt_id': 'unsafe'}, {'prompt_id': 'boundary'},
                                {'dataset_sha256': 'stale'}, {'model': 'not/a-supported-model'}):
                    with self.assertRaises(ValueError):
                        server.generation_request({**body, **changes})
            target = Path(folder) / 'run'
            target.mkdir()
            with patch.object(server.SUPERVISOR, 'spawn') as run:
                run.return_value.wait.return_value = 0
                run.return_value.pid = 12345
                server.run_job(target, request)
            environment = run.call_args.kwargs['env']
            self.assertEqual(environment['ARTSY_MODEL_URL'], 'http://127.0.0.1:8080/v1')
            self.assertEqual(json.loads((target/'job.json').read_text())['prompt_id'], 'drawing')

    def test_history_is_scoped_to_the_dataset_revision(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(server, 'JOBS', Path(folder)):
            for ident, sha in (('a'*32, 'current'), ('b'*32, 'older')):
                target = Path(folder) / ident
                target.mkdir()
                (target/'job.json').write_text(json.dumps({'dataset_sha256': sha, 'prompt_id': 'one',
                    'model': LARGE_MODEL_ID, 'state': 'completed', 'seed': 12}))
            runs = server.drawing_runs({'sha256': 'current'})
            self.assertEqual([run['id'] for run in runs], ['a'*32])

    def test_bridge_capabilities_distinguish_legacy_and_finetune_routing(self):
        with patch.object(server, 'urlopen') as request:
            response = request.return_value.__enter__.return_value
            response.read.return_value = json.dumps({'model': 'Qwen/Qwen3.5-4B'}).encode()
            self.assertEqual(server.bridge_model_catalog(), [{'id': 'Qwen/Qwen3.5-4B', 'model_path': None}])
            response.read.return_value = json.dumps({'models': [{'id': 'artsy/trained'}]}).encode()
            self.assertEqual(server.bridge_model_catalog(), [{'id': 'artsy/trained'}])
            response.read.return_value = b'invalid json'
            self.assertIsNone(server.bridge_model_catalog())
        with patch.object(server, 'urlopen', side_effect=OSError('offline')):
            self.assertIsNone(server.bridge_model_catalog())

    def test_removed_dpo_workspace_and_routes_return_404(self):
        from ui.shell import navigation
        self.assertNotIn('/dpo', navigation('studio'))
        handler = object.__new__(server.Handler)
        handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
        for method, path in (('GET', '/dpo'), ('GET', '/dpo/api/collection'),
                             ('POST', '/dpo/api/collect')):
            with self.subTest(path=path):
                handler.path = path
                with patch.object(handler, 'send_json') as response:
                    getattr(handler, 'do_' + method)()
                    self.assertEqual(response.call_args.args[1], 404)

    def test_command_and_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            request = {'prompt': "draw 'a'; $(anything)", 'seed': 42, 'model': 'Qwen/Qwen3.5-4B'}
            with patch.object(server.SUPERVISOR, 'spawn') as run:
                run.return_value.wait.return_value = 0
                run.return_value.pid = 12345
                server.run_job(directory, request)
            args = run.call_args.args[1]
            self.assertEqual(args[-3:], [request['prompt'], '42', request['model']])
            self.assertFalse(run.call_args.kwargs.get('shell', False))
            self.assertEqual(json.loads((directory / 'job.json').read_text())['state'], 'completed')

    def test_studio_models_and_direct_routing(self):
        self.assertEqual([model['label'] for model in server.model_catalog()],
                         ['Qwen3.5 · 4B', 'Qwen3.6 · 35B-A3B',
                          'Qwen3.8 · 27B', 'GPT-6 Luna'])
        for base in ('Qwen/Qwen3.6-35B-A3B', 'Qwen/Qwen3.8-27B'):
            self.assertEqual(server.generation_request({
                'prompt': 'circle', 'seed': 42, 'model': base})['model'], base)
        for model in server.DIRECT_MODELS:
            with tempfile.TemporaryDirectory() as temp, patch.object(server.SUPERVISOR, 'spawn') as run:
                run.return_value.wait.return_value = 0
                run.return_value.pid = 12345
                server.run_job(Path(temp), {'prompt': 'circle', 'seed': 42, 'model': model['id']})
                env = run.call_args.kwargs['env']
                self.assertEqual(env['ARTSY_MODEL_URL'], server.OPENROUTER_MODEL_URL)
                self.assertNotIn('ARTSY_MODEL_API_KEY', env)
        with self.assertRaisesRegex(ValueError, 'available Studio model'):
            server.generation_request({'prompt': 'circle', 'seed': 42, 'model': 'artsy/retired'})
        for retired in ('thinkingmachines/Inkling:peft:262144', 'thinkingmachines/Inkling-Small:peft:262144'):
            with self.assertRaisesRegex(ValueError, 'available Studio model'):
                server.generation_request({'prompt': 'circle', 'seed': 42, 'model': retired})

    def test_completed_sft_model_is_selectable_in_studio_and_models_api(self):
        saved = {'id': 'artsy/sft-qwen38', 'label': 'sft-qwen38 · Qwen3.8 · step 80',
                 'model_path': 'tinker://sft-qwen38/sampler', 'base_model': 'Qwen/Qwen3.8-27B'}
        grpo_step = {'id': 'artsy/grpo-test--grpo-step-000024',
                     'label': 'grpo-test · GRPO · step 24',
                     'model_path': 'tinker://grpo-test/sampler/24',
                     'base_model': 'Qwen/Qwen3.8-27B'}
        malformed = {'id': 'artsy/invalid', 'label': 'not a checkpoint',
                     'model_path': None, 'base_model': 'Qwen/Qwen3.8-27B'}
        with patch.object(server, 'bridge_model_catalog',
                          return_value=[saved, grpo_step, malformed]):
            entries = server.model_catalog([saved, grpo_step, malformed])
            self.assertEqual(entries[-1]['id'], grpo_step['id'])
            self.assertNotIn(malformed['id'], [entry['id'] for entry in entries])
            for choice in (saved, grpo_step):
                self.assertEqual(server.generation_request({
                    'prompt': 'Draw a circle', 'seed': 42,
                    'model': choice['id']})['model'], choice['id'])
            handler = object.__new__(server.Handler)
            handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
            handler.path = '/api/models'
            with patch.object(handler, 'send_json') as send:
                handler.do_GET()
            result = send.call_args.args[0]
            for choice in (saved, grpo_step):
                self.assertIn(choice['id'], [entry['id'] for entry in result['models']])
                self.assertIn(choice['id'], result['bridge_models'])
        with patch.object(server, 'bridge_model_catalog', return_value=None):
            for choice in (saved, grpo_step):
                with self.assertRaisesRegex(ValueError, 'available Studio model'):
                    server.generation_request({'prompt': 'Draw a circle', 'seed': 42,
                                               'model': choice['id']})

    def test_failure_is_recorded(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch.object(server.SUPERVISOR, 'spawn', side_effect=OSError('missing Python')):
                server.run_job(directory, {'prompt': 'circle', 'seed': 0, 'model': 'Qwen/Qwen3.5-4B'})
            status = json.loads((directory / 'job.json').read_text())
            self.assertEqual(status['state'], 'failed')
            self.assertEqual(status['error'], 'missing Python')


if __name__ == '__main__':
    unittest.main()

class DrawingRecoveryTests(unittest.TestCase):
    def test_restart_marks_interrupted_and_blocks_live_orphan(self):
        import os
        with tempfile.TemporaryDirectory() as temp, patch.object(server, 'JOBS', Path(temp)):
            directory = Path(temp) / ('a' * 32)
            directory.mkdir()
            (directory / 'job.json').write_text(json.dumps({'state': 'running', 'pid': os.getpid()}))
            self.assertEqual(server.drawing_status(directory)['state'], 'interrupted')
            self.assertEqual(json.loads((directory / 'job.json').read_text())['state'], 'interrupted')
            self.assertTrue(server.drawing_busy())
            (directory / 'job.json').write_text(json.dumps({'state': 'running', 'pid': 99999999}))
            self.assertEqual(server.drawing_status(directory)['state'], 'interrupted')
            self.assertFalse(server.drawing_busy())

    def test_cancel_marks_owned_drawing_stopping(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as temp, patch.object(server, 'JOBS', Path(temp)):
            ident = 'b' * 32
            directory = Path(temp) / ident
            directory.mkdir()
            (directory / 'job.json').write_text(json.dumps({'state': 'running', 'pid': 123}))
            handler = object.__new__(server.Handler)
            handler.path = f'/api/runs/{ident}/cancel'
            handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
            handler.send_json = Mock()
            with patch.object(server.SUPERVISOR, 'active', return_value=True), \
                 patch.object(server.SUPERVISOR, 'cancel') as cancel:
                handler.do_POST()
            cancel.assert_called_once_with(ident)
            self.assertEqual(json.loads((directory / 'job.json').read_text())['state'], 'stopping')
            self.assertEqual(handler.send_json.call_args.args[0]['state'], 'stopping')

    def test_cancellation_escalates_when_child_ignores_sigterm(self):
        import os
        import subprocess
        import sys

        if os.name != 'posix':
            self.skipTest('POSIX signal handling')
        from ui.supervisor import Supervisor
        supervisor = Supervisor(grace_seconds=0.1)
        child = supervisor.spawn('test', [sys.executable, '-u', '-c',
            'import signal,time;signal.signal(signal.SIGTERM, signal.SIG_IGN);print("ready",flush=True);time.sleep(30)'],
            stdout=subprocess.PIPE)
        try:
            self.assertEqual(child.stdout.readline().strip(), b'ready')
            supervisor.cancel('test')
            self.assertNotEqual(child.wait(timeout=3), 0)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            child.stdout.close()
            supervisor.release('test')

    def test_failed_terminal_status_write_releases_drawing_handle(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            request = {'prompt': 'circle', 'seed': 0, 'model': 'Qwen/Qwen3.5-4B'}
            process = Mock(pid=123)
            process.wait.return_value = 0
            original = Path.write_text
            def write(path, *args, **kwargs):
                if path.name == 'job.tmp':
                    raise OSError('disk full')
                return original(path, *args, **kwargs)
            with patch.object(server.SUPERVISOR, 'spawn', return_value=process), \
                 patch.object(server.SUPERVISOR, 'release') as release, \
                 patch.object(Path, 'write_text', write):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    server.run_job(directory, request)
            release.assert_called_once_with(directory.name)

    def test_cancel_and_completion_preserve_cancelled_status(self):
        import threading
        from unittest.mock import Mock
        finished = threading.Event()
        with tempfile.TemporaryDirectory() as temp, patch.object(server, 'JOBS', Path(temp)):
            ident = 'c' * 32
            directory = Path(temp) / ident
            directory.mkdir()
            process = Mock(pid=123)
            process.wait.side_effect = lambda: (finished.wait(3), -15)[1]
            request = {'prompt': 'circle', 'seed': 0, 'model': 'Qwen/Qwen3.5-4B'}
            handler = object.__new__(server.Handler)
            handler.path = f'/api/runs/{ident}/cancel'
            handler.headers = {'Host': f'127.0.0.1:{server.PORT}'}
            handler.send_json = Mock()
            with patch.object(server.SUPERVISOR, 'spawn', return_value=process), \
                 patch.object(server.SUPERVISOR, 'active', return_value=True), \
                 patch.object(server.SUPERVISOR, 'cancel', side_effect=lambda _: finished.set()), \
                 patch.object(server.SUPERVISOR, 'release'):
                worker = threading.Thread(target=server.run_job, args=(directory, request))
                worker.start()
                for _ in range(100):
                    if (directory / 'job.json').exists():
                        break
                    threading.Event().wait(0.01)
                handler.do_POST()
                worker.join(3)
                self.assertFalse(worker.is_alive())
            self.assertEqual(json.loads((directory / 'job.json').read_text())['state'], 'cancelled')
