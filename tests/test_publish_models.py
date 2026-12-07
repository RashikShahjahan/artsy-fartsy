"""Verify portable Hugging Face adapter export.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from scripts import publish_models


class PublishModelTests(unittest.TestCase):
    def test_export_preserves_output_only_lora_with_tied_embeddings(self):
        import torch
        from safetensors.torch import load_file, save_file
        from scripts.publish_models import normalize_output_adapter
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory)
            tensor = torch.ones(2, 3)
            save_file({'base_model.model.model.language_model.embed_tokens.lora_A.weight': tensor},
                      adapter / 'adapter_model.safetensors')
            (adapter / 'adapter_config.json').write_text(json.dumps({'target_modules': ['embed_tokens', 'q_proj']}))
            normalize_output_adapter(adapter, 'Qwen/base', 'pinned')
            normalize_output_adapter(adapter, 'Qwen/base', 'pinned')
            loaded = load_file(adapter / 'adapter_model.safetensors')
            self.assertTrue(torch.equal(loaded['base_model.model.lm_head.lora_A.weight'], tensor))
            self.assertEqual(json.loads((adapter / 'adapter_config.json').read_text())['target_modules'],
                             ['lm_head', 'q_proj'])


class ExportCacheTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(temp)
        self.weights = Mock()
        self.weights.download.side_effect = self.download
        self.weights.build_lora_adapter.side_effect = self.convert

    def download(self, *, tinker_path, output_dir):
        raw = Path(output_dir)
        raw.mkdir()
        (raw / 'adapter_config.json').write_text('{}')
        (raw / 'adapter_model.safetensors').write_text(tinker_path)

    def convert(self, *, base_model, adapter_path, output_path):
        adapter = Path(output_path)
        adapter.mkdir()
        (adapter / 'adapter_config.json').write_text('{"target_modules": ["q_proj"]}')
        sampler = (Path(adapter_path) / 'adapter_model.safetensors').read_text()
        (adapter / 'adapter_model.safetensors').write_text(f'{base_model} {sampler}')

    def prepare(self, sampler='tinker://run/sampler_weights/final', model='Qwen/base', revision='first',
                converter='converter-1'):
        return publish_models._prepare_adapter(self.directory, sampler, '/pinned/base', model,
                                               revision, self.weights, converter)

    def test_cache_reuse_requires_matching_provenance_for_both_stages(self):
        inputs = {}
        for count, change in enumerate(({}, {'sampler': 'tinker://other/sampler_weights/final'},
                                        {'model': 'Qwen/other'}, {'revision': 'second'},
                                        {'converter': 'converter-2'}), start=1):
            with self.subTest(change=change):
                inputs.update(change)
                adapter, hashes = self.prepare(**inputs)
                self.assertEqual(self.prepare(**inputs), (adapter, hashes))
                self.assertEqual(self.weights.download.call_count, count)
                self.assertEqual(self.weights.build_lora_adapter.call_count, count)
                config = json.loads((adapter / 'adapter_config.json').read_text())
                self.assertEqual(config['base_model_name_or_path'], inputs.get('model', 'Qwen/base'))
                self.assertEqual(config['revision'], inputs.get('revision', 'first'))

    def test_unverified_legacy_files_and_corrupt_cached_artifacts_are_rebuilt(self):
        raw = self.directory / 'raw'
        adapter = self.directory / 'peft'
        self.download(tinker_path='legacy', output_dir=raw)
        self.convert(base_model='legacy', adapter_path=raw, output_path=adapter)
        self.prepare()
        self.assertEqual(self.weights.download.call_count, 1)
        self.assertEqual(self.weights.build_lora_adapter.call_count, 1)

        (raw / 'adapter_config.json').write_text('{"different": true}')
        (adapter / 'adapter_model.safetensors').unlink()
        self.prepare()
        self.assertEqual(self.weights.download.call_count, 2)
        self.assertEqual(self.weights.build_lora_adapter.call_count, 2)

    def test_interrupted_conversion_reuses_complete_download_on_retry(self):
        def interrupt(**kwargs):
            self.convert(**kwargs)
            raise KeyboardInterrupt()

        self.weights.build_lora_adapter.side_effect = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.prepare()
        self.assertFalse((self.directory / 'peft').exists())
        # Simulate debris from a process that exited before Python cleanup ran.
        (self.directory / '.peft.pending').mkdir()
        (self.directory / '.peft.pending' / 'adapter_config.json').write_text('{}')
        self.weights.build_lora_adapter.side_effect = self.convert
        self.prepare()
        self.assertFalse((self.directory / '.peft.pending').exists())
        self.assertEqual(self.weights.download.call_count, 1)
        self.assertEqual(self.weights.build_lora_adapter.call_count, 2)

    def test_changed_raw_artifacts_invalidate_conversion_for_same_sampler(self):
        adapter, _ = self.prepare()
        (self.directory / 'raw' / 'adapter_model.safetensors').unlink()

        def download_new_version(**kwargs):
            self.download(**kwargs)
            (Path(kwargs['output_dir']) / 'adapter_model.safetensors').write_text('updated sampler')

        self.weights.download.side_effect = download_new_version
        self.prepare()
        self.assertEqual((adapter / 'adapter_model.safetensors').read_text(), '/pinned/base updated sampler')
        self.assertEqual(self.weights.build_lora_adapter.call_count, 2)

    def test_upload_detects_changes_after_cache_verification(self):
        adapter, hashes = self.prepare()
        (adapter / 'adapter_model.safetensors').write_text('changed')
        api = Mock()
        with self.assertRaisesRegex(ValueError, 'changed before upload'):
            publish_models._upload_adapter(api, 'org/checkpoint', adapter, hashes, 'card', 'SFT')
        api.create_repo.assert_not_called()
        api.upload_folder.assert_not_called()

    def test_upload_retries_from_cache_and_includes_only_publishable_files(self):
        adapter, hashes = self.prepare()
        api = Mock()
        api.upload_folder.side_effect = RuntimeError('upload failed')
        with self.assertRaisesRegex(RuntimeError, 'upload failed'):
            publish_models._upload_adapter(api, 'org/checkpoint', adapter, hashes, 'old card', 'SFT')

        def upload(**kwargs):
            folder = Path(kwargs['folder_path'])
            self.assertEqual({path.name for path in folder.iterdir()},
                             {*publish_models.ADAPTER_FILES, 'README.md'})
            self.assertEqual((folder / 'README.md').read_text(), 'new card')
            self.assertEqual(publish_models._artifact_hashes(folder), hashes)
            return 'commit'

        api.upload_folder.side_effect = upload
        self.assertEqual(self.prepare(), (adapter, hashes))
        self.assertEqual(publish_models._upload_adapter(api, 'org/checkpoint', adapter, hashes,
                                                        'new card', 'SFT'), 'commit')
        self.assertEqual(self.weights.download.call_count, 1)
        self.assertEqual(self.weights.build_lora_adapter.call_count, 1)

    def test_concurrent_manifest_updates_keep_all_entries(self):
        manifest = self.directory / 'manifest.json'
        lock = self.directory / 'manifest.lock'
        entries = [{'id': f'model-{number}', 'revision': 'commit'} for number in range(4)]
        barrier = Barrier(len(entries), timeout=5)

        def update(entry):
            barrier.wait()
            publish_models._update_manifest(manifest, lock, entry)

        with ThreadPoolExecutor(max_workers=len(entries)) as executor:
            list(executor.map(update, entries))
        self.assertCountEqual(json.loads(manifest.read_text()), entries)

    def test_cli_publishes_reused_checkpoint_name_with_new_sampler(self):
        from contextlib import redirect_stdout
        from io import StringIO

        from drawing.config import MODEL_ID, MODEL_REVISION, TINKER_SAMPLING_MODEL_ID

        final = self.directory / 'checkpoints/test-checkpoint/final.json'
        final.parent.mkdir(parents=True)
        manifest = self.directory / 'inference/huggingface_models.json'
        manifest.parent.mkdir()
        api = Mock()
        uploaded_samplers = []

        def upload(**kwargs):
            self.assertEqual(kwargs['repo_id'], 'example/test-checkpoint')
            payload = (Path(kwargs['folder_path']) / 'adapter_model.safetensors').read_text()
            uploaded_samplers.append(payload.removeprefix('/pinned/base '))
            return Mock(oid=f'commit-{len(uploaded_samplers)}')

        api.upload_folder.side_effect = upload
        samplers = [f'tinker://run-{number}/sampler_weights/final' for number in (1, 2)]
        with (patch.object(publish_models, 'ROOT', self.directory),
              patch.object(sys, 'argv', ['publish_models', '--namespace', 'example',
                                         '--checkpoint', 'test-checkpoint']),
              patch('dotenv.load_dotenv'), patch('huggingface_hub.get_token', return_value=None),
              patch('huggingface_hub.HfApi', return_value=api),
              patch('huggingface_hub.snapshot_download', return_value='/pinned/base') as snapshot,
              patch('tinker_cookbook.weights', self.weights, create=True),
              patch.object(publish_models, '_converter_identity', return_value='converter'),
              redirect_stdout(StringIO())):
            for sampler in samplers:
                final.write_text(json.dumps({'sampler_path': sampler, 'step': 5, 'config': {
                    'model': TINKER_SAMPLING_MODEL_ID, 'tokenizer_revision': MODEL_REVISION,
                }}))
                publish_models.main()

        snapshot.assert_called_with(MODEL_ID, revision=MODEL_REVISION)
        self.assertEqual(uploaded_samplers, samplers)
        self.assertEqual([entry['revision'] for entry in json.loads(manifest.read_text())], ['commit-2'])
