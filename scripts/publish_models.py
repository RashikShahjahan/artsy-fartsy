"""Export completed Tinker fine-tunes as public, pinned Hugging Face adapters."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors')
CACHE_METADATA = 'export-cache.json'


def _sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def _converter_identity(weights):
    # Include source changes in editable or patched Cookbook installations.
    package = Path(weights.__file__).parent.parent
    implementation = {str(path.relative_to(package)): _sha256(path)
                      for path in package.rglob('*.py')}
    return {
        'versions': {name: version(name) for name in ('tinker-cookbook', 'tinker', 'torch', 'safetensors')},
        'cookbook_sha256': hashlib.sha256(json.dumps(implementation, sort_keys=True).encode()).hexdigest(),
        'normalizer_sha256': hashlib.sha256(inspect.getsource(normalize_output_adapter).encode()).hexdigest(),
    }


@contextmanager
def _publish_lock(path):
    # Keep the lock inode in place for processes already waiting on it.
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _artifact_hashes(directory):
    hashes = {}
    for name in ADAPTER_FILES:
        path = directory / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing or invalid adapter artifact: {path}')
        hashes[name] = _sha256(path)
    return hashes


def _cached_artifacts(directory, provenance):
    if directory.is_symlink():
        return None
    try:
        metadata = json.loads((directory / CACHE_METADATA).read_text())
        if isinstance(metadata, dict) and metadata.get('provenance') == provenance:
            hashes = _artifact_hashes(directory)
            if metadata.get('sha256') == hashes:
                return hashes
    except (OSError, ValueError):
        pass
    return None


def _remove_path(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _cache_artifacts(directory, provenance, build):
    staging = directory.with_name(f'.{directory.name}.pending')
    _remove_path(staging)
    hashes = _cached_artifacts(directory, provenance)
    if hashes is not None:
        return hashes
    try:
        build(staging)
        hashes = _artifact_hashes(staging)
        (staging / CACHE_METADATA).write_text(json.dumps({'provenance': provenance, 'sha256': hashes}) + '\n')
        _remove_path(directory)
        staging.replace(directory)
    finally:
        _remove_path(staging)
    return hashes


def normalize_output_adapter(adapter, model_id, revision):
    """Keep Tinker's output-only LoRA on lm_head, even with tied base weights.

    Cookbook's merge-oriented Qwen remap targets embed_tokens when the base
    safetensors omit the tied lm_head. PEFT needs the runtime Linear module,
    rather than an Embedding adapter with different tensor names/semantics.
    """
    from safetensors.torch import load_file, save_file
    config_path = adapter / 'adapter_config.json'
    config = json.loads(config_path.read_text())
    if 'embed_tokens' in config['target_modules']:
        tensors = load_file(adapter / 'adapter_model.safetensors')
        remapped = {}
        for key, tensor in tensors.items():
            if '.embed_tokens.lora_' in key:
                key = key.replace('model.language_model.embed_tokens.', 'lm_head.')
            remapped[key] = tensor
        save_file(remapped, adapter / 'adapter_model.safetensors')
        config['target_modules'] = ['lm_head' if name == 'embed_tokens' else name
                                    for name in config['target_modules']]
    config.update(base_model_name_or_path=model_id, revision=revision)
    config_path.write_text(json.dumps(config, indent=2) + '\n')


def _prepare_adapter(directory, sampler_path, base, model_id, revision, weights, converter):
    provenance = {'sampler_path': sampler_path, 'base_model': model_id,
                  'base_revision': revision, 'converter': converter}
    raw = directory / 'raw'
    raw_hashes = _cache_artifacts(raw, provenance, lambda staging: weights.download(
        tinker_path=sampler_path, output_dir=str(staging)))

    def convert(staging):
        weights.build_lora_adapter(base_model=base, adapter_path=str(raw), output_path=str(staging))
        # Publish portable base metadata after using the local snapshot for conversion.
        normalize_output_adapter(staging, model_id, revision)

    adapter = directory / 'peft'
    hashes = _cache_artifacts(adapter, {**provenance, 'raw_sha256': raw_hashes}, convert)
    return adapter, hashes


def _upload_adapter(api, repo_id, adapter, hashes, card, stage):
    upload = adapter.with_name('.upload.pending')
    _remove_path(upload)
    try:
        upload.mkdir()
        for name in ADAPTER_FILES:
            shutil.copyfile(adapter / name, upload / name)
        if _artifact_hashes(upload) != hashes:
            raise ValueError(f'Adapter artifacts changed before upload: {adapter}')
        (upload / 'README.md').write_text(card)
        api.create_repo(repo_id, private=False, exist_ok=True)
        return api.upload_folder(repo_id=repo_id, folder_path=str(upload),
                                 commit_message=f'Export completed Artsy {stage} adapter')
    finally:
        _remove_path(upload)


def _update_manifest(path, lock, entry):
    with _publish_lock(lock):
        entries = json.loads(path.read_text()) if path.exists() else []
        entries = [item for item in entries if item['id'] != entry['id']] + [entry]
        temporary = path.with_name(f'.{path.name}.pending')
        temporary.unlink(missing_ok=True)
        try:
            temporary.write_text(json.dumps(entries, indent=2) + '\n')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    from huggingface_hub import get_token
    token = get_token()
    if token:
        os.environ.setdefault('HF_TOKEN', token)
    from huggingface_hub import HfApi, snapshot_download
    from tinker_cookbook import weights
    from drawing.config import MODEL_ID, MODEL_REVISION
    from inference.model_catalog import _compatible_checkpoint_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--namespace', help='Defaults to the authenticated Hugging Face user')
    parser.add_argument('--checkpoint', action='append', help='Export only these checkpoint directory names')
    args = parser.parse_args()
    api = HfApi(token=token)
    namespace = args.namespace or api.whoami()['name']
    manifest_path = ROOT / 'inference/huggingface_models.json'
    cache_root = ROOT / '.cache/model-exports'
    converter = _converter_identity(weights)
    print(f'Downloading pinned base {MODEL_ID}…', flush=True)
    base = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    for final in sorted((ROOT / 'checkpoints').glob('*/final.json')):
        if args.checkpoint and final.parent.name not in args.checkpoint:
            continue
        name = final.parent.name
        repo_id = f'{namespace}/{name}'
        directory = cache_root / name
        directory.mkdir(parents=True, exist_ok=True)
        with _publish_lock(directory / '.publish.lock'):
            record = json.loads(final.read_text())
            config = record.get('config', {})
            compatible = _compatible_checkpoint_model(config)
            if not compatible or compatible[0] != MODEL_ID:
                continue
            adapter, hashes = _prepare_adapter(directory, record['sampler_path'], base, MODEL_ID,
                                               MODEL_REVISION, weights, converter)
            stage = 'RLHF' if config.get('reward_mode') == 'rlhf' else 'RLVR' if config.get('algorithm') else 'SFT'
            card_path = ROOT / 'docs/huggingface' / f'{name}.md'
            card = card_path.read_text() if card_path.is_file() else (
                f'---\nbase_model: {MODEL_ID}\nlibrary_name: peft\ntags:\n- lora\n- image-text-to-text\n---\n\n'
                f'# Artsy {stage}\n\nQwen3.5-4B LoRA adapter for the Artsy drawing agent.\n\n'
                f'Base revision: `{MODEL_REVISION}`. Training step: {record["step"]}. '
                'Use with the multimodal processor, tools, and `enable_thinking=False`.\n')
            commit = _upload_adapter(api, repo_id, adapter, hashes, card, stage)
            entry = {'id': f'artsy/{name}', 'label': f'Qwen3.5 · 4B · {stage}',
                     'repo_id': repo_id, 'revision': commit.oid, 'base_model': MODEL_ID,
                     'base_revision': MODEL_REVISION, 'context_window': 262144}
            _update_manifest(manifest_path, cache_root / '.manifest.lock', entry)
            print(f'Published https://huggingface.co/{repo_id} @ {commit.oid}', flush=True)


if __name__ == '__main__':
    main()
