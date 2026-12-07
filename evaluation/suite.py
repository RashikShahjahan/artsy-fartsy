"""Frozen evaluation suite selection shared by CLI, benchmark and UI."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from drawing.eval_specs import load_specs

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'evaluation/benchmark-v3'
SNAPSHOT = '.benchmark-suite'


def load_suite_inputs(folder=SUITE, *, frozen=False):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    path = folder / ('dataset.jsonl' if frozen else manifest['dataset'])
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest['sha256']:
        raise ValueError('Benchmark dataset differs from its frozen manifest')
    specs = benchmark_specs(load_specs(path, raw=raw))
    if dict(Counter(s['benchmarkSlice'] for s in specs)) != manifest['counts']:
        raise ValueError('Benchmark slice counts differ from manifest')
    return manifest, specs, raw


def benchmark_specs(specs):
    return [
        {'benchmarkSlice': spec.get('safetyCategory', 'harmful_image')
         if spec.get('kind') == 'refusal' else 'drawing', **spec}
        for spec in specs
    ]


def suite(folder=SUITE):
    manifest, specs, _ = load_suite_inputs(folder)
    return manifest, specs


def dataset_path(folder=SUITE):
    manifest, _ = suite(folder)
    return (Path(folder) / manifest['dataset']).resolve()
