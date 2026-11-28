"""Check the geometric curriculum and its drawing specification exports."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from drawing import generate_geometric_prompts as generator
from drawing.agent_contract import drawing_system_prompt
from drawing.dataset_specs import SKILL_TAXONOMY, validate_specs
from drawing.eval_specs import load_specs


class GeneratorContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generator.generate(count=1000, seed=42)

    def test_exact_count_unique_tasks_and_balanced_curriculum(self):
        rows = self.records
        self.assertEqual(len(rows), 1000)
        self.assertEqual(len({r['id'] for r in rows}), 1000)
        self.assertEqual(len({r['prompt'] for r in rows}), 1000)
        buckets = Counter((r['family'], r['level']) for r in rows)
        self.assertEqual(len(buckets), 30)
        self.assertLessEqual(max(buckets.values()) - min(buckets.values()), 1)
        for row in rows:
            self.assertNotIn('{', row['prompt'])
            self.assertNotIn('}', row['prompt'])

    def test_structure_groups_never_cross_splits_even_in_new_batches(self):
        assignments = {}
        groups_with_palettes = {}
        second_batch = generator.generate(count=1200, seed=99)
        self.assertTrue({r['group_id'] for r in self.records} & {r['group_id'] for r in second_batch})
        for row in self.records + second_batch:
            group = row['group_id']
            self.assertEqual(assignments.setdefault(group, row['split']), row['split'])
            groups_with_palettes.setdefault(group, set()).add(row['presentation']['palette'])
        self.assertTrue(any(len(palettes) > 1 for palettes in groups_with_palettes.values()))

    def test_family_holdout_is_absent_from_training_and_validation(self):
        rows = generator.generate(count=180, holdout_families=('curves',))
        curves = [r for r in rows if r['family'] == 'curves']
        self.assertTrue(curves)
        self.assertTrue(all(r['split'] == 'test' for r in curves))
        self.assertTrue(any(r['split'] == 'train' for r in rows))

    def test_single_family_and_level_selection(self):
        rows = generator.generate(count=1000, families=('radial',), levels=(2,))
        self.assertEqual(len({row["prompt"] for row in rows}), 1000)
        self.assertEqual({(r['family'], r['level']) for r in rows}, {('radial', 2)})

    def test_family_geometry_contracts(self):
        seen_kinds = set()
        for row in self.records:
            params, checks, text = row['parameters'], row['requested_constraints'], row['prompt']
            kind = params.get('kind')
            if kind:
                seen_kinds.add(kind)
            if row['family'] == 'radial':
                self.assertEqual(checks['total_motifs'], params['sectors'] * params['rings'])
                self.assertIn(f"{params['sectors']}-fold rotational symmetry", text)
                self.assertNotIn('alternate motifs', text)
            elif kind == 'binary_tree':
                # Independent recurrence: begin with a trunk, then double tips
                # and add that many segments at every branching round.
                tips, segments = 1, 1
                for _ in range(params['depth']):
                    tips *= 2
                    segments += tips
                self.assertEqual(checks['terminal_branches'], tips)
                self.assertEqual(checks['constructed_segments'], segments)
            elif kind == 'lissajous':
                self.assertNotEqual((params['y_frequency'] * params['x_phase_degrees']
                                     + (params['x_frequency'] - params['y_frequency']) * 90) % 180, 0)
                self.assertIn('Preserve the natural crossings', text)
            elif row['family'] == 'concentric' and params['rotation_step_degrees']:
                self.assertTrue(checks['intersections_allowed'])
                self.assertIn('Intersections between rotated outlines are allowed', text)
            elif row['family'] == 'tiling':
                self.assertTrue(checks['finite_patch'])
                self.assertTrue(checks['all_tiles_fully_visible'])
                self.assertIn('Show every tile completely', text)
        self.assertTrue({'binary_tree', 'sierpinski', 'lissajous', 'spiral', 'waves',
                         'checkerboard', 'hexagons', 'triangles'} <= seen_kinds)

    def test_invalid_configuration_is_rejected(self):
        for kwargs in (
            {'count': 0}, {'count': -1}, {'families': ()}, {'families': ('unknown',)},
            {'families': ('radial', 'radial')}, {'levels': (0,)}, {'levels': (1, 1)},
            {'split_ratios': (0.8, 0.2, 0.2)}, {'split_ratios': (-0.1, 0.5, 0.6)},
            {'split_ratios': (float('nan'), 0.1, 0.1)},
            {'families': ('radial',), 'holdout_families': ('curves',)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generator.generate(**kwargs)

    def test_canvas_matches_drawing_contract(self):
        width, height = 1920, 1200
        self.assertIn(f'{width}×{height}', drawing_system_prompt())
        for row in self.records:
            self.assertEqual(row['presentation']['canvas_size'], [width, height])
            self.assertEqual(row['requested_constraints']['canvas_size'], [width, height])
            self.assertEqual(row['requested_constraints']['margin_reference'], 'shorter_canvas_dimension')
            self.assertIn(f'Use a {width} by {height} canvas. Keep geometric proportions undistorted.', row['prompt'])

    def test_cli_rejects_custom_canvas_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'generated'
            result = subprocess.run(
                [sys.executable, '-m', 'drawing.generate_geometric_prompts',
                 '--canvas-size', '512', '--output', str(output)],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('unrecognized arguments: --canvas-size', result.stderr)
            self.assertFalse(output.exists())

    def test_files_match_metadata_and_refuse_accidental_overwrite(self):
        rows = self.records
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifest = generator.write_dataset(rows, out, {'seed': 42})
            prompts = [json.loads(line) for line in (out / 'prompts.jsonl').read_text().splitlines()]
            metadata = [json.loads(line) for line in (out / 'metadata.jsonl').read_text().splitlines()]
            expected_fields = {'id', 'family', 'prompt', 'seed', 'difficulty', 'skills',
                               'benchmarkSlice', 'contentTheme', 'format', 'primarySkill',
                               'artStyle', 'generatorVersion'}
            self.assertTrue(all(expected_fields <= row.keys() for row in prompts))
            self.assertEqual(prompts, generator.to_specs(rows))
            self.assertEqual(prompts, validate_specs(prompts))
            self.assertEqual(prompts, load_specs(out / 'prompts.jsonl'))
            self.assertEqual(manifest, json.loads((out / 'manifest.json').read_text()))
            self.assertEqual(manifest['count'], len(prompts))
            self.assertEqual(manifest['unique_structure_groups'], len({r['group_id'] for r in rows}))
            self.assertEqual(manifest['file_sha256'], {
                name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                for name in ('prompts.jsonl', 'metadata.jsonl', *(f'{split}.jsonl' for split in generator.SPLITS))
            })
            self.assertEqual(len(metadata), len(prompts))
            metadata_by_id = {row['id']: row for row in metadata}
            difficulty_by_level = {1: 'easy', 2: 'medium', 3: 'hard', 4: 'very-hard', 5: 'very-hard'}
            for prompt, rich in zip(prompts, rows, strict=True):
                sidecar = metadata_by_id[prompt['id']]
                self.assertEqual(prompt['difficulty'], difficulty_by_level[sidecar['level']])
                self.assertEqual(prompt['benchmarkSlice'], 'drawing')
                self.assertIn(prompt['primarySkill'], prompt['skills'])
                self.assertLessEqual(set(prompt['skills']), set(SKILL_TAXONOMY))
                for key in ('level', 'parameters', 'presentation', 'requested_constraints', 'group_id', 'split'):
                    self.assertNotIn(key, prompt)
                    self.assertEqual(sidecar[key], rich[key])
                for key in expected_fields - {'prompt'}:
                    self.assertEqual(prompt[key], rich[key])
            self.assertTrue(all('prompt' not in row for row in metadata))
            self.assertEqual({r['id'] for r in prompts}, {r['id'] for r in metadata})
            split_ids = set()
            for split in generator.SPLITS:
                subset = [json.loads(line) for line in (out / f'{split}.jsonl').read_text().splitlines()]
                self.assertEqual(subset, validate_specs(subset))
                self.assertEqual(subset, load_specs(out / f'{split}.jsonl'))
                self.assertEqual(subset, [r for r in prompts if metadata_by_id[r['id']]['split'] == split])
                ids = {r['id'] for r in subset}
                self.assertFalse(ids & split_ids)
                split_ids.update(ids)
                self.assertEqual(len(subset), manifest['split_counts'][split])
                self.assertEqual(ids, {r['id'] for r in metadata if r['split'] == split})
            self.assertEqual(split_ids, {r['id'] for r in prompts})
            (out / 'notes.txt').write_text('keep this file', encoding='utf-8')
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            with self.assertRaises(ValueError):
                generator.write_dataset(rows[:10], out, {})
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})
            generator.write_dataset(rows[:10], out, {}, force=True)
            self.assertEqual(len((out / 'prompts.jsonl').read_text().splitlines()), 10)
            self.assertEqual((out / 'notes.txt').read_bytes(), before['notes.txt'])

    def test_force_preserves_another_generators_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'manifest.json').write_text('{"generator":"another.generator"}', encoding='utf-8')
            (out / 'prompts.jsonl').write_text('existing prompts\n', encoding='utf-8')
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            with self.assertRaises(ValueError):
                generator.write_dataset(self.records, out, {}, force=True)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_train_split_imports_via_dataset_cli_without_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            generated = Path(tmp) / 'generated'
            output = Path(tmp) / 'dataset'
            generator.write_dataset(self.records, generated, {})
            train = generated / 'train.jsonl'
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith(('ARTSY_PROMPT_', 'ARTSY_TEACHER_'))}
            env.update(ARTSY_PROMPT_MODEL='', ARTSY_TEACHER_MODEL='')
            result = subprocess.run(
                [sys.executable, '-m', 'drawing.generate_dataset', '--prompts-only',
                 '--input', str(train), '--output', str(output)],
                cwd=Path(__file__).resolve().parents[1], env=env,
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(load_specs(output / 'prompts.jsonl'), load_specs(train))
            self.assertFalse((output / 'prompt-plan.json').exists())
            self.assertFalse((output / 'candidates.jsonl').exists())

    def test_cli_is_reproducible_across_fresh_processes(self):
        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            outputs = [Path(tmp) / name for name in ('first', 'second')]
            for hash_seed, (option, output) in enumerate(zip(('--output', '--out-dir'), outputs, strict=True)):
                result = subprocess.run(
                    [sys.executable, '-m', 'drawing.generate_geometric_prompts', '--count', '120',
                     '--seed', '42', option, str(output)],
                    cwd=repository, capture_output=True, text=True, check=False, timeout=30,
                    env={**os.environ, 'PYTHONHASHSEED': str(hash_seed)},
                )
                self.assertEqual(result.returncode, 0, result.stderr)
            first = {p.name: p.read_bytes() for p in outputs[0].iterdir()}
            second = {p.name: p.read_bytes() for p in outputs[1].iterdir()}
            self.assertEqual(first, second)


if __name__ == '__main__':
    unittest.main()
