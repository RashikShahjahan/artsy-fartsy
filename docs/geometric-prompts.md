# Procedural geometric prompts

`drawing.generate_geometric_prompts` creates deterministic drawing prompt specs
with the Python standard library. It needs no prompt-writing model, API key,
teacher, or reference images. Run it with `make geometric-prompts ARGS='…'` or
`python3 -m drawing.generate_geometric_prompts …`.

Generate a balanced 1,000-prompt pool across the default families and levels:

```sh
make geometric-prompts ARGS="--count 1000 --seed 42 --output datasets/geometric-art"
```

The available families are `radial`, `tiling`, `concentric`, `recursive`,
`curves`, and `mirrored`. Select families and levels explicitly as needed; for
example, request radial and tiling prompts at easy and medium levels:

```sh
make geometric-prompts ARGS="--count 100 --seed 42 --output datasets/geometric-easy --families radial tiling --levels 1 2"
```

Levels 1 through 5 map to `easy`, `medium`, `hard`, `very-hard`, and
`very-hard`. Prompts follow Artsy's fixed 1920×1200 canvas contract and preserve
geometric proportions rather than stretching them. Margins are expressed as a
percentage of the shorter canvas side. The default split seed is 17 and default
split ratios are 0.8, 0.1, and 0.1 for train, validation, and test. Split
assignment hashes related prompt groups, so observed ratios are approximate.
Use `--holdout-families curves` to assign all curves prompts to test, which can
increase the test share. Keep split seed, ratios, and holdout families fixed
when adding prompts if you need comparable splits.

The output directory contains:

- `prompts.jsonl`: the complete pool of canonical Artsy prompt specs.
- `train.jsonl`, `validation.jsonl`, and `test.jsonl`: the corresponding split
  specs, each usable anywhere a prompt-spec JSONL is accepted.
- `metadata.jsonl`: per-ID geometry and style details plus `group_id` and split
  assignment for analysis. This metadata is not included in model input.
- `manifest.json`: generation configuration, counts, and hashes.

Prompt specs include `id`, `family`, `prompt`, `seed`, `difficulty`, `skills`,
`benchmarkSlice`, `contentTheme`, `format`, `primarySkill`, `artStyle`, and
`generatorVersion`. The deterministic seed reproduces the generated prompt
pool for a fixed configuration. `--force` replaces only files owned by this
generator, after checking their saved provenance; it does not clear unrelated
files in the output directory.

## Use the prompt files

Evaluate a held-out split with the repository's existing evaluation command and
model options:

```sh
make eval ARGS="--dataset datasets/geometric-art/test.jsonl --model MODEL_ID"
```

`--model` is the existing evaluation option; it defaults to `ARTSY_MODEL` (or
the repository's default model). Use `validation.jsonl` instead when tuning or comparing a model, and reserve
`test.jsonl` for final evaluation. The training split is for collecting teacher
trajectories; use the held-out validation and test splits for evaluation. Prompt
spec files are not SFT trajectories. To collect teacher trajectories for SFT,
pass the training split to the existing dataset generator and use a separate
output directory:

```sh
make dataset ARGS="--input datasets/geometric-art/train.jsonl --output datasets/geometric-art-trajectories"
```

Configure the vision-capable teacher as described in the main README. Review
generated candidates and export accepted records before training. Keep the
trajectory output separate from the prompt generator directory so its manifest
and files remain intact.

The template space is finite. Requests with a narrow set of families or levels
and a large count can exceed available unique templates and will fail rather
than silently emit duplicates. Group assignment keeps known variants together,
including changes to color, wording, margins, and line weight. It does not
guarantee complete out-of-distribution separation: different count structures
can share templates across splits. Use the family holdout option for a stronger
family-level test set.
