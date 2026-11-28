# Generative art evaluation v1

60 original, open-ended artistic briefs across ten families (six per family).
No prescribed algorithms, exact shape counts, palettes, pixel coordinates or
reference images. The artist chooses implementation and visual treatment.
Families: radial ornament, tessellation, recursion, flow fields, parametric
curves, optical art, minimal abstraction, organic abstraction, emergent
systems, expressive geometry. All tasks request static artwork; no animation
or user interaction is required.

Use the existing Artsy evaluation CLI for a Cairo baseline:

```sh
make eval ARGS="--dataset evaluation/generative-art-v1/prompts.jsonl --execution-only --output eval-results/generative-art-v1-cairo"
```

## p5.js with OpenCode

From the repository root, start Docker and set the credentials for your chosen
Inspect model provider. For example, with `OPENAI_API_KEY` set:

```sh
uv run inspect eval evaluation/p5js.py@p5js --model openai/gpt-4.1 --max-samples 2
```

Add `--limit 1` for a smoke run. Inspect builds the sandbox images on first
use. Each sample gives OpenCode the original brief and a seeded preview
command. The scorer takes the final `sketch.js` and renders it in a separate
offline container using p5.js 1.11.3. A successful 1920×1200 PNG earns
`render_valid = 1`. The mean is the fraction of sketches that render.

Open the run with `uv run inspect view`. Each scored sample includes its
family and seed, the submitted source when available, and the image for a
successful render. Use those images for the blind artistic review below.

## Dataset and review

Keep this file frozen, out of SFT/RL prompt pools, and screen
future training prompt pools for semantic overlap. Prompts are authored
independently of OpenProcessing; no corpus-level near-duplicate check has
been performed. Family labels are analysis metadata, not implementation
instructions. This is a pilot benchmark, not a validated human-rated dataset.

Suggested blind pairwise evaluation: compare the rendered images with the
original brief, hide model/runtime labels, randomize left/right order,
allow ties, and separately score prompt adherence, aesthetic quality,
originality, and compositional coherence. Track render success and cost
separately; report results overall and per family. Use multiple independent
ratings to calibrate subjective judgments, and keep the existing safety
regression suite as a separate evaluation. Do not penalize an image for using
a different algorithm from the evaluator's expectations.
