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

Use the same prompts and seeds for a p5.js baseline once the JavaScript agent
is wired in. Keep this file frozen, out of SFT/RL prompt pools, and screen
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
