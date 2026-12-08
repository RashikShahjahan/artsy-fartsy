# Abstract p5.js target-distribution evaluation

This frozen set contains 200 independently worded prompts for single-turn, text-free, abstract p5.js drawings. Its sampling reference is the [1,000-prompt teacher dataset](https://huggingface.co/datasets/Rashik24/inkling-2-small-abstract-p5js-1k/tree/b4425ac182199955c9d519fd30dfbae785f8bacc). The two SFT variants trained before these briefs were authored. The set measures performance on that designed distribution. Actual user traffic may have a different mix.

## Coverage

Each of the 100 style–algorithm pairings in training appears twice, once with a visual brief and once with a method-specific brief. The prompts in a pair describe different compositions. Each of the 10 visual families contributes 20 prompts, and each of the 20 target algorithms contributes 10. Every consecutive block of 20 rows includes all algorithms, two rows per visual family, and ten rows of each prompt mode. Use rows 1–20 as a quick comparison and all 200 for reporting. The quick comparison is part of the full set.

## Running a comparison

Send the saved `user_prompt` as one user message to each model. It already contains the art brief, the shared text-free instruction, and the exact p5.js output contract from training. The `prompt` field contains the art brief alone for display. Keep family labels and prompt mode out of the input. Iterate over every selected row in file order. The earlier ten-case comparison selected the first prompt per family, which would discard most of this set.

Use identical effort, temperature, token cap, render seed, first-frame capture, and retry policy for base Mini, code-only SFT, and reasoning-and-code SFT. Record first-attempt render success over all attempted prompts. Give Inkling-2-Mini free the art brief and one anonymous first-frame image at a time. Report absolute adherence on the 0–4 scale, the score distribution, and the matched difference from base with its denominator. The reviewer judges visual quality independently with the automated scores hidden.

The [adherence judge rubric](judge-rubric.md) gives the scoring anchors, evidence format, and method check.

For the 100 method-specific briefs, also inspect whether the code implements the requested process and whether that process contributes to the image. For visual-only briefs, any implementation that delivers the requested image is valid. Report results by prompt mode as well as overall. Family-level results have small sample sizes.

## Overlap audit

The manifest records the training and evaluation file hashes and lexical checks with the common output instructions removed. The audit found zero identical normalized briefs, zero shared IDs, and zero shared complete sentences of at least five words. The closest wording matches were reviewed. Named algorithms and related visual concepts intentionally recur. Keep these prompts out of future training pools.

## Interactive Pi evaluation

The Inspect task `p5js_interactive_200` runs one token-budgeted Pi episode per frozen brief. It verifies the JSONL against the benchmark manifest and preserves all 200 case IDs, their order, render seeds, and art instructions. It replaces the final sentence about returning JavaScript with the Pi file and preview instructions. Family and prompt-mode labels stay in the sample metadata. The artist chooses when to write, render with bash, inspect a PNG with Pi’s built-in read tool, or finish. The terminal score grades the saved file when the artist finishes or uses its output budget. The default is 32,768 generated tokens per brief. Override it with `-T token_limit=65536`.

From `~/artsy-fartsy` on `rashik-dev`, use the pinned Inspect environment and configured Tinker credentials. Run the full evaluation in tmux.

```sh
export TINKER_BASE_URL=https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1
artist='openai-api/tinker/thinkingmachines/Inkling-2-Mini:peft:65536:free'
image=$(.eval-venv/bin/python -c 'from training.p5js_render import prepare_renderer_image; print(prepare_renderer_image())')
docker compose -f evaluation/p5js-interactive-compose.yaml build
.eval-venv/bin/inspect eval evaluation/p5js_interactive.py@p5js_interactive_200 \
  -T image="$image" --model "$artist" --model-role "grader=$artist" \
  --extra-body '{"separate_reasoning":true}' --sandbox-prebuilt \
  --max-samples 4 --retry-on-error=1 --no-fail-on-error
```
