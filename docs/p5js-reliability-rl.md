# RL environment for reliable first-frame p5.js sketches

## Interactive Pi environment

Pi receives an art brief and an empty workspace. It chooses when to use its built-in tools and when to finish. It can write or edit `/home/artsy/sketch.js`, run the seeded renderer with `bash`, and open the resulting PNG with `read`. The brief includes the render command and seed. Errors appear in shell output.

Each episode has a default budget of 32,768 artist output tokens, including reasoning and tool calls. Set `-T token_limit=65536` to change it. Pi can finish early. When it finishes or reaches the budget, the grader reads the current saved file. A preview is optional. An edit made after the last preview is the version that counts.

A missing, invalid, or failed sketch earns −1. An exactly uniform frame earns 0. For other frames, the image judge sees the brief and final PNG and awards visible adherence on the existing 0–4 rubric. The terminal reward is that score divided by four. The judge runs outside the artist’s budget. Worker failures retry the same source once. An unresolved worker or grading error fails the sample. Inspect records the artist’s tool calls and the final source and frame used for scoring. The grader independently renders the saved source with the per-brief seed.

From the repository root on rashik-dev, use the Inspect environment with `TINKER_API_KEY` configured. The example runs one base-model episode using a frozen brief. Set `--model` to the artist and `--model-role grader=...` to the vision-capable grader.

```sh
export TINKER_BASE_URL=https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1
artist='openai-api/tinker/thinkingmachines/Inkling-2-Mini:peft:65536:free'
image=$(.eval-venv/bin/python -c 'from training.p5js_render import prepare_renderer_image; print(prepare_renderer_image())')
docker compose -f evaluation/p5js-interactive-compose.yaml build
.eval-venv/bin/inspect eval evaluation/p5js_interactive.py@p5js_interactive \
  -T prompts=evaluation/abstract-p5js-target-v1/prompts.jsonl -T image="$image" \
  --model "$artist" --model-role "grader=$artist" --extra-body '{"separate_reasoning":true}' \
  --sandbox-prebuilt --limit 1
```

The integration tests use scripted responses with the real Pi binary and renderer. Run `P5JS_PI_TEST_IMAGE="$image" .eval-venv/bin/python -m unittest evaluation.test_p5js_interactive` after building the agent image.

Each JSONL row supplies `id`, `prompt`, and optionally `seed`. Relative prompt paths resolve from the repository root. The environment produces scored episodes for inspection.

## Interactive GRPO

Use the settings from Cerebellum Labs’ [full run](https://github.com/Cerebellum-Labs-AI/kernel-optimization/blob/claude/practical-albattani-i6jffd/kopt/rl_full.sh), [training code](https://github.com/Cerebellum-Labs-AI/kernel-optimization/blob/claude/practical-albattani-i6jffd/kopt/rl.py) and [experiment notebook](https://github.com/Cerebellum-Labs-AI/kernel-optimization/blob/claude/practical-albattani-i6jffd/NOTES.md). The launcher overrides the Python defaults for batch size and learning rate.

| Setting | Pi training default |
|---|---|
| Starting model | Base Inkling-2-Mini, LoRA rank 32 |
| Collection round | 128 briefs × 4 independent episodes, one render seed per brief |
| Sampling | Temperature 1.0, effort 0.3, 24,576 generated tokens across all artist turns |
| Advantage | Terminal reward minus the brief’s mean reward. Omit tied groups from training and keep them in reported outcomes. |
| Update | Shuffle retained episodes and use importance sampling in batches of 32, including the last partial batch. No KL penalty or PPO clipping by default. |
| Adam | Learning rate `5e-5`, betas 0.9 and 0.95, epsilon `1e-8` |

A round collects 512 episodes and takes up to 16 optimizer steps. Every sampled artist token gets its episode’s advantage. Earlier messages, tool results and images provide context with zero direct loss. Token microbatches control memory within a step.

Cerebellum started from a checkpoint trained on repairs and optimized first attempts. Pi starts from base, can revise a saved sketch and receives the final image reward described above. Use their full-run budget from the start. They used 16,384 tokens for the first six rounds and then raised the cap.

### Running one round

Verify the checkout, prompt manifest and renderer on `rashik-dev` before launching in tmux from `~/artsy-fartsy`. The following smoke test collects 16 episodes without training. The example file has only 64 briefs.

```sh
uv sync --project training/inkling --locked --extra pi
py=training/inkling/.venv/bin/python
export TINKER_BASE_URL=https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1
image=$("$py" -c 'from training.p5js_render import prepare_renderer_image; print(prepare_renderer_image())')
docker compose -f evaluation/p5js-interactive-compose.yaml build
"$py" -m training.p5js_pi_grpo \
  --prompts training/p5js-runtime-pilot/briefs.jsonl --groups 4 --no-update \
  --image "$image" --run-dir checkpoints/p5js-pi-grpo-smoke
```

For a training round, supply a verified JSONL manifest with 128 distinct briefs, omit `--groups` and `--no-update`, and use a new directory. The loader uses the first 128 rows and checks the whole file against the frozen 200 by ID and normalized text. Rerunning with the same settings reuses completed episodes. For the next round, pass the prior `final.json` to `--parent-final`, change the prompt manifest and seed, and use a fresh directory. This restores weights and Adam state. Each invocation runs one round.

### Proposed experiments

Run experiments 3 and 4 with one shared control. All three policies start independently from base Inkling-2-Mini. Keep the recipe above fixed. Evaluate untrained base in both modes as a reference.

| Policy | Training episode | Training briefs | Evaluation |
|---|---|---|---|
| A | One submission, no preview or revision | Balanced random sample | One submission and interactive Pi |
| B (shared control) | Interactive Pi | Same briefs in the same order as A | One submission and interactive Pi |
| C | Interactive Pi | Enriched for differences between successful renders | One submission and interactive Pi |

#### 3. Does training with revisions help when Pi has tools at inference?

Compare **B against A with interactive Pi at evaluation**. This is the primary comparison. Evaluate A and B separately in single-submission mode to see whether either learns a better first draft. Report how much each policy gains when tools are available. A single submission is a fresh attempt with no feedback, independent of any intermediate file saved during Pi use.

Use the same brief text, render seed, sampling seed schedule, output cap, final PNG grader and optimizer for both arms. In A, allow one complete write of `sketch.js` and stop before any tool feedback. In B, allow the usual Pi tools. Log preview reads, edits, actual tokens, renderer calls and elapsed time. If A costs less, require a predeclared noninferiority margin before claiming it preserves quality.

Use `--mode one-write` for A and `--mode interactive` for B and C. One-write makes a single Inspect model request with only the write tool. It skips the Pi CLI so there is no automatic turn after the write. Both modes use the same sandbox, final renderer, scorer and training code. Their tool declarations and system context differ, so this measures the effect of the complete training setup. A missing, malformed or multiple write earns −1. A complete write at the token boundary is eligible for grading.

#### 4. Does selecting briefs with varied visual outcomes improve the art?

Compare **C against B with interactive Pi at evaluation**. Draw B’s schedule uniformly within each visual family and prompt mode. Screen a training-only candidate pool with four independent base Pi episodes per brief. Flag briefs with at least two nonuniform renders whose adherence scores differ by at least two points on the 0–4 scale. A crash alone never qualifies a brief.

For C, draw half of each stratum from flagged candidates and fill the remaining slots uniformly from the unused candidates in that stratum. If too few qualify, fill the shortfall randomly and report the actual enrichment against B. Freeze both schedules before training. Use fresh policy draws and seeds for training. Count screening cost separately and report the fraction of tied groups, retained episodes and optimizer steps for each arm.

Evaluate on ordinary held-out briefs. Check a blind sample of high- and low-scoring pairs to see whether the selection rule finds visible differences people care about. This design estimates the effect of selection for interactive training only. A fourth arm would be needed to measure whether selection works differently for one-write training.

#### Screening and training commands

Set `pool`, `dev` and `confirmation` to the three verified JSONL paths. Each candidate needs `id`, `prompt`, `visual_family` and `prompt_mode`. Each reserved row needs `id` and `prompt`. Separate related source material before screening. The schedule builder checks IDs and normalized text against the reserved files and the frozen 200. It cannot identify paraphrases.

For six rounds of 128 briefs across 20 family and prompt-mode combinations, provide at least 39 distinct candidates per combination. Use a larger pool so selection can change which briefs appear. The 64-brief smoke input is too small. Keep the original candidate file unchanged between screening and schedule creation.

```sh
n=$("$py" -c 'import pathlib, sys; print(len(pathlib.Path(sys.argv[1]).read_bytes().splitlines()))' "$pool")
root=checkpoints/pi-brief-selection
"$py" -m training.p5js_pi_grpo --mode interactive --no-update \
  --prompts "$pool" --groups "$n" --group-size 4 --seed 1000000 \
  --image "$image" --run-dir "$root/screen"
"$py" -m training.p5js_pi_schedule --candidates "$pool" \
  --screening-run "$root/screen" --held-out "$dev" --held-out "$confirmation" \
  --selection-seed 42 --training-seed 2000000 --rounds 6 --groups 128 \
  --output-dir "$root/schedule"
```

Inspect `schedule/manifest.json` before training. It records each round’s seed, file hashes, priority shortfalls and actual share of flagged briefs. If both schedules have similar shares, there is little difference to test. Screening costs four extra episodes per candidate and its draws never supply gradients.

Run each arm independently from base. These first-round examples use the manifest’s initial training seed.

```sh
"$py" -m training.p5js_pi_grpo --mode one-write --seed 2000000 --image "$image" \
  --prompts "$root/schedule/random/round-001.jsonl" --run-dir "$root/A/001"
"$py" -m training.p5js_pi_grpo --mode interactive --seed 2000000 --image "$image" \
  --prompts "$root/schedule/random/round-001.jsonl" --run-dir "$root/B/001"
"$py" -m training.p5js_pi_grpo --mode interactive --seed 2000000 --image "$image" \
  --prompts "$root/schedule/enriched/round-001.jsonl" --run-dir "$root/C/001"
```

For round 2, use `round-002.jsonl`, seed `2000512` and a fresh `002` directory. Pass the previous checkpoint from the same arm, for example `--parent-final "$root/A/001/final.json"` for A. Use the manifest’s seeds for subsequent rounds. Each round’s `summary.json` reports outcomes, artist tokens, timing and attempted tool calls. Preview counts track bash calls mentioning the renderer, so a command running it multiple times counts once.

### Checkpoint decisions

Start with A and B. Their first six rounds require 6,144 training episodes combined. Reuse B’s checkpoints for C’s comparison. Six rounds across all three arms require 9,216 training episodes per training seed, excluding screening and evaluation. A full 30 rounds across all three would require 46,080. Run on `rashik-dev` in tmux after verifying the checkout, manifests and renderer.

Use 60 fixed development briefs balanced across ten visual families and both prompt modes. Evaluate at baseline and every six rounds with matched seeds, temperature 0.7, effort 0.3 and a 24,576-token cap. The native comparison runner applies these settings to both modes. The standalone Inspect task has its own defaults. Split related briefs and source material together, keeping training, development, confirmation and the frozen 200 separate.

```sh
"$py" -m evaluation.p5js_pi_compare --prompts "$dev" --image "$image" \
  --output-dir "$root/dev/base"
for arm in A B C; do
  "$py" -m evaluation.p5js_pi_compare --prompts "$dev" --image "$image" \
    --checkpoint "$root/$arm/006/final.json" --output-dir "$root/dev/$arm-006"
done
```

Each invocation writes `one-write.json`, `interactive.json` and Inspect logs. Pair rows by brief ID and check both seeds before comparing scores. A failed submission is scored. An incomplete evaluation has no mean reward. Use `--frozen-200` in place of `--prompts "$dev"` only for the final comparison.

Use mean terminal reward per attempted brief for the two primary comparisons. Report 4/4 rate, render failures, token use and blind visual preference with ties. Separate infrastructure retries from artist failures. Use paired intervals by brief and replicate training seeds before attributing gains to training. Predeclare the minimum worthwhile gain, visual preference tolerance and confirmation sample size. Confirm promising changes on fresh briefs with Holm correction across decision tests. Keep the incumbent when evidence is inconclusive. Compare the selected policy with base once on the frozen 200.

## Runtime-only pilot from the double-pass 2k SFT

The runtime arm gives +1 for a verified first frame, including a uniform frame, and −1 for a confirmed submission or execution failure. Worker failures remain pending and a retry reuses saved completions. The training ledger records blank frames and browser exceptions separately. Only the held-out evaluation uses the visible-adherence judge.

Run `bash training/p5js-runtime-pilot/run.sh` from `~/artsy-fartsy` in tmux on rashik-dev. Set `PILOT_PYTHON` to the interpreter with the pinned Inkling packages. Optional positional arguments select the training and evaluation output directories. Rerunning with the same directories resumes from saved samples and committed weights.

The launcher uses the evaluated seed-20261129 double-pass SFT state and sampler. It requests the explicit free 65,536-context Inkling-2-Mini base for sampling, reference log probabilities, and the training update. The frozen 64 briefs come from the balanced 4k queue reserves and exclude the parent SFT and frozen benchmark. They cover ten visual families, with 32 visual and 32 method-specified briefs.

| First pilot setting | Value |
|---|---|
| Update | 64 prompt groups × 4 completions, one full-batch optimizer step |
| Adam | Learning rate 1e-5, betas 0.9 and 0.95, gradient norm cap 1.0 |
| GRPO | Within-brief standardized reward, PPO clip 0.2, KL coefficient 0.02 against the frozen parent |
| Sampling | Temperature 0.95, effort 0.2, up to 16,384 generated tokens, training seed 20261204 |
| Concurrency | 8 sampling requests, 2 renders |

The launcher reports the count of groups containing both runtime outcomes before the update. The paired evaluation then draws one completion per arm on each of the 200 frozen briefs using its original sampling and render seed. Read `comparison.json` for counts and paired changes in render success, visible 4/4, browser exceptions, and blanks, plus visible 4/4 on jointly rendered briefs. The training and evaluation directories retain the per-attempt records.

Start from the reasoning-and-code SFT. It produced a first frame on 142 of 200 briefs, and the reviewer preferred it to base on 64 of 100 decisive blind picks. Train for a higher chance that one request returns a working sketch that visibly attempts the brief. The reviewer owns visual quality.

## Episode

| Component | Proposed behavior |
|---|---|
| Observation | One training brief with the same text-free, abstract, static p5.js contract used at inference. |
| Action | One assistant completion. Use the deployed final-channel extraction and submit its JavaScript unchanged. HTML documents and truncated completions fail. |
| Transition | Run the submitted source in a fresh, offline copy of the pinned p5.js 1.11.3 renderer. Capture frame one at 1920 × 1200 and pixel density 1. Use the benchmark's canvas, source-size, memory, CPU and time limits. |
| Termination | Stop on a valid captured frame, a submission error, a browser exception, or exhaustion of the sketch budget. There is one submission per episode. |
| Training feedback | One terminal reward. Log the failure phase, first browser exception and sketch line, elapsed time, seed, source hash, and PNG hash when available. The first-attempt policy sees only the original user request. |

The single-turn trainer uses the renderer and final-response extraction already exercised by the experiment. It validates the balanced 2k reasoning-and-code parent and uses that parent's sampler as its frozen KL reference. [Renderer](../runtime/p5js/render.py) · [Sampling and extraction](../evaluation/inkling_pilot/artist_keeper_sample.py) · [p5.js trainer](../training/p5js_grpo.py)

## Terminal reward

Use three outcomes for the first pilot, with code-only adherence at a 4/4 cutoff.

| Reward | Outcome |
|---:|---|
| −1 | The model returned no usable JavaScript, the sketch raised an exception, exceeded its time or memory budget, or failed the canvas contract. |
| 0 | A valid frame is exactly uniform after compositing onto the review background, or the code judge scores adherence below 4/4. |
| +1 | The frame passes the execution contract, has visible variation, and the code judge scores adherence 4/4. |

The middle tier gives the policy credit for getting past execution. Track the entire 0–4 distribution and the content flags. Audit the threshold on training-distribution samples before tuning it. For method-specified briefs, use the existing source-and-image method check on validation to detect shortcuts.

For a verified nonuniform frame, free Inkling-2-Mini receives the brief and exact submitted JavaScript. It traces the code to infer how well the first frame would match the brief. Pixel entropy, coverage, drawing-call count, execution speed within budget, and code length earn no extra points. Human picks stay outside the reward. [Code judge prompt](../training/p5js_cookbook.py)

Distinguish environmental errors from model outcomes. A failed control render, unavailable worker, or invalid judge response makes the episode pending. Retry the same source, seed, and grading configuration after recovery. Persist successful stages by input fingerprint so a retry cannot silently resample a sketch. For ambiguous container kills, record the watchdog and container state before assigning blame.

The verifier attributes a memory failure when the sketch has started, Docker records an OOM kill, the container's own kernel counters confirm an OOM kill at its 1 GiB limit, and a reference sketch passes on the worker. An unexplained exit 137 remains pending.

## Make failures observable before training

The skipped-pair audit found 79 nominal frame timeouts with browser exceptions on replay. Race first-frame completion against host-observed browser errors and a wall-clock watchdog. Capture the first error even if it occurs during setup or draw. Keep the watchdog outside the browser event loop so it can stop synchronous runaway code. Derive status and dimensions from the renderer and inspected canvas. Check the fixed reference sketch on suspect worker failures.

Use small, newly authored fixtures to check the grader in both directions:

| Fixture and control | Expected outcome |
|---|---|
| HTML shell around a valid inline sketch, then the raw JavaScript | Format failure, then render success. |
| A bare Canvas 2D method, a missing helper, or a local variable hiding a p5 function | Immediate exception with the offending sketch line. A valid p5 or drawingContext equivalent succeeds. |
| A path loop whose index wraps forever, then a bounded version | First-frame budget exceeded, then render success. A cheap, correct version earns the same full reward as a more expensive correct version within budget. |
| Offscreen geometry on a textured background, then coordinates mapped into the canvas | Both may render. The first has no requested geometry and should receive zero adherence credit for the missing subject. |
| A simulation that reaches an empty state, an empty geometry generation, or pixel writes that never reach the canvas | Background-only render gets 0. The corrected version must show its requested pattern. |
| A nearly white one-line print matching its brief, and the same print paired with an incompatible brief | The matching sparse drawing can receive +1. Swapping the brief tests whether the judge rewards irrelevant marks. |

## Training distribution and rollout

Start with new briefs grouped by visual family and algorithm. Include ordinary production-like briefs alongside ones that naturally exercise paths and clipping, recursion and bounds, projection, cellular systems, pixel buffers, and bounded iteration. Include easy sparse compositions as well as heavy simulations. Split brief families of near-duplicates and source lineages before sampling. Keep the frozen 200 prompts, their generated solutions and diagnostic repairs out of policy training. They have already informed this design, so use new untouched briefs as a final confirmation set.

For a dry run on rashik-dev, score 64 training briefs with 4 independent completions per brief, with no weight update. Match the precursor's effort, sampling temperature, and token cap initially (0.2, 0.95, and 16,384). Within each four-completion group, hold the **render seed** fixed and vary the **sampling seed**. Measure the failure mix, reward distribution, judge calls, wall time, and fraction of groups with differing rewards. Have a reviewer spot-check borderline adherence calls, especially faint marks and background-only images.

If the verifier behaves as intended, use group-relative updates with the reasoning-and-code SFT as the frozen KL reference. Give equal-reward groups zero task advantage. Retain them in reliability metrics even when they provide no task gradient. If almost all groups are unanimous, adjust training prompt difficulty or group size before committing to a longer run. The proposed 64 × 4 pilot is a cost and signal check, not a power calculation.

## Checkpoint decision

Compare each candidate with its frozen SFT parent on held-out briefs using matched render seeds, generation settings and one attempt each. Use separate prompt IDs for checkpoint selection and the final confirmation. Report rates over all attempted briefs and paired uncertainty by brief.

1. **First-attempt usable frame rate** is the main metric: fraction with reward +1. Also report raw render success so the cause of a gain is visible.
2. **Regression counts** cover syntax and format, runtime exceptions, genuine execution limits, exact blanks, and rendered but visibly off-brief frames. Report infrastructure failures separately.
3. **Human visual preference** compares anonymous matched outputs with the model identity and adherence score hidden. Include ties and the number of briefs on which both rendered. Check for repeated safe compositions or lost detail, including on formerly reliable prompt families.
4. **Decision:** prefer a checkpoint that improves first-attempt usable frames and preserves the reviewer's preference within a tolerance agreed before seeing results. If the gain comes mainly from a generic motif that earns 4/4, revisit the verifier before continuing training.

The single-turn benchmark measures initial submissions. Use the interactive Pi task above to measure the final saved sketch after autonomous tool use.

## Using the environment

Install the benchmark's Python 3.12 environment from the repository root with `uv sync --locked --project training/inkling`. Run `make test-inkling` for the offline renderer and reward checks. The profile pins Tinker 0.40.1, Cookbook 0.7.1, TML renderers 0.5.0 and Pillow 11.3.0 independently of the core environment.

For an experiment, run from `~/artsy-fartsy` on rashik-dev and activate the environment with `source training/inkling/.venv/bin/activate`. The worker must have the pinned benchmark image available locally. Build the verifier overlay once and share the immutable image ID across workers.

```python
from functools import partial
import tinker
from training.p5js_cookbook import P5EnvFactory
from training.p5js_render import prepare_renderer_image, render_sketch

image = prepare_renderer_image()
make_env = await P5EnvFactory.create(tinker.ServiceClient(), partial(render_sketch, image=image))
env = make_env(brief, render_seed)
observation, stop = await env.initial_observation()
# Pass the policy sampler's token IDs and actual stop reason, including length termination.
result = await env.step(sequence.tokens, extra={"stop_reason": sequence.stop_reason})
```

Create a fresh environment for each sampled completion. Use the same `render_seed` within a prompt group. The pilot validates the balanced 2k parent's original `final.json` and `manifest.json`.

## Running the one-update pilot

On rashik-dev, activate the native Inkling environment and run from `~/artsy-fartsy` in tmux. Use the balanced 2,000-example reasoning-and-code run with seed `20261129`, LoRA rank 64, and final SFT step 125. Set `pilot_parent_dir` to that run's directory. The training JSONL takes a plain `prompt` and an optional string `id` on each row. The trainer selects the first `--groups` rows in file order and rejects duplicate briefs, duplicate IDs, and exact matches against the frozen benchmark.

```sh
pilot_image=$(python -c 'from training.p5js_render import prepare_renderer_image; print(prepare_renderer_image())')
python -m training.p5js_grpo \
  --prompts path/to/training-prompts.jsonl \
  --parent-final "$pilot_parent_dir/final.json" \
  --parent-manifest "$pilot_parent_dir/manifest.json" \
  --run-dir path/to/pilot-run --image "$pilot_image" \
  --groups 64 --group-size 4 --concurrency 8 --render-concurrency 2 --no-update
```

The run directory stores sampled token IDs, behavior log probabilities, actual stop reasons, rendering artifacts, and terminal grades. Retry with the same settings to fill pending episodes from the saved samples. After reviewing `summary.json`, rerun the command with `--no-update` removed to reuse the completed rollouts and apply one optimizer step. Add `--update-groups N` to restrict the update to the first N complete groups in input order. The default is to use all groups. The update requires at least one selected group with a nonzero task advantage on sampled tokens.

Before an optimizer update, changing the judge or reward cutoff regrades the saved samples and rebuilds the summary. Compatible frames can be reused. The run records these settings in `reward-contract.json`. Once an optimizer update is committed, use a new run directory to train with a different reward.

By default, the trainer sends all selected completions with sampled tokens in one backward pass. Set `--microbatch-tokens N` to cap input tokens per pass and accumulate gradients across passes before the single optimizer step. An existing update keeps its saved cap or full-batch setting when the flag is omitted. The trainer writes the new state and sampler paths to `final.json`.

## Reproducing the frozen image-judge baseline

Activate the native environment, configure its Tinker credentials, and run these commands from the repository root. The output directory holds a per-case reward ledger, a summary by model, the input and code fingerprints, and the verified frames. The code-only eval below grades the same verified submissions.

```sh
image_id=$(python -c 'from training.p5js_render import prepare_renderer_image; print(prepare_renderer_image())')
P5JS_TEST_IMAGE="$image_id" python -m unittest discover -s tests -p 'test_p5js*.py' -v
python -m evaluation.replay_p5js_rl \
  --run eval-results/abstract-target-v1-low \
  --output eval-results/abstract-target-v1-low-p5js-rl-v3-replay \
  --image "$image_id" --concurrency 4
```

## Frozen eval replay

All 600 saved completions received a terminal reward on rashik-dev. Each model answered the same 200 briefs. The replay preserved the original model tokens and render seeds. Of 385 verified frames, eight were exactly uniform. Of the remaining 377, 372 matched the archived v3 judgment's PNG hash and five required a fresh Inkling grade.

The 3/4 and 4/4 rescores reused all saved frames and judgments. The per-case results, summaries, and input fingerprints are in `eval-results/abstract-target-v1-low-p5js-rl-v2` and `eval-results/abstract-target-v1-low-p5js-rl-v3` on rashik-dev.

| Model | Verified frames | Reward −1 | Reward 0 at 4/4 | Usable at 4/4 | Usable at 3/4 | Usable at 2/4 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 147 | 53 | 75 | 72 (36.0%) | 109 (54.5%) | 135 (67.5%) |
| Reasoning-and-code SFT | 142 | 58 | 97 | 45 (22.5%) | 86 (43.0%) | 124 (62.0%) |
| Code-only SFT | 96 | 104 | 91 | 5 (2.5%) | 26 (13.0%) | 52 (26.0%) |

All 163 submissions formerly labeled as first-frame wait timeouts surfaced a browser exception. The seven archived renderer exits with status 137 split into four confirmed time limits and three confirmed memory limits. The verifier located a sketch line for 175 of the 186 browser exceptions.

All four known blank-looking examples received zero reward. The affine scene and Burning Ship had exactly uniform frames. The hollow cube and inactive automaton produced nonuniform frames with visible adherence 0/4. These four cases informed the verifier design and serve as regressions.

A separate native Cookbook smoke test submitted archived reasoning-and-code tokens, rendered the frame, obtained a fresh 4/4 Inkling grade and returned terminal reward +1. The replay measures the parent models before RL training. Human visual preference remains a separate evaluation.

## Code-only adherence variant

The code-only judge receives the brief and the exact decoded JavaScript from each of the 377 nonuniform verified frames. It estimates the first frame using the 0–4 visible-adherence scale. It uses the same free Inkling-2-Mini model, retry settings, and 4/4 reward cutoff as the image comparison. Execution failures and uniform frames retain their original outcomes. The comparison records both judgments per case and measures agreement on the paired scores.

Inkling returned 376 code judgments. One reasoning-and-code submission remained pending after retries. On the paired results, 109 submissions passed only with the code judge and 35 passed only with the image judge. Counts below use the same 200 attempts per model.

| Model | Image 4/4 | Code 4/4 | Code judgment pending |
|---|---:|---:|---:|
| Base | 72 | 104 | 0 |
| Reasoning-and-code SFT | 45 | 82 | 1 |
| Code-only SFT | 5 | 10 | 0 |

Run from the server checkout with the native Inkling environment.

```sh
python -m evaluation.score_p5js_code \
  --run eval-results/abstract-target-v1-low \
  --replay eval-results/abstract-target-v1-low-p5js-rl \
  --baseline eval-results/abstract-target-v1-low-p5js-rl-v3 \
  --output eval-results/abstract-target-v1-low-p5js-rl-code-v1
```
