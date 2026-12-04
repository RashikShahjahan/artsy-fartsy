# Post-training p5.js for fewer render errors and better brief adherence

Keep the balanced 2k reasoning-and-code SFT as the reference. The desired outcome is one self-contained p5.js sketch that renders its first frame and visibly follows the user's brief. Measure both outcomes on realistic briefs with the existing renderer and automated adherence rubric. [Policy contract](../training/p5js_cookbook.py) · [Adherence rubric](../evaluation/abstract-p5js-target-v1/judge-rubric.md)

## What the first GRPO pilot established

The pilot sampled four completions on each of 64 training briefs. Rewards differed within 52 groups. It took one optimizer step from the 2k SFT. On 200 paired evaluation briefs, each model received one attempt under matched sampling and rendering settings.

| Metric | 2k SFT | GRPO step 1 | Paired change |
|---|---:|---:|---:|
| Verified first frame | 159/200 | 145/200 | −7.0 percentage points |
| Browser exception | 36/200 | 49/200 | +6.5 points |
| Rendered, nonuniform, and code-judged 4/4 | 100/200 | 91/200 | −4.5 points |
| Code-judged 4/4 on briefs where both models rendered | 80/119 | 76/119 | −3.4 points |

For rendering, the update gained 26 briefs and lost 40. For the all-attempt pass metric, it gained 34 and lost 43. Approximate paired 95% intervals are −14.9 to +0.9 points for rendering and −13.1 to +4.1 points for the all-attempt pass rate. These intervals use the standard error of within-brief differences. They describe prompt-level uncertainty for these checkpoints. Training-seed variability is unmeasured. [Comparison](../eval-results/p5js-grpo-balanced-2k-pilot-step1-vs-parent/code-judge/comparison.json) · [Per-brief grades](../eval-results/p5js-grpo-balanced-2k-pilot-step1-vs-parent/code-judge/comparison-cases.jsonl)

The saved comparison grades adherence from source. In an earlier 376-frame comparison, code and image judges disagreed on the 4/4 cutoff on 144 frames. Regrade the existing parent and pilot PNGs against the brief to establish a visible-adherence baseline. Use the same anonymous single-image judge and rubric for both models. Record exact blanks as zero, model render failures as unsuccessful attempts, and grader failures as pending for retry. Report both the fraction of all attempts that render and earn 4/4 and the score distribution on briefs where both models rendered. [Judge comparison](../eval-results/abstract-target-v1-low-p5js-rl-code-v1/summary.json)

## Proposed next experiment

1. **Check the proposed training signal using saved outputs.** Score the 256 training rollouts with the image rubric wherever they produced a nonuniform frame. Count how often using the image changes which completions earn credit within each brief. Check that the judge distinguishes correctly paired briefs and images from deliberately mismatched pairs across families and from harder swaps within the same family. Freeze the judge version and settings. Keep the frozen evaluation outputs out of training.
2. **Run a short matched comparison from the original SFT.** Arm A uses the pilot reward. Arm B changes the adherence input to the rendered image. Both use −1 for an attributable submission or execution failure, 0 for a blank or a frame below 4/4, and +1 for a nonuniform 4/4 frame. Keep the same four attempts per brief, prompt schedule, learning rate, frozen-parent KL reference, and render budgets. Use fresh training briefs at every update and fresh on-policy samples per arm after their weights diverge. As an initial budget, compare steps 1, 4, and 8 on a development split. This tests the effect of image feedback and shows how both arms move over several updates. The current trainer supports a single update with code grading. Running this comparison requires image grading and multi-update checkpoint/resume support. [Pilot guide](p5js-reliability-rl.md) · [Trainer](../training/p5js_grpo.py)
3. **Measure both goals on the same briefs.** Track first-attempt render rate, the all-attempt visible 4/4 rate, and visible adherence on jointly rendered briefs. Break down browser exceptions by actual message. Retry infrastructure errors using the saved output. Use paired differences with intervals by brief and fix effort, temperature, token budget, and render seed across arms. Select on development data, then confirm the locked candidate on fresh briefs and another training seed. Prefer a checkpoint with fewer render errors and better visible adherence. An unresolved tradeoff warrants reporting both numbers and keeping the parent.
4. **Use a targeted fallback if errors persist.** Mine browser exceptions from training rollouts and give a teacher the brief, failing code, and first exception with its line. Compare repair against a fresh generation with the same budget. Keep corrected sketches that render and earn high image adherence. Fine-tune on the original brief and the corrected answer to target first-attempt performance. Evaluate on new briefs. Repairs of benchmark solutions must stay out of training.

Run future experiments in tmux on rashik-dev after checking the server checkout, input fingerprints, and renderer image. [Project instructions](../AGENTS.md)
