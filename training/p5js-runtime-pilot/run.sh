#!/usr/bin/env bash
# Run from ~/artsy-fartsy in a tmux session on rashik-dev.
set -euo pipefail
umask 077
pilot_python=${PILOT_PYTHON:-python}
script_dir=$(cd "$(dirname "$0")" && pwd)
parent=checkpoints/inkling-mini-double-pass-balanced-2k-reasoning-and-code-r64-paid-20261207
run_dir=${1:-checkpoints/p5js-runtime-grpo-double-pass-2k}
eval_dir=${2:-eval-results/p5js-runtime-grpo-double-pass-2k}
briefs="$script_dir/briefs.jsonl"

test "$(hostname -s)" = rashik-dev
echo "b7b3e972f9483ec0cf8c503264e41e7696d4dde1e0be2590f3ec7c1fef8c5417  $briefs" | sha256sum -c -
image=$("$pilot_python" -c 'from training.p5js_render import prepare_renderer_image; print(prepare_renderer_image())')
options=(--parent-final "$parent/final.json" --parent-manifest "$parent/manifest.json"
         --prompts "$briefs" --run-dir "$run_dir" --image "$image" --reward runtime
         --groups 64 --group-size 4 --learning-rate 1e-5 --kl-beta 0.02
         --seed 20261204 --concurrency 8 --render-concurrency 2)

"$pilot_python" -m training.p5js_grpo "${options[@]}" --no-update
"$pilot_python" -c '
import json, sys
with open(sys.argv[1]) as stream:
    summary = json.load(stream)
if summary["completions"] != 256 or summary["differing_groups"] == 0:
    raise SystemExit("No complete, informative runtime pilot batch")
print("Groups containing both runtime outcomes:", summary["differing_groups"], "of 64", flush=True)
' "$run_dir/summary.json"
"$pilot_python" -m training.p5js_grpo "${options[@]}"
"$pilot_python" -m evaluation.p5js_runtime_pilot --pilot "$run_dir" --output "$eval_dir" --image "$image"
