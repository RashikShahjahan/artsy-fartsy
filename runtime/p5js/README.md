# Experimental p5.js runtime

This branch starts a separate creative-coding runtime. The main Artsy training,
submission and evaluation contracts still use ArtCanvas/Python; this prototype
does not change them or make the existing agent emit JavaScript.

Build from the repository root (requires Docker and network access for the build):

```sh
docker build -f runtime/p5js/Dockerfile -t artsy-p5js:prototype .
```

Run self-contained global-mode JavaScript using a fresh offline container:

```sh
docker run --rm -i --network none --memory 2g --cpus 2 --pids-limit 256 \
  --cap-drop ALL --security-opt no-new-privileges --shm-size 256m \
  artsy-p5js:prototype --artsy-size < runtime/p5js/example.js > artwork.png
```

Do not mount host files or credentials into containers executing untrusted
sketches. The browser's own sandbox is not a replacement for container isolation.
This prototype is not a security audit or hardened production boundary.

The image pins p5.js 1.11.3 and Playwright 1.51.0, uses bundled Chromium,
blocks external requests, and returns a PNG on stdout (errors on stderr).
The source must be a self-contained script with global setup/draw functions,
one canvas and no external assets. `--frames N` captures after N draw calls;
default 1. A sketch that stops earlier or needs interaction is unsupported.
The wrapper seeds p5 random/noise; code using other randomness or clock-based
state may still be nondeterministic. Default capture preserves native canvas
size; `--artsy-size` enforces 1920x1200. The 60-second container timeout also
bounds synchronous JavaScript loops.

## Next integration steps

- Make agent prompts and source snapshots language-aware, including JavaScript
  multi-tab sketches and runtime-specific provenance.
- Use the same isolated renderer for preview and independent final submission.
- Add JavaScript-aware source review and rerun all execution/reward tests before
  training; do not reuse Python trajectory/checkpoint contracts silently.
- Import OpenProcessing sketches only after checking engine, individual license,
  source completeness, dependencies and fork lineage. Render them in isolation.
- Preserve author attribution and license provenance; avoid evaluation overlap.

## Evaluation

The separate [generative art benchmark](../../evaluation/generative-art-v1/README.md)
contains original open-ended prompts, not copied OpenProcessing sketches.
It can already evaluate the existing Cairo agent; the p5 agent needs integration
before the same CLI can evaluate JavaScript.
