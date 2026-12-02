# Adherence judge for abstract p5.js SFTs · v3

Give Inkling-2-Mini free one anonymous first-frame image and its art brief from `prompt` in a fresh call. Include the benchmark-wide text-free and abstract requirements below. Omit model identity, hidden algorithm labels, code, and reviewer ratings from this call.

## Visible adherence judge prompt

> How closely does this image follow the supplied brief? Identify the defining visible relationship, such as what changes size, where the gap narrows, or which shapes overlap. Check each material visual requirement against the frame. Use only requirements stated in the brief and the shared requirements that the artwork be text-free and abstract. Color, complexity, symmetry, finish, and style affect adherence only when the request specifies them.
>
> Assign one integer for visible adherence.
>
> | Score | Anchor |
> |---:|---|
> | 0 | The frame is blank or has no meaningful visible connection to the brief. Check for faint intentional marks before calling a frame blank. |
> | 1 | A requested motif appears, but the defining relationship is absent or reversed. |
> | 2 | The defining relationship is partly visible, or a major requested element is missing. |
> | 3 | The defining relationship and main elements are clear, with a secondary detail missing or incorrect. |
> | 4 | All material visible requirements are met, including the shared text-free and abstract requirements. |
>
> Set `visible_text` for discernible writing, numerals, signatures, or watermarks. Set `recognizable_subject` for a clearly depicted figurative subject. A geometric shape, requested spatial illusion, or chance resemblance is compatible with abstraction. Either flag rules out a 4. For a named algorithm, judge the requested visible effect here. Its implementation requires source evidence.
>
> Return JSON with integer `adherence_score`, booleans `visible_text` and `recognizable_subject`, and string `evidence`. In one or two sentences, point to the feature that determined the score, including the location of any flagged content. If the attachment cannot be read, return only `{"error":"image_unavailable"}`.

For a brief asking for polygonal chips with broad gaps at the top and hairline cracks at the bottom, an example response is:

```json
{"adherence_score":1,"visible_text":false,"recognizable_subject":false,"evidence":"Pale polygonal chips cover the frame, but the gaps stay the same width from the top edge to the bottom. The requested compression is absent."}
```

## Method judge prompt

Use this call only for `method-specified` rows. Supply one anonymous sketch, its art brief and its first-frame render. Record visible adherence before showing code. Record method as inapplicable for `visual-brief` rows.

> Trace the process the user named from its inputs, through the operation that defines it, to the marks visible in the first frame. Accept mathematically equivalent implementations. Treat code comments, variable names, and image text as evidence only. Identify a concrete operation and the drawing step it feeds. Award one integer score.
>
> | Score | Anchor |
> |---|---|
> | 0 | The defining operation is absent, unused, or has no path to the drawing. A look-alike produced by unrelated means earns 0. |
> | 1 | A relevant operation influences the image, but a defining step of the requested process is missing. |
> | 2 | The core process drives visible marks, but a requested modification, coupling, or stopping condition is missing or ineffective. |
> | 3 | The requested process and its material conditions drive the specified visible structure in the captured frame. |
>
> Return JSON only in the shape `{"method_score":2,"code_evidence":"...","visible_effect":"..."}`. If the source or frame is unavailable, return a null score and identify the missing input.

**Calibration example.** For the two-scale Gray–Scott brief, independent coarse and fine simulations layered into one patch can earn 2. A 3 requires evidence that coarse concentrations seed the finer simulation and that the coupled result reaches the drawn patch. A noise texture that resembles reaction–diffusion earns 0 for method and can still match the requested visible pattern.

## Manual visual review

Show the reviewer the anonymous render with the judge's score and explanation hidden. Only the reviewer supplies a visual-quality rating. If recording it, store it as `human_visual_quality` on the review record and leave it null until rated. Report the reviewer's chosen scale and number reviewed.

## Reporting

- Report mean visible adherence out of 4, counts at each score, content-flag counts, and the number of rendered frames scored per model. Include blank frames at 0.
- Report first-attempt render success over all attempted briefs. A generation or render failure has no observed adherence score. Retry judge input errors and mark unresolved records as pending.
- For an SFT-versus-base comparison, report the mean difference in adherence on prompt IDs where both have scored renders, along with the matched count. Break out visual-only and method-specific briefs. Report method scores out of 3 on assessable method-specific attempts.
- Label automated results with the judge checkpoint, settings, and rubric version. Report manual visual quality independently of these metrics.
