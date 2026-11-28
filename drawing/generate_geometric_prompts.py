#!/usr/bin/env python3
"""Generate reproducible geometric-art prompt specs without model/API calls.

    python -m drawing.generate_geometric_prompts --count 1000 --seed 42

Prompt files use Artsy's existing dataset schema. Geometry lives in metadata.jsonl.
This creates tasks, not reference images, drawing programs, or SFT trajectories.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Callable

from .dataset_specs import validate_specs


VERSION = "artsy-geometric-prompts-v1"
FAMILIES = ("radial", "tiling", "concentric", "recursive", "curves", "mirrored")
SPLITS = ("train", "validation", "test")
# Both drawing.agent_contract and evaluation.render require this output size.
CANVAS_SIZE = (1920, 1200)
DIFFICULTY_BY_LEVEL = {1: "easy", 2: "medium", 3: "hard", 4: "very-hard", 5: "very-hard"}
FAMILY_SKILLS = {
    "radial": ("symmetry", "transformations", "counting", "composition"),
    "tiling": ("procedural_geometry", "counting", "positioning", "relative_geometry"),
    "concentric": ("relative_geometry", "transformations", "counting"),
    "recursive": ("procedural_geometry", "symmetry", "transformations"),
    "curves": ("curves", "procedural_geometry", "relative_geometry"),
    "mirrored": ("symmetry", "transformations", "counting", "positioning"),
}

# The background is separate from the allowed foreground colors. A prompt may
# use a subset of its allowed foreground palette; antialiasing is not a new color.
PALETTES = (
    {"name": "lagoon", "foreground": (("teal", "#167D8D"), ("gold", "#D8A33D")), "background": ("ivory", "#FFF8E7")},
    {"name": "night", "foreground": (("pale gold", "#F4D58D"), ("ice blue", "#A7D8DE")), "background": ("deep navy", "#112B46")},
    {"name": "clay", "foreground": (("terracotta", "#B8543A"), ("dark olive", "#4D5B35")), "background": ("warm cream", "#FFF2D5")},
    {"name": "ink", "foreground": (("charcoal", "#24262B"), ("slate gray", "#637386")), "background": ("white", "#FFFFFF")},
    {"name": "orchid", "foreground": (("violet", "#784BB0"), ("coral", "#E7786B")), "background": ("pale lavender", "#F6F0FA")},
    {"name": "forest", "foreground": (("forest green", "#245842"), ("ochre", "#C48F27")), "background": ("linen", "#F8F2E4")},
    {"name": "cobalt", "foreground": (("cobalt blue", "#2454C6"), ("burnt orange", "#C85B2A")), "background": ("off-white", "#FAF8F1")},
    {"name": "berry", "foreground": (("burgundy", "#832C4A"), ("muted rose", "#C16E85")), "background": ("pale peach", "#FFF0E8")},
)


@dataclass
class Design:
    """One family-specific task, before palette and wording are applied."""

    parameters: dict[str, Any]
    structure: dict[str, Any]
    description: str
    requested_constraints: dict[str, Any]
    uses_lines: bool = False


def digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def radial(rng: random.Random, level: int) -> Design:
    sectors = rng.choice(((4, 6), (4, 6, 8), (6, 8, 10), (8, 10, 12), (10, 12, 16))[level - 1])
    rings = rng.choice(((1,), (1, 2), (2, 3), (3, 4), (4, 5))[level - 1])
    motif = rng.choice(("circle", "diamond", "triangle") if level <= 2 else ("diamond", "triangle", "teardrop", "almond-shaped petal"))
    stagger = rings > 1 and level >= 3 and rng.choice((True, False))
    outlined = rng.choice((True, False))
    parameters = {"motif": motif, "sectors": sectors, "rings": rings, "stagger_rings": stagger,
                  "motif_style": "outline" if outlined else "solid"}
    description = (
        f"a centered radial ornament with {rings} concentric {'ring' if rings == 1 else 'rings'}. "
        f"Place exactly {sectors} equally spaced {motif} motifs in each ring. "
        "Keep the motifs identical in size and orientation relative to their radial spoke within each ring, "
        "with clear gaps between neighboring motifs. "
    )
    if motif != "circle":
        description += "Point each motif outward from the center. "
    if rings > 1:
        description += "Make the motifs in outer rings slightly larger and leave clear gaps between rings. "
        description += (
            "Offset each successive ring by half a sector relative to the previous ring. "
            if stagger else "Align the rings along the same radial spokes. "
        )
        description += "Use {a} for the innermost ring, then alternate whole rings between {b} and {a}. "
    else:
        description += "Use {a} for every motif. "
    description += "Use unfilled outlines for the motifs. " if outlined else "Draw the motifs as solid filled shapes. "
    description += f"Preserve {sectors}-fold rotational symmetry in both the shapes and their colors."
    return Design(parameters, {"motif": motif, "sectors": sectors, "rings": rings}, description,
                  {"motifs_per_ring": sectors, "ring_count": rings, "total_motifs": sectors * rings,
                   "rotation_invariance_degrees": 360 / sectors, "motifs_do_not_overlap": True,
                   "color_rule": "one color per ring; alternate from innermost"}, outlined)


def tiling(rng: random.Random, level: int) -> Design:
    sizes = ((2, 3, 4), (3, 4, 5), (4, 5, 6), (5, 6, 7), (6, 8, 10))[level - 1]
    rows, columns = rng.choice(sizes), rng.choice(sizes)
    kind = rng.choice(("checkerboard",) if level == 1 else ("checkerboard", "triangles", "hexagons"))
    parameters: dict[str, Any] = {"kind": kind, "rows": rows, "columns": columns}
    checks: dict[str, Any] = {"rows": rows, "columns": columns, "all_tiles_fully_visible": True,
                              "finite_patch": True, "gaps_between_tiles": False}
    if kind == "checkerboard":
        motif = rng.choice(("none", "circle", "diamond") if level >= 2 else ("none", "circle"))
        parameters["cell_motif"] = motif
        description = (
            f"a centered rectangular mosaic with {rows} rows and {columns} columns of equal square tiles. "
            "Alternate {a} and {b} in a checkerboard pattern, starting with {a} in the upper-left cell. "
        )
        if motif != "none":
            description += f"Put one small {motif} in the center of every tile, using the other foreground color. "
            checks["cell_motif_count"] = rows * columns
        checks["tile_count"] = rows * columns
        checks["color_rule"] = "checkerboard, upper-left foreground 1"
    elif kind == "triangles":
        alternating = level >= 3 and rng.choice((True, False))
        parameters["alternate_diagonals"] = alternating
        description = f"a centered mosaic built from a {rows}-row by {columns}-column grid of equal squares. "
        description += (
            "Split each square into two triangles. Use a top-left to bottom-right diagonal in the upper-left square "
            "and alternate the diagonal direction in checkerboard order. "
            if alternating else "Split every square into two triangles along its top-left to bottom-right diagonal. "
        )
        description += "Fill the triangle touching the top edge of each square with {a}, and the other with {b}. "
        description += "Keep every triangle boundary visible with a thin contrasting outline from the foreground palette. "
        checks.update({"square_cells": rows * columns, "triangle_count": 2 * rows * columns,
                       "color_rule": "top-edge triangle foreground 1, other foreground 2"})
    else:
        description = (
            f"a centered finite patch of regular flat-top hexagons with {columns} columns of {rows} hexagons each. "
            "Stack the hexagons vertically within each column; shift every second column down by half a hexagon height. "
            "Join shared edges without gaps. Alternate whole columns between {a} and {b}, starting with {a} on the left. "
            "Use thin contrasting outlines from the foreground palette so every hexagon remains distinguishable. "
        )
        checks.update({"tile_count": rows * columns, "color_rule": "alternating columns"})
    description += "Show every tile completely and leave a plain border around the whole patch."
    return Design(parameters, dict(parameters), description, checks)


def concentric(rng: random.Random, level: int) -> Design:
    layers = rng.choice(((3, 4, 5), (4, 5, 6), (6, 7, 8), (8, 10, 12), (12, 14, 16))[level - 1])
    sides = rng.choice((0, 4) if level <= 2 else (0, 3, 4, 5, 6, 8))
    step = rng.choice((0, 10, 15, 20)) if sides and level >= 3 else 0
    parameters = {"layers": layers, "polygon_sides": sides, "rotation_step_degrees": step}
    shape = "circle" if sides == 0 else f"regular {sides}-sided polygon"
    description = (
        f"a centered composition of exactly {layers} unfilled {shape} outlines, all sharing the same center. "
        "Decrease their radii in equal steps from the outside inward, leaving the smallest outline clearly visible. "
        "Alternate outline colors between {a} and {b}, starting with {a} on the outside. "
    )
    if step:
        description += (
            f"Rotate each successive inner polygon {step} degrees clockwise relative to the preceding polygon. "
            "Intersections between rotated outlines are allowed; keep every outline distinguishable."
        )
    else:
        description += "Keep the outlines separate without intersections."
        if sides:
            description += " Give all polygons the same orientation."
    return Design(parameters, {"layers": layers, "polygon_sides": sides}, description,
                  {"outline_count": layers, "common_center": True, "equal_radial_spacing": True,
                   "intersections_allowed": bool(step), "color_rule": "alternating outside inward"}, True)


def recursive(rng: random.Random, level: int) -> Design:
    kind = rng.choice(("binary_tree", "sierpinski"))
    depth = rng.choice(((1,), (1, 2), (2, 3), (3, 4), (4, 5))[level - 1])
    parameters: dict[str, Any] = {"kind": kind, "depth": depth}
    if kind == "binary_tree":
        angle = rng.choice((20, 25, 30, 35))
        scale = rng.choice((0.60, 0.65, 0.70))
        parameters.update({"branch_angle_degrees": angle, "child_length_ratio": scale})
        description = (
            "a vertically balanced, stylized branching tree. Start with one upright trunk, then apply "
            f"exactly {depth} {'round' if depth == 1 else 'rounds'} of symmetric binary branching. "
            f"In each round, extend every terminal segment with two child segments at {angle} degrees "
            f"to either side of its direction; each child is {scale:g} times its parent's length. "
            "Use {a} for the trunk, then alternate {b} and {a} by branching generation. "
            "Keep the construction mirror-symmetric about its vertical centerline, including colors. "
            "Branches may cross if the construction requires it."
        )
        checks = {"branching_rounds_after_trunk": depth, "constructed_segments": 2 ** (depth + 1) - 1,
                  "terminal_branches": 2 ** depth, "mirror_axis": "vertical",
                  "intersections_allowed": True, "color_rule": "alternating generations"}
    else:
        description = (
            f"a Sierpinski triangle made by exactly {depth} {'round' if depth == 1 else 'rounds'} of subdivision. "
            "Start with one upright equilateral triangle. At every round, split each retained triangle into four "
            "equal equilateral triangles and remove the central one. Repeat on all retained triangles. "
            "Fill the final retained triangles with {a}; leave all removed regions as the background color."
        )
        checks = {"subdivision_rounds": depth, "retained_smallest_triangles": 3 ** depth,
                  "mirror_axis": "vertical", "color_rule": "retained triangles foreground 1"}
    return Design(parameters, {"kind": kind, "depth": depth}, description, checks, kind == "binary_tree")


def curves(rng: random.Random, level: int) -> Design:
    kind = rng.choice(("spiral", "waves") if level <= 2 else ("spiral", "waves", "lissajous"))
    parameters: dict[str, Any] = {"kind": kind}
    if kind == "spiral":
        turns = rng.choice(((2, 3), (3, 4), (4, 5), (5, 6), (6, 7, 8))[level - 1])
        clockwise = rng.choice((True, False))
        parameters.update({"turns": turns, "clockwise": clockwise})
        direction = "clockwise" if clockwise else "counterclockwise"
        description = (
            f"a smooth Archimedean spiral in {{a}}, starting at the canvas center and making exactly {turns} "
            f"complete turns outward in a {direction} direction. Increase the radius uniformly with angle "
            "so that consecutive turns have equal radial spacing. Keep the entire outer turn visible."
        )
        checks = {"complete_turns": turns, "radial_spacing": "constant", "curve_count": 1,
                  "direction": direction, "color_rule": "foreground 1"}
    elif kind == "waves":
        count = rng.choice(((2, 3), (3, 4), (4, 5), (5, 6), (7, 8))[level - 1])
        cycles = rng.choice(((1, 2), (2, 3), (2, 3, 4), (3, 4, 5), (4, 5, 6))[level - 1])
        parameters.update({"curve_count": count, "cycles_per_curve": cycles})
        description = (
            f"a centered horizontal band of exactly {count} smooth sinusoidal curves, stacked vertically. "
            f"Each curve makes exactly {cycles} complete cycles from left to right. Give every curve the same "
            "amplitude, phase, and width, and space their centerlines evenly. Keep the amplitude less than "
            "one quarter of the distance between adjacent centerlines so the curves stay distinct. "
            "Alternate {a} and {b} from the top curve downward."
        )
        checks = {"curve_count": count, "cycles_per_curve": cycles, "equal_centerline_spacing": True,
                  "intersections_allowed": False, "color_rule": "alternating top downward"}
    else:
        fx, fy = rng.choice(((2, 3), (3, 4)) if level == 3 else ((2, 3), (3, 4), (3, 5), (4, 5), (5, 7)))
        # A periodic parameterization can retrace an open-looking arc. Exclude
        # phases with that reflection degeneracy so the requested loop is visible.
        phases = [phase for phase in (0, 45, 90)
                  if (fy * phase + (fx - fy) * 90) % 180 != 0]
        phase = rng.choice(phases)
        parameters.update({"x_frequency": fx, "y_frequency": fy, "x_phase_degrees": phase})
        shift = {0: "", 45: " + pi/4", 90: " + pi/2"}[phase]
        description = (
            "a single closed Lissajous curve in {a}, centered on the canvas with equal horizontal and vertical "
            f"amplitude. Trace x = sin({fx}*t{shift}) and y = sin({fy}*t) for 0 <= t <= 2*pi, "
            "then scale and translate it to fit. Preserve the natural crossings and leave the interior unfilled. "
            "Draw only the curve, without axes or formula labels."
        )
        checks = {"curve_count": 1, "closed_curve": True, "x_frequency": fx, "y_frequency": fy,
                  "x_phase_degrees": phase, "intersections_allowed": True, "color_rule": "foreground 1"}
    # Reversing the winding direction or changing phase does not earn a new
    # split group; these near variants should stay together.
    structure = {key: value for key, value in parameters.items()
                 if key not in ("clockwise", "x_phase_degrees")}
    return Design(parameters, structure, description, checks, True)


def mirrored(rng: random.Random, level: int) -> Design:
    pairs = rng.choice(((2, 3), (3, 4), (4, 5), (5, 6), (7, 8))[level - 1])
    motif = rng.choice(("circle", "diamond", "triangle") if level <= 2 else ("diamond", "triangle", "teardrop", "leaf"))
    layout = rng.choice(("straight", "arched")) if level >= 3 else "straight"
    outlined = rng.choice((True, False))
    parameters = {"pairs": pairs, "motif": motif, "layout": layout,
                  "motif_style": "outline" if outlined else "solid"}
    description = (
        f"a bilateral geometric composition with exactly {pairs} matched pairs of {motif} motifs, "
        f"for {2 * pairs} motifs total. Arrange one motif from each pair on the left in a vertical sequence "
        "with evenly spaced heights, then reflect it across the canvas's vertical centerline. "
        "Match each pair's size, color, and reflected orientation exactly. "
    )
    if layout == "arched":
        description += "Make the middle pairs farther from the centerline and the end pairs closer to it, forming two gentle outward arches. "
    else:
        description += "Place every pair the same distance from the centerline to form two straight columns. "
    description += (
        "Alternate {a} and {b} between pairs from top to bottom, using the same color on both sides of each pair. "
        "Keep all motifs separate, with an empty gap along the centerline; do not draw a mirror-axis line."
    )
    description += " Use unfilled outlines for every motif." if outlined else " Draw every motif as a solid filled shape."
    return Design(parameters, {"pairs": pairs, "motif": motif, "layout": layout}, description,
                  {"matched_pairs": pairs, "total_motifs": 2 * pairs, "mirror_axis": "vertical",
                   "motifs_do_not_overlap": True, "axis_motifs": 0, "color_rule": "alternating pairs top downward"}, outlined)


BUILDERS: dict[str, Callable[[random.Random, int], Design]] = {
    "radial": radial, "tiling": tiling, "concentric": concentric,
    "recursive": recursive, "curves": curves, "mirrored": mirrored,
}


def split_for(group_id: str, split_seed: int, ratios: tuple[float, float, float]) -> str:
    # Do not use Python's process-randomized hash(), or the data-generation seed.
    fraction = int(digest({"group": group_id, "split_seed": split_seed})[:16], 16) / 2**64
    if fraction < ratios[0]:
        return "train"
    if fraction < ratios[0] + ratios[1]:
        return "validation"
    return "test"


def make_record(rng: random.Random, family: str, level: int,
                split_seed: int, ratios: tuple[float, float, float],
                holdout_families: tuple[str, ...]) -> dict[str, Any]:
    design = BUILDERS[family](rng, level)
    palette = rng.choice(PALETTES)
    margin_pct = rng.choice((8, 10, 12))
    line_weight = rng.choice(("thin", "medium-weight", "bold")) if design.uses_lines else None
    (a_name, a_hex), (b_name, b_hex) = palette["foreground"]
    bg_name, bg_hex = palette["background"]
    a, b, bg = f"{a_name} ({a_hex})", f"{b_name} ({b_hex})", f"{bg_name} ({bg_hex})"
    presentation = {"canvas_size": list(CANVAS_SIZE), "palette": palette["name"],
                    "foreground_colors": [{"name": a_name, "hex": a_hex}, {"name": b_name, "hex": b_hex}],
                    "background": {"name": bg_name, "hex": bg_hex}, "minimum_margin_percent": margin_pct,
                    "line_weight": line_weight}
    # Neither paraphrases nor difficulty labels make duplicate task specs unique.
    spec = {"family": family, "parameters": design.parameters, "presentation": presentation}
    record_id = "geo_" + digest(spec)[:20]
    group_id = "group_" + digest({"family": family, "structure": design.structure})[:20]
    split = "test" if family in holdout_families else split_for(group_id, split_seed, ratios)
    verb = rng.choice(("Draw", "Create", "Make"))
    subject = design.description.format(a=a_name, b=b_name)
    palette_text = f"Limit foreground colors to {a} and {b}, on a solid {bg} background."
    canvas_text = f"Use a {CANVAS_SIZE[0]} by {CANVAS_SIZE[1]} canvas. Keep geometric proportions undistorted."
    finish_text = (
        f"Leave a clear margin of at least {margin_pct}% of the shorter canvas dimension on every side, with no clipping. "
        "Add no text, signatures, or extra decorations."
    )
    if line_weight:
        finish_text += f" Use clean {line_weight} strokes."
    if rng.choice((True, False)):
        prompt = f"{verb} {subject} {canvas_text} {palette_text} {finish_text}"
    else:
        prompt = f"{canvas_text} {palette_text} {verb} {subject} {finish_text}"
    constraints = dict(design.requested_constraints)
    constraints.update({"canvas_size": list(CANVAS_SIZE), "minimum_margin_percent": margin_pct,
                        "margin_reference": "shorter_canvas_dimension",
                        "foreground_palette_is_allowlist": True, "no_text": True, "no_clipping": True})
    return {"id": record_id, "prompt": prompt, "family": family, "level": level,
            "seed": int(digest(spec)[:8], 16), "difficulty": DIFFICULTY_BY_LEVEL[level],
            "skills": list(FAMILY_SKILLS[family]), "benchmarkSlice": "drawing",
            "contentTheme": "geometric art", "format": "abstract composition",
            "primarySkill": FAMILY_SKILLS[family][0], "artStyle": "geometric",
            "generatorVersion": VERSION,
            "parameters": design.parameters, "presentation": presentation,
            "requested_constraints": constraints, "group_id": group_id, "split": split}


def generate(count: int = 1000, seed: int = 42, families: tuple[str, ...] = FAMILIES,
             levels: tuple[int, ...] = (1, 2, 3, 4, 5),
             split_seed: int = 17, split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
             holdout_families: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """Return unique tasks balanced across family/level combinations.

    The same structural group stays in one split across separate runs when
    split_seed, split_ratios, and holdout_families are unchanged. Ratios are
    approximate: groups, rather than individual examples, receive assignments.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    if not families or len(set(families)) != len(families) or any(f not in FAMILIES for f in families):
        raise ValueError(f"families must be distinct names from {', '.join(FAMILIES)}")
    if not levels or len(set(levels)) != len(levels) or any(v not in range(1, 6) for v in levels):
        raise ValueError("levels must be distinct integers from 1 to 5")
    if (len(split_ratios) != 3 or any(not math.isfinite(v) or v < 0 for v in split_ratios)
            or not math.isclose(sum(split_ratios), 1.0, abs_tol=1e-9)):
        raise ValueError("split_ratios must be three finite nonnegative numbers summing to 1")
    if any(f not in families for f in holdout_families):
        raise ValueError("every held-out family must also be included in families")
    rng = random.Random(seed)
    buckets = [(family, level) for family in families for level in levels]
    rng.shuffle(buckets)
    plan = [buckets[i % len(buckets)] for i in range(count)]
    rng.shuffle(plan)
    seen_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    for family, level in plan:
        for _ in range(1000):
            record = make_record(rng, family, level, split_seed, split_ratios, holdout_families)
            if record["id"] not in seen_ids:
                seen_ids.add(record["id"])
                records.append(record)
                break
        else:
            raise ValueError(
                f"Could not find another unique {family}/level-{level} task after 1000 attempts. "
                "Reduce count, broaden families/levels, or extend the parameter ranges."
            )
    return records


def as_jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)


def to_specs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use the same normalization as teacher trajectory generation.

    Geometry, split membership, and verifier suggestions stay in the sidecar.
    Consumers use spec['prompt'] as the drawing instruction.
    """
    return validate_specs(records) if records else []


def write_dataset(records: list[dict[str, Any]], out_dir: Path, config: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Write model-facing prompts and evaluator metadata separately."""
    prompt_rows = to_specs(records)
    by_id = {row["id"]: row for row in prompt_rows}
    contents = {"prompts.jsonl": as_jsonl(prompt_rows)}
    for split in SPLITS:
        contents[f"{split}.jsonl"] = as_jsonl([
            by_id[row["id"]] for row in records if row["split"] == split
        ])
    contents["metadata.jsonl"] = as_jsonl([
        {key: value for key, value in row.items() if key != "prompt"} for row in records
    ])
    manifest = {
        "generator": "drawing.generate_geometric_prompts",
        "generator_version": VERSION, "config": config, "count": len(records),
        "family_counts": dict(sorted(Counter(row["family"] for row in records).items())),
        "level_counts": dict(sorted(Counter(str(row["level"]) for row in records).items())),
        "family_level_counts": dict(sorted(Counter(f"{row['family']}:{row['level']}" for row in records).items())),
        "split_counts": {split: sum(row["split"] == split for row in records) for split in SPLITS},
        "unique_structure_groups": len({row["group_id"] for row in records}),
        "split_group_counts": {split: len({row["group_id"] for row in records if row["split"] == split}) for split in SPLITS},
        "file_sha256": {name: hashlib.sha256(content.encode("utf-8")).hexdigest() for name, content in contents.items()},
        "notes": [
            "Metadata describes requested properties; no image properties have been verified.",
            "Prompt JSONL follows drawing.dataset_specs; only prompt text is the drawing instruction.",
            "Geometry and split metadata are stored separately by id.",
            "Levels are curriculum tiers, not empirically measured model difficulty.",
            "Split ratios are approximate because structure groups stay together.",
            "Grouping blocks recolor/paraphrase leakage; shared templates and nearby parameters remain similar.",
            "Held-out families always go to test, in addition to normally hashed test groups.",
            "No reference images, drawing programs, rewards, or agent trajectories are generated.",
        ],
    }
    contents["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"Output path is not a directory: {out_dir}")
    existing = [name for name in contents if (out_dir / name).exists()]
    if existing and not force:
        raise ValueError(f"Output files already exist in {out_dir}; use another directory or --force")
    if existing and force:
        try:
            previous = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = None
        if not isinstance(previous, dict) or previous.get("generator") != "drawing.generate_geometric_prompts":
            raise ValueError("Refusing to overwrite files without a geometric-generator manifest; use a new output directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Stage all output before replacing files; do not stream a partly generated dataset.
    with tempfile.TemporaryDirectory(prefix=".geometric-", dir=out_dir) as tmp:
        for name, content in contents.items():
            Path(tmp, name).write_text(content, encoding="utf-8", newline="\n")
        for name in contents:
            Path(tmp, name).replace(out_dir / name)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=1000, help="Total number of unique prompts (default: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="Data-generation seed (default: 42)")
    parser.add_argument("--output", "--out-dir", dest="out_dir", type=Path, default=Path("datasets/geometric-art"))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--levels", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
    parser.add_argument("--split-seed", type=int, default=17, help="Keep fixed across batches to preserve group splits")
    parser.add_argument("--split-ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VALIDATION", "TEST"))
    parser.add_argument("--holdout-families", nargs="+", choices=FAMILIES, default=[], help="Always route these selected families to test")
    parser.add_argument("--force", action="store_true", help="Replace files in a directory owned by this generator")
    args = parser.parse_args()
    config = {"count": args.count, "seed": args.seed, "families": args.families, "levels": args.levels,
              "split_seed": args.split_seed,
              "split_ratios": args.split_ratios, "holdout_families": args.holdout_families}
    try:
        records = generate(**config)
        manifest = write_dataset(records, args.out_dir, config, args.force)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Generated {manifest['count']} prompts in {args.out_dir}")
    print("Splits: " + ", ".join(f"{key}={value}" for key, value in manifest["split_counts"].items()))
    print(f"Unique structure groups: {manifest['unique_structure_groups']}; metadata is in metadata.jsonl")
    empty = [name for name, value in manifest["split_counts"].items() if value == 0]
    if empty:
        print("Note: empty splits: " + ", ".join(empty) + ". Grouped ratios are approximate, especially for small batches.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
