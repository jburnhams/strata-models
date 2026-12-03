"""Phase 2 strong baselines: tune Potrace and VTracer on the *dev* splits at native resolution, then report each config's fidelity/size frontier.

Reads the P1 manifests (scripts/evals/engraving_corpus.py), never the test split. For every config in the grid it traces every dev item
(synthetic-geometry dev archetypes, clean and degraded, plus engraving-dev native crops) and scores it with `evals.engraving_metrics`:
the scan's own ink for engravings, and the exact ground-truth render for synthetic items (so a tracer that faithfully copies scan noise is
penalised there). Writes `<out>/baselines.jsonl` (one row per config x item) and `<out>/baselines-summary.md`.

    uv run python scripts/evals/engraving_baselines.py --corpus /tmp/engraving_corpus_p1 --out /tmp/engraving_baselines_p2 [--full N]

`--full N` also traces N engraving-dev *full illustrations* with the three selected configs (tuned-fidelity, tuned-compact, default).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from stratamodels.evals.engraving_corpus import load_manifest_jsonl, strip_evaluator_only
from stratamodels.evals.engraving_metrics import native_metrics
from stratamodels.runtimes import vectorise as V

GROUPS = ("synth-clean", "synth-degraded", "engraving-crop")


def grid() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for scale, thr, turd, opt in itertools.product((1, 2, 3), (None, 0.35, 0.5), (2, 8), (0.2, 1.0)):
        o = dict(scale=scale, turdsize=turd, opttolerance=opt)
        if thr is not None:
            o["threshold"] = thr
        out.append(dict(name=f"potrace s{scale} t{thr or 'otsu'} u{turd} o{opt}", engine="potrace", opts=o))
    for thr, speck in itertools.product((None, 0.35, 0.5), (4, 8)):
        o = dict(colours=2, speckle=speck)
        if thr is not None:
            o["threshold"] = thr
        out.append(dict(name=f"vtracer-bw t{thr or 'otsu'} sp{speck}", engine="vtracer", opts=o))
    return out


def trace(cfg: dict[str, Any], rgb) -> str:
    return (
        V.potrace_svg(rgb, cfg["opts"]) if cfg["engine"] == "potrace" else V.vtracer_svg(rgb, cfg["opts"], colour=False)
    )


def group_of(item: dict[str, Any]) -> str:
    if item["suite"] == "synthetic-geometry":
        return "synth-clean" if item["item_id"].endswith("-clean") else "synth-degraded"
    return "engraving-crop" if item["labels"].get("is_crop") else "engraving-full"


def read_native(path: str):
    """The picture's own RGB pixels: `V.read` shrinks anything over its long-side cap, which would trace and score a smaller grid than the one reported."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def job(args: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    cfg, item = args
    rgb = read_native(item["input"]["path"])
    ref = item.get("reference") or {}
    target = Path(ref["svg_path"]).read_text(encoding="utf-8") if ref.get("svg_path") else None
    t0 = time.monotonic()
    svg = trace(cfg, rgb)
    secs = time.monotonic() - t0
    row = dict(config=cfg["name"], item_id=item["item_id"], group=group_of(item), seconds=round(secs, 3))
    row.update(native_metrics(rgb, svg, target_svg=target, enlarge=4))
    return row


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return statistics.fmean(r[key] for r in rows) if rows else float("nan")


def summarise(rows: list[dict[str, Any]], groups: tuple[str, ...]) -> tuple[list[dict[str, Any]], str]:
    groups = tuple(
        g for g in groups if any(r["group"] == g for r in rows)
    )  # an empty group (no crops built) would make every F1 NaN
    if not groups:
        raise SystemExit("no traced rows in any group: nothing to summarise")
    by_cfg: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cfg.setdefault(r["config"], []).append(r)
    table = []
    for name, rs in by_cfg.items():
        row: dict[str, Any] = dict(config=name, n=len(rs))
        for g in groups:
            gr = [r for r in rs if r["group"] == g]
            key = "gt_f1" if g.startswith("synth") else "scan_f1"
            row[f"{g}_f1"] = round(mean(gr, key), 4)
            row[f"{g}_prec"] = round(mean(gr, "gt_precision" if g.startswith("synth") else "scan_precision"), 4)
            row[f"{g}_rec"] = round(mean(gr, "gt_recall" if g.startswith("synth") else "scan_recall"), 4)
            row[f"{g}_gz"] = round(mean(gr, "gz_kb"), 2)
            row[f"{g}_nodes"] = round(mean(gr, "nodes"), 0)
        row["f1"] = round(statistics.fmean(row[f"{g}_f1"] for g in groups), 4)
        row["gz_kb"] = round(statistics.fmean(row[f"{g}_gz"] for g in groups), 2)
        row["sec"] = round(mean(rs, "seconds"), 3)
        table.append(row)
    table.sort(key=lambda r: -r["f1"])
    lines = [
        "| config | mean F1 | "
        + " | ".join(f"{g} F1 (P/R)" for g in groups)
        + " | gz KB | nodes (last grp) | s/item |",
        "|---|---:|" + "---:|" * len(groups) + "---:|---:|---:|",
    ]
    for r in table:
        cells = " | ".join(f"{r[f'{g}_f1']:.3f} ({r[f'{g}_prec']:.2f}/{r[f'{g}_rec']:.2f})" for g in groups)
        lines.append(
            f"| {r['config']} | {r['f1']:.3f} | {cells} | {r['gz_kb']:.1f} | {r[f'{groups[-1]}_nodes']:.0f} | {r['sec']:.2f} |"
        )
    return table, "\n".join(lines)


def pick(table: list[dict[str, Any]]) -> dict[str, str]:
    best = table[0]
    compact = min((r for r in table if r["f1"] >= best["f1"] - 0.02), key=lambda r: r["gz_kb"])
    default = next(r for r in table if r["config"] == "potrace s2 totsu u2 o0.2")
    return {"tuned-fidelity": best["config"], "tuned-compact": compact["config"], "default": default["config"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--full",
        type=int,
        default=0,
        help="also trace N engraving-dev full illustrations with the three selected configs",
    )
    ap.add_argument("--synthetic-only", action="store_true", help="skip the engraving crops (exact-truth items only)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = Path(a.corpus) / "manifests"
    synth = [i for i in load_manifest_jsonl(man / "synthetic-geometry.jsonl") if i["split"] == "dev"]
    # The engraving manifest is only needed for crops or full illustrations: a synthetic-only corpus build does not write it.
    dev = load_manifest_jsonl(man / "engraving-dev.jsonl") if (not a.synthetic_only or a.full) else []
    crops = [i for i in dev if i["labels"].get("is_crop")] if not a.synthetic_only else []
    items = synth + crops
    if any(i["split"] != "dev" for i in items):
        raise SystemExit("tuning must only read dev items")
    cfgs = grid()
    print(
        f"{len(cfgs)} configs x {len(items)} dev items = {len(cfgs) * len(items)} traces ({len(synth)} synthetic, {len(crops)} crops)",
        flush=True,
    )
    jobs = [(c, i) for c in cfgs for i in items]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(a.workers) as ex:
        for n, r in enumerate(ex.map(job, jobs, chunksize=8), 1):
            rows.append(r)
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    (out / "baselines.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8"
    )
    table, md = summarise(rows, GROUPS[:2] if a.synthetic_only else GROUPS)
    sel = pick(table)
    report = f"# Phase 2 baselines (dev splits, native resolution)\n\n{len(items)} items.\n\nSelected: `{json.dumps(sel)}`\n\n{md}\n"
    if a.full:
        fulls = [i for i in dev if not i["labels"].get("is_crop")][: a.full]
        chosen = {c["name"]: c for c in cfgs if c["name"] in sel.values()}
        with ProcessPoolExecutor(a.workers) as ex:
            frows = list(ex.map(job, [(c, i) for c in chosen.values() for i in fulls]))
        (out / "baselines-full.jsonl").write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in frows) + "\n", encoding="utf-8"
        )
        _, fmd = summarise(frows, ("engraving-full",))
        report += f"\n## Full illustrations ({len(fulls)})\n\n{fmd}\n"
    (out / "baselines-summary.md").write_text(report, encoding="utf-8")
    print(report)
    # an agent-facing view of the inputs never carries references
    if any("reference" in strip_evaluator_only(i) for i in items):
        raise SystemExit("evaluator-only reference leaked into the agent view")


if __name__ == "__main__":
    main()
