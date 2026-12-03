"""Phase 3 specialist candidates: hatch fields, width-aware strokes and the hybrid selection controller, benchmarked on
the *dev* splits at native resolution beside the Phase 2 tuned tracers, with local residual classification.

Reads the P1 manifests (scripts/evals/engraving_corpus.py), never the test split. For every config it draws every dev item
(synthetic-geometry dev archetypes, clean and degraded, plus engraving-dev native crops) and scores it with
`evals.engraving_metrics` — fidelity to the scan's own ink (and to the exact ground truth where it exists), complexity
(raw/gz KB, nodes, paths, elements), and the §13.1 residual classes that say *why* two equal-F1 candidates differ. Writes
`<out>/specialists.jsonl` (one row per config x item) and `<out>/specialists-summary.md`.

    uv run python scripts/evals/engraving_specialists.py --corpus /tmp/engraving_corpus_p1 --out /tmp/engraving_specialists_p3 [--full N]

`--full N` also draws N engraving-dev *full illustrations* with every config.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from stratamodels.evals.engraving_corpus import load_manifest_jsonl
from stratamodels.evals.engraving_metrics import native_metrics, residual_report
from stratamodels.evals.engraving_specialists import hatch_svg, hybrid_svg, ink_mask, strokes_svg
from stratamodels.runtimes import vectorise as V

GROUPS = ("synth-clean", "synth-degraded", "engraving-crop")

# The three potrace configs scripts/evals/engraving_baselines.py selected on the same dev splits (its `pick()`), kept
# here verbatim so this table is directly comparable with the Phase 2 summary.
BASELINES = {
    "potrace-tuned-fidelity": dict(engine="potrace", opts=dict(scale=3, turdsize=2, opttolerance=0.2)),
    "potrace-tuned-compact": dict(engine="potrace", opts=dict(scale=1, threshold=0.5, turdsize=8, opttolerance=1.0)),
    "potrace-default": dict(engine="potrace", opts=dict(scale=2, turdsize=2, opttolerance=0.2)),
}


def configs() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {name: dict(spec) for name, spec in BASELINES.items()}
    for name, fn in (("hatch-field", hatch_svg), ("width-strokes", strokes_svg), ("hybrid-select", hybrid_svg)):
        out[name] = dict(engine="specialist", fn=fn, opts={})
    return out


def draw(cfg: dict[str, Any], rgb) -> str:
    if cfg["engine"] == "potrace":
        return V.potrace_svg(rgb, cfg["opts"])
    return cfg["fn"](rgb, cfg["opts"])  # the specialists trace at native pixels: scale stays 1 (§5.2 of the programme)


def group_of(item: dict[str, Any]) -> str:
    if item["suite"] == "synthetic-geometry":
        return "synth-clean" if item["item_id"].endswith("-clean") else "synth-degraded"
    return "engraving-crop" if item["labels"].get("is_crop") else "engraving-full"


def read_native(path: str):
    """The picture's own RGB pixels: `V.read` shrinks anything over its long-side cap, which would draw and score a
    smaller grid than the one reported."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def job(args: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    name, cfg, item = args
    rgb = read_native(item["input"]["path"])
    ref = item.get("reference") or {}
    target = Path(ref["svg_path"]).read_text(encoding="utf-8") if ref.get("svg_path") else None
    t0 = time.monotonic()
    svg = draw(cfg, rgb)
    secs = time.monotonic() - t0
    h, w = rgb.shape[:2]
    row: dict[str, Any] = dict(config=name, item_id=item["item_id"], group=group_of(item), seconds=round(secs, 3))
    row.update(native_metrics(rgb, svg, target_svg=target, enlarge=4))
    # Residuals are classified against the scan's own ink (the target native_metrics scores as scan_*): the gt_* columns
    # already separate "copies the scan defects" from "recovers the drawing" where the exact truth exists.
    _records, counts = residual_report(ink_mask(rgb, {}), _drawn(svg, w, h))
    row.update({f"res_{k}": v for k, v in counts.items()})
    return row


def _drawn(svg: str, w: int, h: int):
    import numpy as np

    return np.asarray(V.render(svg, w, h).mean(-1) < 128)


def mean(rows: list[dict[str, Any]], key: str) -> float:
    """Mean over the rows that have the key: `gt4x_*` exists only where the exact drawing is known (no crops)."""
    vals = [r[key] for r in rows if key in r]
    return statistics.fmean(vals) if vals else float("nan")


def summarise(rows: list[dict[str, Any]], groups: tuple[str, ...]) -> tuple[list[dict[str, Any]], str]:
    groups = tuple(g for g in groups if any(r["group"] == g for r in rows))
    if not groups:
        raise SystemExit("no drawn rows in any group: nothing to summarise")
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
        row["nodes"] = round(statistics.fmean(row[f"{g}_nodes"] for g in groups), 0)
        row["gt4x_f1"] = round(mean(rs, "gt4x_f1"), 4)
        row["res_missing"] = round(mean(rs, "res_missing_structure"), 1)
        row["res_excess"] = round(mean(rs, "res_excess_geometry"), 1)
        row["sec"] = round(mean(rs, "seconds"), 3)
        table.append(row)
    table.sort(key=lambda r: (-r["f1"], r["nodes"]))
    lines = [
        "| config | mean F1 | "
        + " | ".join(f"{g} F1 (P/R)" for g in groups)
        + " | gt4x F1 | gz KB | nodes | missing/excess residuals | s/item |",
        "|---|---:|" + "---:|" * (len(groups) + 5),
    ]
    for r in table:
        cells = " | ".join(f"{r[f'{g}_f1']:.3f} ({r[f'{g}_prec']:.2f}/{r[f'{g}_rec']:.2f})" for g in groups)
        lines.append(
            f"| {r['config']} | {r['f1']:.3f} | {cells} | {r['gt4x_f1']:.3f} | {r['gz_kb']:.1f} | {r['nodes']:.0f} |"
            f" {r['res_missing']:.1f}/{r['res_excess']:.1f} | {r['sec']:.2f} |"
        )
    return table, "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--full", type=int, default=0, help="also draw N engraving-dev full illustrations with every config"
    )
    ap.add_argument("--synthetic-only", action="store_true", help="skip the engraving crops (exact-truth items only)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = Path(a.corpus) / "manifests"
    synth = [i for i in load_manifest_jsonl(man / "synthetic-geometry.jsonl") if i["split"] == "dev"]
    dev = load_manifest_jsonl(man / "engraving-dev.jsonl") if (not a.synthetic_only or a.full) else []
    crops = [i for i in dev if i["labels"].get("is_crop")] if not a.synthetic_only else []
    items = synth + crops
    if any(i["split"] != "dev" for i in items):
        raise SystemExit("the benchmark must only read dev items")
    cfgs = configs()
    print(f"{len(cfgs)} configs x {len(items)} dev items = {len(cfgs) * len(items)} drawings", flush=True)
    jobs = [(name, cfg, i) for name, cfg in cfgs.items() for i in items]
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(a.workers) as ex:
        for n, r in enumerate(ex.map(job, jobs, chunksize=4), 1):
            rows.append(r)
            if n % 40 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    (out / "specialists.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8"
    )
    _table, md = summarise(rows, GROUPS[:1] if a.synthetic_only else GROUPS)
    report = f"# Phase 3 specialist candidates (dev splits, native resolution)\n\n{len(items)} items.\n\n{md}\n"
    if a.full:
        fulls = [i for i in dev if not i["labels"].get("is_crop")][: a.full]
        fjobs = [(name, cfg, i) for name, cfg in cfgs.items() for i in fulls]
        with ProcessPoolExecutor(a.workers) as ex:
            frows = list(ex.map(job, fjobs))
        (out / "specialists-full.jsonl").write_text(
            "\n".join(json.dumps(r, sort_keys=True) for r in frows) + "\n", encoding="utf-8"
        )
        _, fmd = summarise(frows, ("engraving-full",))
        report += f"\n## Full illustrations ({len(fulls)})\n\n{fmd}\n"
    (out / "specialists-summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
