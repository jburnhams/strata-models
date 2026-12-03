"""Build the `vectorgym-sketch` eval dataset from `ServiceNow/VectorGym` (`arXiv:2603.29852v1`).

Downloads the Apache 2.0 `test-00000-of-00001.parquet` split (112 MB, 293 human-authored Sketch2SVG / Edit / Text /
Caption examples) from HuggingFace (or reads a local `--parquet` file), selects a stratified sample across the four
sketch categories (`Digital`, `Manual`, `Digital_Colorful Sketch`, `Manual_Colorful_Sketch`), and writes a
`strata-models` eval dataset with:
  - `input.image`: path to the hand-drawn/digital raster sketch PNG (`sketch.png`)
  - `reference.svg`: path to the clean, logical ground-truth SVG (`gt.svg`)
  - `reference.render`: path to the clean 512 px ground-truth render (`gt_render.png`)
  - `reference.gt_kb/gt_paths/gt_nodes` (ground-truth complexity); `tags`: category and chart flag

Usage:
  uv run --with pyarrow python scripts/evals/vectorgym_sketch.py --per-category 8
  uv run --with pyarrow python scripts/evals/vectorgym_sketch.py --parquet /tmp/vectorgym_eval/test.parquet --per-category 8
"""

from __future__ import annotations

import argparse
import io
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from stratamodels import settings
from stratamodels.evals import core as evals_core
from stratamodels.runtimes import vectorise

DATASET_NAME = "vectorgym-sketch"
HF_PARQUET_URL = "https://huggingface.co/datasets/ServiceNow/VectorGym/resolve/main/data/test-00000-of-00001.parquet"
CATEGORIES = ("Digital", "Manual", "Digital_Colorful Sketch", "Manual_Colorful_Sketch")


def _hf_token() -> str:
    tok = (os.environ.get("HF_TOKEN") or "").strip()
    if tok:
        return tok
    cache = Path.home() / ".cache" / "huggingface" / "token"
    if cache.is_file():
        return cache.read_text(encoding="utf-8").strip()
    return ""


def _download_parquet(dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tok = _hf_token()
    hdrs = {"Authorization": f"Bearer {tok}"} if tok else {}
    req = urllib.request.Request(HF_PARQUET_URL, headers=hdrs)
    # Download beside the target and rename when complete: an interrupted 112 MB download must not be reused as the cache.
    partial = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(req, timeout=180) as r, open(partial, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


def build_dataset(*, parquet_path: Path, per_category: int = 8, data_dir: str | None = None) -> Path:
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    root = Path(data_dir or settings.data_dir())
    media_dir = root / "evals" / "media" / DATASET_NAME
    media_dir.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(str(parquet_path))
    wanted = dict.fromkeys(CATEGORIES, per_category)
    items: list[dict[str, Any]] = []

    for i in range(table.num_rows):
        cat = str(table["sketch_category"][i].as_py() or "")
        if wanted.get(cat, 0) <= 0:
            continue
        svg = str(table["original_svg"][i].as_py() or "").strip()
        img_d = table["sketch_image"][i].as_py()
        if not svg or not isinstance(img_d, dict) or not img_d.get("bytes"):
            continue
        try:
            gt_rgb = vectorise.render(svg, 512, 512)
        except Exception as exc:
            print(f"Skipping row {i} (render error: {exc})")
            continue
        # The id comes from the parquet: keep only filename-safe characters so it can never name a path outside media_dir.
        sid = re.sub(r"[^A-Za-z0-9_-]", "", str(table["svg_id"][i].as_py() or f"row{i}"))[:12] or f"row{i}"
        slug = cat.lower().replace(" ", "_")
        item_id = f"{len(items):02d}_{slug}_{sid}"
        item_dir = media_dir / item_id
        if media_dir.resolve() not in item_dir.resolve().parents:
            raise ValueError(f"item directory {item_dir} escapes {media_dir}")
        item_dir.mkdir(parents=True, exist_ok=True)

        sketch_path = item_dir / "sketch.png"
        gt_svg_path = item_dir / "gt.svg"
        gt_render_path = item_dir / "gt_render.png"

        Image.open(io.BytesIO(img_d["bytes"])).convert("RGB").save(sketch_path)
        gt_svg_path.write_text(svg, encoding="utf-8")
        Image.fromarray(gt_rgb).save(gt_render_path)

        st = vectorise.stats(svg)
        items.append(
            {
                "id": item_id,
                "input": {"image": str(sketch_path)},
                "reference": {
                    "svg": str(gt_svg_path),
                    "render": str(gt_render_path),
                    "caption": str(table["text_caption"][i].as_py() or ""),
                    "gt_kb": round(st["bytes"] / 1024.0, 2),
                    "gt_paths": st["paths"],
                    "gt_nodes": st["nodes"],
                },
                "tags": {"category": slug, "chart": bool(table["is_chart"][i].as_py())},
            }
        )
        wanted[cat] -= 1
        if sum(wanted.values()) == 0:
            break

    folder = root / "evals" / "datasets"
    evals_core.write_dataset(
        DATASET_NAME,
        items,
        description=f"{len(items)} stratified VectorGym VG-Sketch items (ServiceNow/VectorGym, Apache 2.0): a sketch to redraw as SVG",
        folder=str(folder),
    )
    return folder / f"{DATASET_NAME}.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the vectorgym-sketch eval dataset from ServiceNow/VectorGym.")
    ap.add_argument(
        "--parquet", type=Path, default=None, help="Local path to test-00000-of-00001.parquet (downloads if omitted)."
    )
    ap.add_argument(
        "--per-category",
        type=int,
        default=8,
        help="Number of stratified items per sketch category (default 8 -> 32 items).",
    )
    ap.add_argument("--data-dir", type=str, default=None, help="Override strata-models data dir.")
    args = ap.parse_args()

    parquet_path = args.parquet or _download_parquet(
        Path(args.data_dir or settings.data_dir()) / "evals" / "cache" / "vectorgym_test.parquet"
    )
    out = build_dataset(parquet_path=parquet_path, per_category=args.per_category, data_dir=args.data_dir)
    print(f"Wrote {DATASET_NAME} dataset -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
