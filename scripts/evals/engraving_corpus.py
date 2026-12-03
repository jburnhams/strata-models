"""Build Phase 1 (P1) engraving benchmark manifests: Synthetic-Geometry, Engraving-Dev, and Engraving-Test.

Examples:
    # Build Synthetic-Geometry only (deterministic, zero external files required):
    uv run python scripts/evals/engraving_corpus.py --out-dir /tmp/engraving_corpus_p1

    # Also build grouped Engraving-Dev / Engraving-Test + native crops from local book pictures:
    uv run python scripts/evals/engraving_corpus.py \
        --out-dir /tmp/engraving_corpus_p1 \
        --pictures /home/jburnhams/work/vec-eval/data/evals/book-pictures
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from stratamodels.evals.engraving_corpus import (
    build_book_engraving_manifest,
    generate_synthetic_geometry,
    strip_evaluator_only,
    verify_no_leakage,
    write_manifest_jsonl,
)

DEFAULT_LABELS = Path(__file__).resolve().parent / "image_kind" / "labels.toml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", required=True, help="Output directory for manifests, synthetic fixtures, and crops.")
    ap.add_argument("--pictures", help="Optional folder of <book>-p<page>-f<id>.jpg book pictures.")
    ap.add_argument("--labels", default=str(DEFAULT_LABELS), help="Path to image_kind/labels.toml.")
    ap.add_argument("--crop-size", type=int, default=384, help="Native crop side length in scan pixels (default 384).")
    ap.add_argument("--max-crops", type=int, default=1, help="Max native diagnostic crops per illustration.")
    ap.add_argument("--test-fraction", type=float, default=0.4, help="Grouped test fraction for unpinned pages.")
    ap.add_argument("--seed", type=int, default=42, help="Seed for synthetic scan degradation.")
    args = ap.parse_args()

    out = Path(args.out_dir)
    manifests_dir = out / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {}

    # 1. Synthetic-Geometry (always built)
    synth_items = generate_synthetic_geometry(out / "synthetic-geometry", seed=args.seed)
    synth_sha = write_manifest_jsonl(
        manifests_dir / "synthetic-geometry.jsonl",
        synth_items,
        header_comment="Synthetic-Geometry P1 (6 archetypes x clean/degraded)",
    )
    agent_synth = [strip_evaluator_only(it) for it in synth_items]
    leaks = verify_no_leakage(agent_synth, synth_items)
    if leaks:
        raise SystemExit(f"Leakage check failed for synthetic-geometry: {leaks}")
    (manifests_dir / "synthetic-geometry.agent.jsonl").write_text(
        "\n".join(json.dumps(it, sort_keys=True, separators=(",", ":")) for it in agent_synth) + "\n",
        encoding="utf-8",
    )
    summary["synthetic_geometry"] = {
        "count": len(synth_items),
        "dev": sum(1 for x in synth_items if x["split"] == "dev"),
        "test": sum(1 for x in synth_items if x["split"] == "test"),
        "manifest_sha256": synth_sha,
        "publication_approved": sum(1 for x in synth_items if x["publication"]["approved"]),
    }

    # 2. Real book engravings (optional)
    if args.pictures:
        dev_items, test_items = build_book_engraving_manifest(
            args.pictures,
            args.labels,
            crops_dir=out / "native-crops",
            test_fraction=args.test_fraction,
            crop_size=args.crop_size,
            max_crops_per_item=args.max_crops,
        )
        dev_sha = write_manifest_jsonl(
            manifests_dir / "engraving-dev.jsonl",
            dev_items,
            header_comment="Engraving-Dev P1 (grouped by work+page, Punch & Judy pinned)",
        )
        test_sha = write_manifest_jsonl(
            manifests_dir / "engraving-test.jsonl",
            test_items,
            header_comment="Engraving-Test P1 (frozen grouped held-out split)",
        )
        summary["engraving_dev"] = {
            "total": len(dev_items),
            "full_illustrations": sum(1 for x in dev_items if not x["labels"].get("is_crop")),
            "native_crops": sum(1 for x in dev_items if x["labels"].get("is_crop")),
            "manifest_sha256": dev_sha,
        }
        summary["engraving_test"] = {
            "total": len(test_items),
            "full_illustrations": sum(1 for x in test_items if not x["labels"].get("is_crop")),
            "native_crops": sum(1 for x in test_items if x["labels"].get("is_crop")),
            "manifest_sha256": test_sha,
        }

    (manifests_dir / "freeze-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
