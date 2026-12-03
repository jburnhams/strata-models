"""The P3 specialist backends with the real potrace command: the graceful-fallback path that the unit suite fakes, and
an end-to-end pass over a real synthetic-geometry archetype (the corpus's own generator), scored by the Phase 2 metrics.
Unit tests cover the geometry; these prove the composed SVGs trace, draw and hold their ink on disk-level inputs."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from stratamodels.evals import engraving_specialists as S
from stratamodels.evals.engraving_corpus import generate_synthetic_geometry, load_manifest_jsonl, write_manifest_jsonl
from stratamodels.evals.engraving_metrics import native_metrics


def read_native(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def test_the_backends_trace_the_remainder_with_real_potrace(tmp_path):
    # A hatch family plus a blob: the family becomes strokes, the blob's contour is potrace's own path (the fake in the
    # unit suite cannot draw a curve, so only here can the trace's shape be believed).
    im = Image.new("RGB", (128, 96), (250, 248, 242))
    d = ImageDraw.Draw(im)
    for i in range(5):
        y = 12 + i * 12
        d.arc([12, y - 3, 116, y + 3], 200, 340, fill=(17, 17, 17), width=3)
    d.ellipse((14, 74, 42, 94), fill=(17, 17, 17))
    rgb = np.asarray(im)

    for fn in (S.hatch_svg, S.strokes_svg, S.hybrid_svg):
        svg = fn(rgb, {})
        assert 'd="M' in svg and "C " in svg  # the fitted centrelines
        assert 'fill="#111111"' in svg or "path" in svg  # and the traced remainder
        assert svg == fn(rgb, {})  # deterministic with the real tracer too


def test_end_to_end_on_the_parallel_hatch_archetype(tmp_path):
    # The corpus's own curved-hatching archetype, at its own native resolution: the family is recovered as a group of
    # measured-width cubic strokes, fidelity holds against the exact ground truth, and complexity collapses far below
    # the tuned tracer's (the programme's §12.5 acceptance question, on the dev fixture built for it).
    items = generate_synthetic_geometry(tmp_path)
    by_id = {i["item_id"]: i for i in items}
    item = by_id["synth-parallel-hatch-curved-clean"]
    rgb = read_native(item["input"]["path"])
    target = Path(item["reference"]["svg_path"]).read_text()

    svg = S.hatch_svg(rgb, {})
    m = native_metrics(rgb, svg, target_svg=target, enlarge=4)
    assert 'id="hatch-family-00"' in svg
    assert m["gt_f1"] >= 0.95  # the hatch family plus the traced border keep the drawing
    assert m["nodes"] <= 400  # ... in a file a person could edit (the tracer needs thousands)

    h = S.hybrid_svg(rgb, {})
    mh = native_metrics(rgb, h, target_svg=target, enlarge=4)
    assert mh["gt_f1"] >= 0.98 and mh["nodes"] <= 600  # selection never adopts structure that loses ink

    # The manifest round-trip works for a specialist run too (the benchmark reads it exactly this way).
    out = tmp_path / "manifests"
    out.mkdir()
    write_manifest_jsonl(out / "synthetic-geometry.jsonl", items)
    assert load_manifest_jsonl(out / "synthetic-geometry.jsonl")[0]["schema_version"] == 1
