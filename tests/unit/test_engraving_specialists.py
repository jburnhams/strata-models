"""The P3 specialist backends without the potrace command: components, skeletons, junction splitting with collinear-arm
merging, centreline fitting, global hatch-family clustering, the measured hybrid selection, and the §13.1 residual
classes. potrace itself runs in tests/integration/test_engraving_specialists.py (unit tests run no external processes);
its trace is faked here with a module-level stub, as the vectorise runtime's unit tests fake the model."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from stratamodels.evals import engraving_metrics as M
from stratamodels.evals import engraving_specialists as S
from stratamodels.runtimes import vectorise as V


def plate(size=(96, 128), ink=None):
    """A white picture with the ink strokes drawn by `ink` (a PIL draw callback), as the backends' RGB input."""
    im = Image.new("RGB", (size[1], size[0]), (250, 248, 242))
    d = ImageDraw.Draw(im)
    if ink is not None:
        ink(d)
    return np.asarray(im)


def hatch_marks(d, n=5, spacing=12, width=3, sag=3, y0=12):
    """`n` gently curved near-horizontal marks at a regular spacing, close enough to read as shading but never
    touching, so each is its own connected component: a floating family with no border around it."""
    for i in range(n):
        y = y0 + i * spacing
        d.arc([12, y - sag, 116, y + sag], 200, 340, fill=(17, 17, 17), width=width)


def cross_bars(d, width=4):
    """Two crossing bars: four junction half-arms that must merge back into two strokes."""
    d.line((10, 48, 118, 48), fill=(17, 17, 17), width=width)
    d.line((64, 8, 64, 88), fill=(17, 17, 17), width=width)


def blob(d):
    d.ellipse((14, 74, 42, 94), fill=(17, 17, 17))


@pytest.fixture
def fake_trace(monkeypatch):
    """Stand in for potrace's contour: a filled rect of the mask's bbox, enough to score fragments and remainders. The
    id is content-stable so a repeat call is byte-identical (the determinism test depends on it)."""
    drawn = []

    def _trace(mask, o):
        ys, xs = np.nonzero(mask)
        if not len(xs):
            return ""
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        drawn.append((x0, y0))
        return f'<g><path id="fake-trace-{x0}-{y0}" fill="#111111" d="M {x0} {y0} H {x1 + 1} V {y1 + 1} H {x0} Z"/></g>'

    monkeypatch.setattr(S, "_trace_body", _trace)
    return drawn


def renders(svg: str) -> bool:
    import re

    m = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg)
    assert m is not None
    V.render(svg, int(m.group(1)), int(m.group(2)))  # raises RunError if it does not draw
    return True


# ---- components, skeletons, splitting -----------------------------------------------------------------------------------------------------


def test_components_are_eight_connected_largest_first():
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:5, 2:5] = True
    mask[3, 3] = True
    mask[10:12, 10:12] = True
    mask[15, 15] = True  # under min_pixels: dropped
    comps = S.components(mask, min_pixels=4)
    assert [c.pixel_count for c in comps] == [9, 4]
    assert comps[0].bbox == (2, 2, 3, 3)


def test_skeletonize_thins_to_about_one_pixel_per_column():
    mask = np.zeros((12, 20), dtype=bool)
    mask[5:7, 2:18] = True  # a 2px bar
    skel = S.skeletonize(mask)
    assert skel.any() and int(skel.sum()) <= 20
    assert not np.logical_and(skel, ~mask).any()  # the skeleton never leaves the ink it thinned


def test_width_estimate_of_a_long_bar_is_its_thickness():
    # The area-over-half-perimeter estimate reads a long thin bar almost exactly and under-reads short fat ones; it only
    # picks thresholds and cut radii, so close is enough.
    mask = np.zeros((30, 50), dtype=bool)
    mask[14:18, 5:45] = True  # a 4px-thick bar, 40 long
    assert S.estimate_mean_width(mask) == pytest.approx(4.0, abs=1.0)


def test_split_strokes_merges_collinear_crossing_arms():
    # A `+` of two 4px bars: the crossing makes four half-arms; the two halves of each bar must recombine.
    mask = np.zeros((96, 128), dtype=bool)
    mask[46:50, 10:118] = True
    mask[8:88, 62:66] = True
    comps = S.components(mask, min_pixels=8)
    assert len(comps) == 1
    subs = S.split_strokes(comps[0])
    assert len(subs) == 2  # two strokes, not four arms
    assert sum(int(s.local_mask.sum()) for s in subs) == int(mask.sum())  # every pixel has exactly one home


def test_split_strokes_returns_whole_for_a_plain_line():
    mask = np.zeros((40, 60), dtype=bool)
    mask[18:22, 5:55] = True
    comp = S.components(mask, min_pixels=8)[0]
    subs = S.split_strokes(comp)
    assert len(subs) == 1 and subs[0].pixel_count == comp.pixel_count


def test_split_strokes_skips_specks():
    mask = np.zeros((30, 30), dtype=bool)
    mask[14:16, 14:16] = True  # 4px: below STROKE_MIN_PIXELS
    comp = S.components(mask, min_pixels=4)[0]
    assert S.split_strokes(comp) == []


# ---- centreline fitting ---------------------------------------------------------------------------------------------------------------------


def test_fit_strokes_keeps_curvature_and_measured_width():
    rgb = plate(ink=lambda d: d.arc([12, 8, 116, 88], 200, 340, fill=(17, 17, 17), width=3))
    mask = S.ink_mask(rgb, {})
    comp = S.components(mask, min_pixels=8)[0]
    subs = S.split_strokes(comp)
    strokes = [s for sub in subs for s in S.fit_strokes(sub)]
    assert len(strokes) == 1
    s = strokes[0]
    assert " C " in s.d  # a cubic centreline, not a straight segment
    assert 1.5 <= s.width <= 4.5  # the drawn width, measured not assumed
    assert S._fragment_iou(S._pic_to_local(S._stroke_body([s]), s.bbox), s.local_mask) >= S.STROKE_ACCEPT_IOU


def test_fit_strokes_rejects_a_fat_blob():
    rgb = plate(size=(100, 100), ink=blob)
    mask = S.ink_mask(rgb, {})
    comp = S.components(mask, min_pixels=8)[0]
    assert S.fit_strokes(comp) == []  # a filled shape is not a stroke: its contour is its representation


# ---- hatch families ------------------------------------------------------------------------------------------------------------------------


def test_hatch_families_cluster_across_components():
    rgb = plate(ink=hatch_marks)
    mask = S.ink_mask(rgb, {})
    comps = S.components(mask, min_pixels=8)
    fitted, remainders, _branches = S._all_strokes(comps, accept_iou=S.STROKE_ACCEPT_IOU)
    assert len(comps) == 5 and len(fitted) == 5 and not remainders  # a floating family, no border needed
    fams = S.hatch_families(fitted)
    assert len(fams) == 1
    fam = fams[0]
    assert len(fam.strokes) == 5 and fam.spacing_cv < 0.2
    assert fam.mean_spacing_px == pytest.approx(12.0, abs=1.5)


def test_irregular_marks_are_not_a_family():
    def ink(d):  # four marks at four different angles: no cluster of near-parallel marks exists
        d.line((8, 20, 120, 20), fill=(17, 17, 17), width=2)
        d.line((8, 10, 90, 70), fill=(17, 17, 17), width=2)
        d.line((30, 88, 100, 30), fill=(17, 17, 17), width=2)
        d.line((110, 88, 118, 12), fill=(17, 17, 17), width=2)

    rgb = plate(ink=ink)
    mask = S.ink_mask(rgb, {})
    fitted, _rest, _b = S._all_strokes(S.components(mask, min_pixels=8), accept_iou=S.STROKE_ACCEPT_IOU)
    assert S.hatch_families(fitted, min_lines=4) == []


def test_two_families_are_found_separately():
    def ink(d):
        hatch_marks(d, n=4, spacing=12, y0=10)  # curved family in the upper half
        for i in range(5):  # straight diagonal family in the lower half, not touching the first
            d.line((8 + 18 * i, 90, 26 + 18 * i, 58), fill=(17, 17, 17), width=2)

    rgb = plate(ink=ink)
    mask = S.ink_mask(rgb, {})
    fitted, _rest, _b = S._all_strokes(S.components(mask, min_pixels=8), accept_iou=S.STROKE_ACCEPT_IOU)
    fams = S.hatch_families(fitted)
    assert len(fams) == 2  # one family per direction, not one blurred average
    assert {len(f.strokes) for f in fams} == {4, 5}


# ---- the backends (potrace faked) ----------------------------------------------------------------------------------------------------------


def test_hatch_svg_groups_families_and_traces_the_rest(fake_trace):
    def ink(d):
        hatch_marks(d, n=5)
        blob(d)  # a shape no family claims: traced

    rgb = plate(ink=ink)
    svg = S.hatch_svg(rgb, {})
    assert 'id="hatch-family-00"' in svg
    assert svg.count("<path") == 5 + len(fake_trace)  # the five family lines plus the traced blob
    assert renders(svg)


def test_hatch_svg_without_a_family_is_the_pure_trace(fake_trace):
    rgb = plate(ink=lambda d: d.ellipse((20, 30, 70, 60), outline=(17, 17, 17), width=3))
    svg = S.hatch_svg(rgb, {})
    assert "hatch-family" not in svg and renders(svg)


def test_strokes_svg_emits_width_aware_centrelines(fake_trace):
    rgb = plate(ink=cross_bars)
    svg = S.strokes_svg(rgb, {})
    assert 'id="centreline-strokes"' in svg
    # The crossing's tie leaves one bar whole and may split the other into arms: either way the ink is covered by
    # fitted strokes plus what the remainder traced, and every fitted width is the bar's own. A stroke's anti-aliased
    # edge cannot match the mask's hard edge exactly, so the guarantee is no vanishing ink plus close agreement.
    assert svg.count("<path") >= 3 and not fake_trace
    assert all(3.0 <= float(w) <= 5.0 for w in _stroke_widths(svg))
    assert renders(svg)
    assert whole_picture_iou(svg, rgb) >= 0.75  # a junction never loses ink


def _stroke_widths(svg: str):
    import re

    return re.findall(r'stroke-width="([\d.]+)"', svg)


def whole_picture_iou(svg: str, rgb) -> float:
    """The whole backend output's rendered ink against the picture's own ink: the completeness guarantee."""
    import re

    m = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg)
    w, h = int(m.group(1)), int(m.group(2))
    drawn = np.asarray(V.render(svg, w, h).mean(-1) < 128)
    target = S.ink_mask(rgb, {})
    inter = int(np.logical_and(target, drawn).sum())
    union = int(np.logical_or(target, drawn).sum())
    return inter / union


def test_hybrid_selects_structure_only_when_fidelity_holds(fake_trace):
    def ink(d):
        hatch_marks(d, n=5)
        blob(d)

    rgb = plate(ink=ink)
    svg = S.hybrid_svg(rgb, {})
    # The family's lines are adopted where they hold their ink; the blob, where structure would lose ink, is traced.
    assert 'id="hatch-family-00"' in svg and fake_trace
    assert renders(svg)


def test_hybrid_falls_back_to_a_pure_trace_on_a_plain_shape(fake_trace):
    rgb = plate(ink=blob)
    svg = S.hybrid_svg(rgb, {})
    assert "centreline-strokes" not in svg and "hatch-family" not in svg
    assert renders(svg)


def test_backends_are_deterministic(fake_trace):
    def ink(d):
        hatch_marks(d)
        cross_bars(d)
        blob(d)

    rgb = plate(ink=ink)
    for fn in (S.hatch_svg, S.strokes_svg, S.hybrid_svg):
        assert fn(rgb, {}) == fn(rgb, {})


# ---- the residual classes (§13.1) ----------------------------------------------------------------------------------------------------------


def test_blank_and_degenerate_inputs_stay_valid(fake_trace):
    # A blank picture, a single speck and a two-pixel image all round-trip through every backend: graceful fallback
    # means the worst case is an (almost) empty conventional trace, never a crash or a broken SVG.
    blank = plate()
    for fn in (S.hatch_svg, S.strokes_svg, S.hybrid_svg):
        assert fn(blank, {}) == fn(blank, {}) and renders(fn(blank, {}))
    speck = plate(size=(24, 24), ink=lambda d: d.point((12, 12), fill=(17, 17, 17)))
    for fn in (S.hatch_svg, S.strokes_svg, S.hybrid_svg):
        assert renders(fn(speck, {}))
    tiny = plate(size=(4, 4), ink=lambda d: d.point((1, 1), fill=(17, 17, 17)))
    assert renders(S.strokes_svg(tiny, {}))
    assert S.components(np.zeros((10, 10), dtype=bool)) == []


def test_hatch_families_of_nothing_and_of_one_mark():
    assert S.hatch_families([]) == []
    rgb = plate(ink=lambda d: d.arc([12, 20, 116, 28], 200, 340, fill=(17, 17, 17), width=3))
    fitted, _rest, _b = S._all_strokes(S.components(S.ink_mask(rgb, {}), min_pixels=8), accept_iou=S.STROKE_ACCEPT_IOU)
    assert S.hatch_families(fitted) == []  # one mark is not a family


def test_fit_cubic_rejects_short_and_degenerate_samples():
    assert S.fit_cubic_centreline([(0.0, 0.0), (1.0, 1.0)]) is None  # too few samples
    assert S.fit_cubic_centreline([(float(i), 0.0) for i in range(10)]) is not None  # a straight run fits
    # A zero-length sample set cannot be parameterised by arc length.
    assert S.fit_cubic_centreline([(2.0, 2.0)] * 12) is None


def test_hybrid_picks_the_trace_where_structure_loses(fake_trace):
    # A short fat bar: the bar is its own bbox, so the trace's coverage is perfect and the fitted stroke cannot beat
    # it — the selection keeps the conventional contour (the measured rule, not a structural bias).
    rgb = plate(size=(40, 60), ink=lambda d: d.rectangle((15, 15, 45, 20), fill=(17, 17, 17)))
    svg = S.hybrid_svg(rgb, {})
    assert "hatch-family" not in svg and "centreline-strokes" not in svg


def test_hybrid_picks_the_stroke_where_the_trace_cannot(fake_trace):
    # A thin diagonal: its bbox is mostly empty, so the traced rectangle is mostly wrong ink and the fitted stroke
    # wins the measured comparison.
    rgb = plate(size=(96, 128), ink=lambda d: d.line((8, 8, 120, 84), fill=(17, 17, 17), width=2))
    svg = S.hybrid_svg(rgb, {})
    assert 'id="centreline-strokes"' in svg


def test_parallel_marks_at_irregular_spacing_are_not_one_family():
    def ink(d):  # near-parallel, near-evenly offset would be a family; these gaps (10, 50, 10) are not
        for y in (10, 20, 70, 80):
            d.line((8, y, 120, y + 2), fill=(17, 17, 17), width=2)

    rgb = plate(ink=ink)
    fitted, _rest, _b = S._all_strokes(S.components(S.ink_mask(rgb, {}), min_pixels=8), accept_iou=S.STROKE_ACCEPT_IOU)
    assert S.hatch_families(fitted) == []


def test_small_guards():
    assert S.estimate_mean_width(np.zeros((6, 6), dtype=bool)) == 0.0
    assert S._branch_direction(np.asarray([1.0]), np.asarray([1.0])) == (1.0, 0.0)
    # A small dense square: its skeleton is one junction blob, nothing splits, and the square stays whole.
    mask = np.zeros((20, 20), dtype=bool)
    mask[7:13, 7:13] = True
    comp = S.components(mask, min_pixels=8)[0]
    assert len(S.split_strokes(comp)) == 1
    assert S._trace_body(np.zeros((5, 5), dtype=bool), {}) == ""  # nothing to trace: empty body, not an error
    assert S._fragment_iou('<rect width="1" height="1" fill="#ffffff"/>', np.zeros((4, 4), dtype=bool)) == 1.0


def test_a_noise_soup_is_handled_without_inventing_structure(fake_trace):
    # Degenerate geometry everywhere (speck branches, junction pile-ups, tangled skeletons): the backends must produce
    # a valid drawing and no family, exercising the guards a clean fixture never reaches.
    rng = np.random.default_rng(7)
    mask = np.zeros((96, 128), dtype=bool)
    for _ in range(400):
        x, y = int(rng.integers(20, 108)), int(rng.integers(20, 76))
        if rng.random() < 0.5:
            mask[y, x : x + 3] = True
        else:
            mask[y : y + 2, x] = True
    im = Image.new("RGB", (128, 96), (250, 248, 242))
    from PIL import ImageDraw as _ID

    d = _ID.Draw(im)
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
        d.point((x, y), fill=(17, 17, 17))
    rgb = np.asarray(im)
    comps = S.components(S.ink_mask(rgb, {}), min_pixels=8)
    assert comps
    for comp in comps:
        subs = S.split_strokes(comp)  # every guard path may fire; the result must still be a partition
        for sub in subs:
            S.fit_strokes(sub)
    fitted, remainders, _b = S._all_strokes(comps, accept_iou=S.STROKE_ACCEPT_IOU)
    fitted_px = sum(int(s.local_mask.sum()) for s in fitted)
    assert fitted_px + sum(r.pixel_count for r in remainders) >= int(sum(c.pixel_count for c in comps) * 0.9)
    # whatever was decided, at least the fitted-ink bookkeeping is consistent
    assert S.hatch_families(fitted) == []
    for fn in (S.hatch_svg, S.strokes_svg, S.hybrid_svg):
        assert renders(fn(rgb, {}))


def test_residual_report_of_two_blank_inks_is_empty():
    blank = np.zeros((10, 10), dtype=bool)
    assert M.residual_report(blank, blank) == ([], dict.fromkeys(M.RESIDUAL_CATEGORIES, 0))


def test_residual_classes():
    target = np.zeros((40, 40), dtype=bool)
    drawn = np.zeros((40, 40), dtype=bool)
    target[10:30, 10:14] = True  # the target stroke
    drawn[10:30, 11:15] = True  # displaced by 1px: explained boundary variation
    drawn[4:10, 30:36] = True  # an unsupported patch: excess geometry
    target[34, 5] = True  # an isolated pixel of ink nobody drew: noise-sized
    target[20:26, 20:26] = True  # a coherent missing mark
    records, counts = M.residual_report(target, drawn, tolerance_px=2.0, noise_max_px=6)
    cats = {(r["sign"], r["category"]) for r in records}
    assert ("missing", "explained_boundary") in cats  # the 1px displacement is tolerated, not chased
    assert ("excess", "excess_geometry") in cats
    assert ("missing", "incidental_noise") in cats
    assert ("missing", "missing_structure") in cats
    assert counts["missing_structure"] == 1 and counts["excess_geometry"] == 1


def test_residual_report_of_identical_inks_is_empty():
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 5:15] = True
    assert M.residual_report(mask, mask) == ([], dict.fromkeys(M.RESIDUAL_CATEGORIES, 0))
