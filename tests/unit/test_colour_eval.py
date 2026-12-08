"""The colour-neutralise eval: the colour arithmetic (evals/colour.py), its three metrics, the dataset builder and how a real colour-estimate run
scores against pictures spoiled in a known way. Pictures are drawn here, so the right answer is known."""

import importlib.util
import os

import numpy as np
import pytest
from PIL import Image

from stratamodels.evals import colour as K
from stratamodels.evals import metrics as M
from stratamodels.registry import Model
from stratamodels.runtimes import RunError
from stratamodels.runtimes import colourestimate as CE

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
spec = importlib.util.spec_from_file_location("colourshots", os.path.join(ROOT, "scripts", "evals", "colour_shots.py"))
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def scene(seed=1, size=(96, 72)):
    """A varied, roughly grey-world picture: a textured grey ramp with patches of random hues over a fifth of it, so the scene itself has no
    tint and a cast put on it is the only cast. Scaled to 0.88 so a cast of 15 % does not clip, or no gain could undo it."""
    rng = np.random.default_rng(seed)
    w, h = size
    base = np.clip(
        np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), (h, 1))
        + rng.uniform(-0.05, 0.05, (h, w)).astype(np.float32),
        0,
        1,
    )
    a = np.repeat(base[..., None], 3, axis=2)
    for _ in range(8):
        x, y = int(rng.integers(0, w - 14)), int(rng.integers(0, h - 10))
        hue = rng.uniform(0.3, 1.0, 3).astype(np.float32)
        a[y : y + 10, x : x + 14] = hue / hue.mean() * a[y : y + 10, x : x + 14].mean(axis=2, keepdims=True)
    return (0.88 * np.clip(a, 0, 1)).astype(np.float32)


def png(tmp_path, name, a):
    p = tmp_path / name
    Image.fromarray((a * 255).round().astype(np.uint8)).save(p)
    return str(p)


def test_delta_e_is_zero_for_the_same_picture_and_grows_with_the_difference():
    a = scene()
    assert K.delta_e(a, a) == 0.0
    near = K.degrade(a, gain=(1.03, 1.0, 0.97))
    far = K.degrade(a, gain=(1.2, 1.0, 0.8))
    assert 0.0 < K.delta_e(near, a) < K.delta_e(far, a)
    assert abs(K.delta_e(far, a) - K.delta_e(a, far)) < 1e-6  # symmetric


def test_delta_e_lab_matches_the_published_pairs():
    # Sharma, Wu and Dalal (2005), supplementary table: pairs 1, 2 and 17 (one hue-wrap case, one near neutral).
    pairs = [
        ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
        ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
        ((50.0, 2.5, 0.0), (50.0, 0.0, -2.5), 4.3065),
        ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ]
    for a, b, want in pairs:
        assert abs(float(K.delta_e_lab(np.array(a), np.array(b))) - want) < 1e-3, (a, b)
    lab = K._lab(np.full((1, 1, 3), 128 / 255, np.float32))[0, 0]
    assert abs(lab[0] - 53.59) < 0.1 and abs(lab[1]) < 0.05 and abs(lab[2]) < 0.05  # sRGB 128 grey is L 53.6 in D65


def test_the_identity_grade_changes_nothing_and_a_known_grade_is_applied_in_order():
    a = scene()
    assert np.array_equal(K.apply_grade(a, None), a)
    assert np.allclose(K.apply_grade(a, dict(black=0, white=1, gain=[1, 1, 1], saturation=1)), a, atol=1e-6)
    px = np.array([[[0.3, 0.3, 0.3]]], np.float32)
    out = K.apply_grade(px, dict(black=0.1, white=0.9, gain=[1.1, 1.0, 0.9], saturation=1.0))
    base = (0.3 - 0.1) / 0.8
    assert np.allclose(out[0, 0], [base * 1.1, base, base * 0.9], atol=1e-5)


def test_degrading_by_a_known_cast_is_undone_by_its_inverse_grade():
    a = scene()
    bad = K.degrade(a, gain=(1.1, 1.0, 0.9))
    fixed = K.apply_grade(bad, dict(black=0, white=1, gain=[1 / 1.1, 1.0, 1 / 0.9], saturation=1.0))
    assert K.delta_e(fixed, a) < 0.5 < K.delta_e(bad, a)


def item(tmp_path, kind="warm", **degrade):
    clean = scene()
    bad = K.degrade(clean, **degrade) if degrade else clean
    return dict(
        id=kind,
        input=dict(shots=[[png(tmp_path, f"{kind}-bad.png", bad)]]),
        reference=dict(clean=[png(tmp_path, f"{kind}-clean.png", clean)]),
        tags=dict(kind=kind),
    )


def answer(grade):
    return dict(shots=[dict(grade=grade, frames=1)])


IDENTITY = dict(black=0.0, white=1.0, gain=[1.0, 1.0, 1.0], saturation=1.0)


def test_the_metrics_score_the_distance_left_after_the_grade(tmp_path):
    it = item(tmp_path, gain=(1.15, 1.0, 0.85))
    none = M.METRICS["colour_de"].score(it, answer(IDENTITY), None)
    half = M.METRICS["colour_de"].score(it, answer(dict(IDENTITY, gain=[1 / 1.075, 1.0, 1 / 0.925])), None)
    full = M.METRICS["colour_de"].score(it, answer(dict(IDENTITY, gain=[1 / 1.15, 1.0, 1 / 0.85])), None)
    assert full < half < none
    assert full < 1.5  # 8-bit pictures and the clip leave a little
    look = M.METRICS["colour_look_de"]
    assert look.score(it, answer(dict(IDENTITY, gain=[1 / 1.15, 1.0, 1 / 0.85])), None) < look.score(
        it, answer(IDENTITY), None
    )


def test_a_failed_job_or_a_missing_reference_is_not_scored(tmp_path):
    it = item(tmp_path, gain=(1.1, 1.0, 0.9))
    for name in ("colour_de", "colour_look_de", "colour_clipped"):
        assert M.METRICS[name].score(it, None, "boom") is None
        assert M.METRICS[name].score(it, {"shots": []}, None) is None
        assert M.METRICS[name].score({"input": it["input"]}, answer(IDENTITY), None) is None


def test_clipped_counts_only_what_the_grade_newly_crushed_or_blew(tmp_path):
    it = item(tmp_path, kind="faded", lift=0.1)
    assert M.METRICS["colour_clipped"].score(it, answer(IDENTITY), None) == 0.0
    crush = dict(IDENTITY, black=0.4, white=0.8)  # a stretch far past the picture's own range
    assert M.METRICS["colour_clipped"].score(it, answer(crush), None) > 0.05  # a share (0 to 1), shown as a percentage


def test_the_estimators_white_balance_moves_towards_the_clean_picture_and_a_clean_one_is_left_nearly_alone(tmp_path):
    """Only the gains are scored here (levels and saturation are the estimator's own stretch of a picture that never reached white, which the
    eval measures on real footage); the gains must undo the direction of the cast, and a clean picture must get gains within the cap."""
    h = CE.load(
        Model(key="c", runtime="colour-estimate", name="c", roles=("colour-estimate",), vram_gb=0.0, options={}), "/x"
    )
    de = M.METRICS["colour_de"]
    for kind, spec in (("warm", dict(gain=(1.1, 1.0, 0.9))), ("green", dict(gain=(0.95, 1.1, 0.95)))):
        it = item(tmp_path, kind=kind, **spec)
        grade = CE.run(h, dict(shots=it["input"]["shots"]))["shots"][0]["grade"]
        gain_only = dict(IDENTITY, gain=grade["gain"])
        assert de.score(it, answer(gain_only), None) < de.score(it, answer(IDENTITY), None), kind
    it = item(tmp_path, kind="clean")
    grade = CE.run(h, dict(shots=it["input"]["shots"]))["shots"][0]["grade"]
    assert max(abs(g - 1) for g in grade["gain"]) < 0.05


def test_the_estimator_takes_power_and_max_cast_for_the_eval(tmp_path):
    h = CE.load(
        Model(key="c", runtime="colour-estimate", name="c", roles=("colour-estimate",), vram_gb=0.0, options={}), "/x"
    )
    shots = [[png(tmp_path, "w.png", K.degrade(scene(), gain=(1.2, 1.0, 0.8)))]]
    wide = CE.run(h, dict(shots=shots, max_cast=0.3))["shots"][0]["grade"]["gain"]
    tight = CE.run(h, dict(shots=shots, max_cast=0.05))["shots"][0]["grade"]["gain"]
    assert max(abs(g - 1) for g in tight) <= 0.05 + 1e-3 < max(abs(g - 1) for g in wide)
    assert (
        CE.run(h, dict(shots=shots, power=1))["shots"][0]["grade"]
        != CE.run(h, dict(shots=shots, power=12))["shots"][0]["grade"]
    )
    for bad in (dict(power=0.5), dict(max_cast=0.0), dict(max_cast=1.5)):
        with pytest.raises(RunError, match="power"):
            CE.run(h, dict(shots=shots, **bad))


def test_the_builder_makes_every_kind_for_every_source_and_keeps_the_clean_one(tmp_path):
    src = tmp_path / "clean" / "grass"
    src.mkdir(parents=True)
    Image.fromarray((scene(2, (64, 48)) * 255).astype(np.uint8)).save(src / "lawn.png")
    Image.fromarray((scene(3, (64, 48)) * 255).astype(np.uint8)).save(tmp_path / "clean" / "room.png")
    media = str(tmp_path / "media")
    os.makedirs(media)
    items = B.items_for("grass-lawn", str(src / "lawn.png"), "grass", media, 3, 64)
    assert [i["tags"]["kind"] for i in items] == list(B.KINDS)
    assert {i["tags"]["content"] for i in items} == {"grass"}
    clean = items[0]
    assert clean["input"]["shots"][0] == clean["reference"]["clean"]  # kind clean: nothing was done
    warm = next(i for i in items if i["tags"]["kind"] == "warm")
    bad, ref = K.read(warm["input"]["shots"][0][0]), K.read(warm["reference"]["clean"][0])
    assert K.delta_e(bad, ref) > 3.0
    assert sorted(s[0] for s in B.sources(str(tmp_path / "clean"))) == ["grass-lawn-png", "room-png"]


def test_neutral_and_spread_need_no_clean_twin_and_fall_when_a_cast_is_taken_out(tmp_path):
    cast = dict(gain=(1.15, 1.0, 0.85))
    its = [
        item(tmp_path, kind="clean", **cast),
        item(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, kind="clean", gain=(0.85, 1.0, 1.15)),
    ]
    fix = [
        answer(dict(IDENTITY, gain=[1 / 1.15, 1.0, 1 / 0.85])),
        answer(dict(IDENTITY, gain=[1 / 0.85, 1.0, 1 / 1.15])),
    ]
    neutral = M.METRICS["colour_neutral"]
    for it in its:
        del it["reference"]  # the reference-free measures must not need a clean twin
    assert neutral.score(its[0], fix[0], None) < neutral.score(its[0], answer(IDENTITY), None)
    spread = M.METRICS["colour_spread"]
    held = spread.dataset(its, [(a, None) for a in [answer(IDENTITY)] * 2])
    flat = spread.dataset(its, [(a, None) for a in fix])
    assert flat < held  # a warm shot and a cool one sit together once each cast is out
    assert np.isnan(spread.dataset(its[:1], [(fix[0], None)]))  # one shot has no spread
    assert neutral.score(its[0], None, "boom") is None


def test_a_corrupt_picture_is_not_scored_and_the_builder_keeps_lookalike_names_apart(tmp_path):
    it = item(tmp_path, gain=(1.1, 1.0, 0.9))
    (tmp_path / "warm-bad.png").write_bytes(b"not a png")
    assert M.METRICS["colour_de"].score(it, answer(IDENTITY), None) is None
    assert M.METRICS["colour_neutral"].score(it, answer(IDENTITY), None) is None
    for name in ("lawn.jpg", "lawn.png", "a-b.png"):
        Image.fromarray((scene() * 255).astype(np.uint8)).save(tmp_path / name)
    (tmp_path / "a").mkdir()
    Image.fromarray((scene() * 255).astype(np.uint8)).save(tmp_path / "a" / "b.png")
    ids = [s[0] for s in B.sources(str(tmp_path)) if s[1].endswith((".jpg", "lawn.png", "b.png"))]
    assert len(ids) == len(set(ids))


def test_clipping_counts_positions_newly_at_an_end(tmp_path):
    a = np.full((4, 4, 3), 0.5, np.float32)
    b = a.copy()
    b[0, 0] = [1.0, 0.5, 0.5]  # one value newly at the top
    b[1, 1] = [0.5, 0.5, 0.5]
    assert abs(K.newly_clipped(a, b) - 1 / 48) < 1e-9
    a2 = a.copy()
    a2[2, 2, 0] = 1.0  # already clipped before: not new
    assert K.newly_clipped(a2, a2) == 0.0


def test_the_estimator_refuses_non_finite_params(tmp_path):
    h = CE.load(
        Model(key="c", runtime="colour-estimate", name="c", roles=("colour-estimate",), vram_gb=0.0, options={}), "/x"
    )
    shots = [[png(tmp_path, "w.png", scene())]]
    for bad in (dict(power=float("nan")), dict(max_cast=float("nan")), dict(power=float("inf"))):
        with pytest.raises(RunError, match="power"):
            CE.run(h, dict(shots=shots, **bad))
