"""stratamodels.evals.metrics: scoring outputs against references, and summaries and comparisons with the right direction."""

import datetime
import json
import math

import numpy as np
import pytest

from stratamodels.evals import metrics as M


def tx(text):
    return dict(segments=[dict(text=t) for t in text.split("|")])


def test_text_normalisation_and_edit_distance():
    assert M.normalise("Ask NOT, what your country's “flag”...") == ["ask", "not", "what", "your", "country's", "flag"]
    assert (
        M.edits(["a", "b", "c", "d"], ["a", "x", "c"]) == 2
        and M.edits([], ["a"]) == 1
        and M.transcript(tx(" Ask not| what")) == " Ask not  what"
        and M.transcript(None) == ""
    )
    assert M.transcript("plain") == "plain"
    # an ocr page or a vision-language answer has text and no segments
    assert (
        M.transcript({"text": "Punch and Judy", "lines": []}) == "Punch and Judy" and M.transcript({"lines": []}) == ""
    )


def test_wer_cer_count_failures_as_all_errors():
    it = dict(id="1", reference=dict(text="ask not what your country"))
    assert M.METRICS["wer"].score(it, tx("Ask not what our country"), None) == (1, 5)
    assert (
        M.METRICS["wer"].score(it, None, "boom") == (5, 5)
        and M.METRICS["wer"].score(dict(id="2"), tx("x"), None) is None
    )
    n, d = M.METRICS["cer"].score(it, tx("ask not what your country"), None)
    assert n == 0 and d == len("ask not what your country")
    assert M.METRICS["cer"].score(it, None, "x")[0] == d and M.METRICS["cer"].score(dict(id="2"), None, None) is None


def test_cer_exact_keeps_case_and_punctuation_and_unifies_typography():
    it = dict(id="1", reference=dict(text="PUNCH and Judy \u2014 \u201csaid\u201d he.\nNo."))
    assert M.exact_chars("a\u2019b  \u2013\n c\u00ad") == list("a'b - c")
    assert M.METRICS["cer_exact"].score(it, tx('PUNCH and Judy - "said" he. No.'), None) == (0, 31)
    assert M.METRICS["cer"].score(it, tx("Punch and Judy said he, No"), None)[0] == 0  # what cer forgives
    assert (
        M.METRICS["cer_exact"].score(it, tx("Punch and Judy said he, No"), None)[0] == 4 + 3 + 1 + 1 + 1
    )  # UNCH, '- "', the closing quote, . for , and the last .
    assert (
        M.METRICS["cer_exact"].score(it, None, "x") == (31, 31)
        and M.METRICS["cer_exact"].score(dict(id="2"), tx("x"), None) is None
    )


def test_space_before_a_stop_is_no_error_and_wer_bag_ignores_order():
    assert M.exact_chars("his nose ! and ( so ) ;") == list("his nose! and ( so);")
    it = dict(id="1", reference=dict(text="PUNCH AND JUDY by J. P. Collier"))
    assert M.METRICS["wer"].score(it, tx("by J. P. Collier PUNCH AND JUDY"), None)[0] > 0
    assert M.METRICS["wer_bag"].score(it, tx("by J. P. Collier PUNCH AND JUDY"), None) == (0, 7)
    assert M.METRICS["wer_bag"].score(it, tx("by J. P. Collier PUXCH AND JUDY and more"), None) == (
        3,
        7,
    )  # puxch, and, more added; punch lacking
    assert (
        M.METRICS["wer_bag"].score(it, None, "x") == (7, 7)
        and M.METRICS["wer_bag"].score(dict(id="2"), tx("x"), None) is None
    )


def test_garbled_and_unclear_need_no_reference():
    text = 'The f0x, tbe | wHat Mrrrr strngth b "Yes." I a 1874 3rd 2d Strength'
    assert M.garbled_words(text) == (
        6,
        15,
    )  # f0x | wHat Mrrrr strngth b; not tbe (a real-looking misreading), ordinals or numbers
    assert M.METRICS["garbled"].score(dict(id="1"), dict(text=text), None) == (6, 15)
    assert (
        M.METRICS["garbled"].score(dict(id="1"), tx(""), None) is None
        and M.METRICS["garbled"].score(dict(id="1"), None, "x") is None
    )
    page = dict(
        text="x", lines=[dict(words=[dict(conf=90.0), dict(conf=30.0), dict(text="no conf")]), dict(text="no words")]
    )
    assert M.METRICS["unclear"].score(dict(id="1"), page, None) == (1, 2)
    assert M.METRICS["unclear"].score(dict(id="1"), tx("a vision model's text"), None) is None
    assert (
        M.METRICS["unclear"].score(dict(id="1"), dict(lines=[dict(words=[])]), None) is None
        and M.METRICS["unclear"].score(dict(id="1"), page, "x") is None
    )


def test_faces_found_missed_and_iou():
    assert M.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3) and M.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0
    it = dict(id="f", reference=dict(box=[10, 10, 50, 50], boxes=[[10, 10, 50, 50], [100, 100, 140, 140]]))
    out = dict(views=[dict(faces=[dict(bbox=[11, 11, 50, 51], embedding=[1, 0]), dict(bbox=[300, 300, 310, 310])])])
    assert (
        M.METRICS["face_found"].score(it, out, None) is True and M.METRICS["face_found"].score(it, None, "x") is False
    )
    assert M.METRICS["faces_missed"].score(it, out, None) == (1, 2) and M.METRICS["faces_missed"].score(
        it, None, "x"
    ) == (2, 2)
    assert (
        M.METRICS["face_found"].score(dict(id="n"), out, None) is None
        and M.METRICS["faces_missed"].score(dict(id="n"), out, None) is None
    )
    assert (
        M.best_face(it, dict(faces=[dict(bbox=[200, 200, 210, 210])])) is None
        and M.faces_of(None) == []
        and M.best_face(dict(), out) is None
    )


def test_verification_separates_people():
    items, outs = [], []
    for k, (person, vec) in enumerate(
        [("a", [1, 0, 0]), ("a", [0.9, 0.1, 0]), ("b", [0, 1, 0]), ("b", [0.1, 0.9, 0]), ("c", [0, 0, 1])]
    ):
        items.append(dict(id=str(k), reference=dict(person=person, box=[0, 0, 10, 10])))
        outs.append((dict(faces=[dict(bbox=[0, 0, 10, 10], embedding=vec)]), None))
    v = M.verification(items, outs)
    assert v["auc"] == 1.0 and v["tar"] == 1.0 and v["pairs"] == 10
    outs[1] = (None, "failed")
    assert M.verification(items, outs)["auc"] < 1.0
    assert math.isnan(M.verification(items[:1], outs[:1])["auc"]) and math.isnan(
        M.verification(items[:2], outs[:2])["auc"]
    )
    assert math.isnan(M.verification([dict(id="x")], [(None, None)])["auc"])


def test_tar_never_lets_through_more_than_the_asked_false_accepts():
    # four different-person scores (0.7 and three zeros): an interpolated 99.9th percentile (about 0.7) is not the bound; none may pass
    st = dict(
        sim=np.array(
            [[1, 0.9, 0.7, 0.0], [0.9, 1, 0.0, 0.0], [0.7, 0.0, 1, 0.0], [0.0, 0.0, 0.0, 1]], dtype=np.float32
        ),
        ok=np.ones(4, bool),
        labelled=np.ones(4, bool),
        who=np.array([0, 0, 1, 1]),
    )
    v = M.verification_on(st, None, far=0.001)
    assert (
        v["threshold"] == pytest.approx(0.7) and v["tar"] == 0.5
    )  # of the same-person pairs (0.9 and 0.0) only the 0.9 clears it
    prepared = M.verification_prepare(
        [dict(id=str(i), reference=dict(person=p, box=[0, 0, 1, 1])) for i, p in enumerate("aabb")],
        [(dict(faces=[dict(bbox=[0, 0, 1, 1], embedding=e)]), None) for e in ([1, 0], [1, 0.1], [0, 1], [0.3, 1])],
    )
    metric = M.METRICS["tar_at_far01"]
    assert (
        metric.shape == "dataset" and metric.on(prepared, None) == M.verification_on(prepared, None, far=0.001)["tar"]
    )


def test_verification_bootstrap_on_prepared_embeddings_matches_reading_every_sample():
    import dataclasses
    import random

    rnd = random.Random(3)
    items, outs = [], []
    for k in range(40):
        person = "abcde"[k % 5] if k % 7 else None  # some items unlabelled: left out as before
        base = [1.0 if j == k % 5 else 0.0 for j in range(5)]
        vec = [x + rnd.uniform(-0.6, 0.6) for x in base]
        items.append(dict(id=str(k), reference=dict(person=person, box=[0, 0, 10, 10])))
        outs.append((None, "failed") if k % 11 == 0 else (dict(faces=[dict(bbox=[0, 0, 10, 10], embedding=vec)]), None))
    for name in ("verification_auc", "tar_at_far1"):
        slow = dataclasses.replace(M.METRICS[name], prepare=None, on=None)
        fast = M.METRICS[name]
        try:
            M.METRICS[name] = slow
            want = M.summarise(name, items, outs, seed=1), M.compare(name, items, outs, outs[::-1], seed=1)
        finally:
            M.METRICS[name] = fast
        got = M.summarise(name, items, outs, seed=1), M.compare(name, items, outs, outs[::-1], seed=1)
        assert got[0] == pytest.approx(want[0]) and {
            k: v for k, v in got[1].items() if k != "improves"
        } == pytest.approx({k: v for k, v in want[1].items() if k != "improves"})
    assert math.isnan(M.verification_on(M.verification_prepare([], []))["auc"])


def test_generic_metrics():
    it = dict(id="1", reference=dict(answer="Yes."), _run_s=0.5)
    assert (
        M.METRICS["exact_match"].score(it, dict(answer="yes"), None) is True
        and M.METRICS["exact_match"].score(it, "no", None) is False
    )
    assert (
        M.METRICS["exact_match"].score(it, None, "x") is False
        and M.METRICS["exact_match"].score(dict(id="2"), "y", None) is None
    )
    assert (
        M.METRICS["parsed"].score(it, dict(text='{"a": 1}'), None)
        and not M.METRICS["parsed"].score(it, dict(text="{a"), None)
        and M.METRICS["parsed"].score(it, dict(a=1), None)
    )
    assert (
        not M.METRICS["parsed"].score(it, None, "x")
        and M.METRICS["failed"].score(it, None, "x")
        and M.METRICS["latency_s"].score(it, {}, None) == 0.5
        and M.METRICS["latency_s"].score(it, {}, "x") is None
    )
    assert M.METRICS["wer"].to_json()["better"] == "lower"


def test_summaries_and_comparisons_know_which_way_is_better():
    items = [
        dict(id=str(i), reference=dict(text="a b c d e f g h i j", answer="x"), _run_s=1.0 + i % 3) for i in range(40)
    ]
    good = [(tx("a b c d e f g h i j"), None)] * 40
    bad = [(tx("a b c d e f g h x x"), None)] * 40
    s = M.summarise("wer", items, bad)
    assert s["value"] == pytest.approx(0.2) and s["n"] == 40
    c = M.compare("wer", items, bad, good)
    assert c["diff"] == pytest.approx(-0.2) and c["improves"] is True
    assert (
        M.compare("wer", items, good, bad)["improves"] is False
        and M.compare("wer", items, good, good)["improves"] is None
    )
    right = [(dict(answer="x"), None)] * 40
    wrong = [(dict(answer="y"), None)] * 30 + right[:10]
    b = M.compare("exact_match", items, wrong, right)
    assert b["improves"] is True and b["only_candidate"] == 30 and b["p"] < 0.001
    assert (
        M.summarise("exact_match", items, right)["value"] == 1.0
        and M.summarise("latency_s", items, right)["p95"] == 3.0
    )
    fitems = [dict(id=str(k), reference=dict(person="ab"[k % 2], box=[0, 0, 1, 1])) for k in range(12)]
    sep = [(dict(faces=[dict(bbox=[0, 0, 1, 1], embedding=[1, 0] if k % 2 == 0 else [0, 1])]), None) for k in range(12)]
    mix = [(dict(faces=[dict(bbox=[0, 0, 1, 1], embedding=[1, 0] if k % 3 else [0, 1])]), None) for k in range(12)]
    assert (
        M.summarise("verification_auc", fitems, sep)["value"] == 1.0
        and M.compare("verification_auc", fitems, mix, sep)["diff"] > 0
    )
    none = [(None, "x")] * 12
    assert (
        M.summarise("verification_auc", fitems, none)["value"] == 0.5
        and M.compare("verification_auc", fitems, none, none)["improves"] is None
    )  # every face missing: chance


def test_description_metrics_against_a_reference():
    ref = dict(
        caption="a dog",
        tags=["dog", "park", "grass"],
        setting=dict(indoor_outdoor="outdoor", time_of_day="day", weather="sunny"),
        people=dict(count=0, children=0, main_subject_is_person=False),
        lighting=dict(sources=[dict(type="shade", share=0.2), dict(type="daylight", share=0.8)], level="normal"),
        exposure=dict(sharpness="sharp"),
        colour=dict(skin_visible=False),
        text_visible=[],
    )
    item = dict(reference=dict(description=ref))
    same = dict(json=dict(ref))
    other = dict(
        json=dict(
            ref,
            tags=["Dog", "tree"],
            setting=dict(indoor_outdoor="outdoor", time_of_day="dusk", weather="sunny"),
            people=dict(count=4, children=1, main_subject_is_person=True),
        )
    )
    s = lambda name, out, err=None: M.METRICS[name].score(item, out, err)
    assert (
        s("desc_fields", same) == 1.0
        and s("desc_fields", other) == pytest.approx(7 / 11)
        and s("desc_fields", None, "failed") == 0.0
    )
    assert (
        s("tag_f1", same) == 1.0
        and s("tag_f1", other) == pytest.approx(2 * 1 / 5)
        and s("tag_f1", dict(json=dict(tags=["cat"]))) == 0.0
        and s("tag_f1", None, "x") == 0.0
    )
    assert (
        s("desc_valid", same)
        and not s("desc_valid", dict(json=None))
        and not s("desc_valid", None, "x")
        and s("desc_valid", ref)
    )
    assert (
        M.METRICS["desc_fields"].score({}, same, None) is None
        and M.METRICS["tag_f1"].score(dict(reference=dict(description=dict(tags=[]))), same, None) is None
    )
    assert (
        M.description_of("text") is None
        and M._bucket(True) is None
        and [M._bucket(n) for n in (0, 1, 2, 4, 9)] == [0, 1, 2, "3-5", "6+"]
    )
    assert (
        M.field_agreement(ref, dict(people=dict(count="x", children="y")))["people"] is False
        and M._main_light({}) is None
    )


def test_audio_quality_metrics_read_the_score_pass():
    out = dict(
        path="/o.wav",
        removed_db=7.5,
        scored=dict(
            result=dict(
                dnsmos=dict(sig=3.4, bak=4.0, ovrl=3.1),
                squim=dict(stoi=0.9, pesq=2.5, si_sdr=12.0),
                intrusive=dict(si_sdr=9.0, pesq=2.2, estoi=0.8),
            )
        ),
    )
    got = {
        n: M.METRICS[n].score({}, out, None)
        for n in (
            "dnsmos_ovrl",
            "dnsmos_sig",
            "dnsmos_bak",
            "squim_stoi",
            "squim_pesq",
            "squim_si_sdr",
            "si_sdr",
            "pesq",
            "estoi",
            "removed_db",
        )
    }
    assert got == dict(
        dnsmos_ovrl=3.1,
        dnsmos_sig=3.4,
        dnsmos_bak=4.0,
        squim_stoi=0.9,
        squim_pesq=2.5,
        squim_si_sdr=12.0,
        si_sdr=9.0,
        pesq=2.2,
        estoi=0.8,
        removed_db=7.5,
    )
    assert all(M.METRICS[n].better == "higher" for n in got)
    # not read yet, a failed reading, a measure that did not apply (no reference), a failed job: no number, never a zero
    assert M.METRICS["pesq"].score({}, dict(path="/o.wav", scored=dict(result=dict(dnsmos={}))), None) is None
    assert M.METRICS["dnsmos_ovrl"].score({}, dict(path="/o.wav", scored=dict(error="boom")), None) is None
    assert M.METRICS["dnsmos_ovrl"].score({}, dict(path="/o.wav"), None) is None
    assert (
        M.METRICS["dnsmos_ovrl"].score({}, out, "failed") is None
        and M.METRICS["removed_db"].score({}, out, "failed") is None
    )
    assert (
        M.reading("text", "dnsmos", "ovrl") is None
        and M.reading(dict(scored=dict(result=dict(dnsmos=dict(ovrl=float("nan"))))), "dnsmos", "ovrl") is None
    )


def test_cost_per_item():
    c = M.METRICS["cost_usd"]
    assert c.score({}, dict(text="x", cost_usd=0.0012), None) == 0.0012 and c.score({}, dict(text="x"), None) == 0.0
    assert c.score({}, dict(cost_usd=1.0), "failed") is None and c.score({}, "text", None) is None
    assert c.score({}, dict(recorded=True), None) is None and c.score({}, dict(cli="agy"), None) is None
    assert (c.shape, c.better) == ("mean", "lower")


def test_list_cost_per_item_prices_a_free_answer_at_its_list_price():
    lc = M.METRICS["list_cost_usd"]
    assert lc.score({}, dict(cost_usd=0.0, list_cost_usd=0.003), None) == 0.003  # free now, 0.003 at the list price
    assert lc.score({}, dict(cost_usd=0.0012), None) == 0.0012  # no list price given: what it cost
    assert lc.score({}, dict(cost_usd=0.0, proposer=dict(cost_usd=0.0, list_cost_usd=0.004)), None) == 0.004
    assert lc.score({}, dict(list_cost_usd=1.0), "failed") is None
    assert lc.score({}, dict(recorded=True), None) is None
    assert (lc.shape, lc.better) == ("mean", "lower")


def test_the_real_muse_ember_price_is_free_now_and_listed_for_after_the_freebie():
    import tomllib
    from pathlib import Path

    import stratamodels
    from stratamodels import spend

    models = tomllib.loads((Path(stratamodels.__file__).parent / "models.toml").read_text())["models"]
    price = models["muse-ember-1.1-api"]["options"]["price"]
    day = datetime.datetime(2026, 12, 9, 12, tzinfo=datetime.UTC).timestamp()
    use = dict(tokens_in=1_000_000, tokens_out=1_000_000, now=day)
    assert spend.cost(price, **use) == 0.0
    assert spend.list_cost(price, **use) == pytest.approx(0.07 + 0.35)


def test_description_fields_read_the_flat_fields_preset_too():
    ref = dict(
        caption="x",
        setting=dict(indoor_outdoor="outdoor", time_of_day="day", weather="sunny"),
        people=dict(count=2, children=1, main_subject_is_person=True),
        lighting=dict(sources=[dict(type="daylight", share=1.0)], level="normal"),
        exposure=dict(sharpness="sharp"),
        colour=dict(skin_visible=True),
        text_visible=["EELS"],
    )
    flat = dict(
        indoor_outdoor="outdoor",
        time_of_day="day",
        weather="sunny",
        people_count=2,
        children=1,
        main_subject_is_person=True,
        main_light="daylight",
        light_level="normal",
        sharpness="sharp",
        skin_visible=True,
        text_visible=True,
    )
    item = dict(reference=dict(description=ref))
    assert M.METRICS["desc_fields"].score(item, dict(json=flat), None) == 1.0
    assert M.METRICS["desc_fields"].score(
        item, dict(json=dict(flat, text_visible=False, children=0)), None
    ) == pytest.approx(9 / 11)
    assert M._has_text(dict(text_visible="x")) is None and M._children(dict(children=True)) is None


# ---- fonts (role font-match) --------------------------------------------------------------------------------------------------------------
def _font_item(tmp_path, reference):
    from PIL import Image, ImageDraw

    img = Image.new("L", (120, 60), 220)
    ImageDraw.Draw(img).rectangle([20, 20, 60, 40], fill=40)
    p = str(tmp_path / "scan.png")
    img.save(p, dpi=(300, 300))
    ocr = tmp_path / "scan.ocr.json"
    ocr.write_text(json.dumps(dict(lines=[dict(words=[dict(text="x", box=[20, 20, 41, 21])])])))
    return dict(id="b", input=dict(image=p, ocr=str(ocr)), reference=reference)


def _render(tmp_path, name, box):
    from PIL import Image, ImageDraw

    img = Image.new("L", (120, 60), 255)
    ImageDraw.Draw(img).rectangle(box, fill=0)
    p = str(tmp_path / name)
    img.save(p)
    return p


def test_ink_f1_measures_the_rendering_against_the_scan(tmp_path):
    item = _font_item(tmp_path, {})
    m = M.METRICS["ink_f1"]
    assert m.score(item, dict(path=_render(tmp_path, "good.png", [20, 20, 60, 40])), None) == 1.0
    assert m.score(item, dict(path=_render(tmp_path, "off.png", [40, 20, 80, 40])), None) < 0.7
    assert m.score(item, None, "boom") == 0.0
    assert m.score(item, dict(face="x"), None) is None
    from PIL import Image

    small = str(tmp_path / "small.png")
    Image.new("L", (10, 10), 255).save(small)
    assert m.score(item, dict(path=small), None) == 0.0  # a rendering of another size matches nothing
    assert m.score(item, dict(path=str(tmp_path / "missing.png")), None) is None


def test_font_class_style_face_and_size_metrics():
    item = dict(reference=dict(face="old-standard", classes=["modern", "transitional"], style="italic", size_pt=10.0))
    out = dict(
        face="libre-bodoni",
        faces=[dict(face="libre-bodoni"), dict(face="prata"), dict(face="old-standard")],
        style="italic",
        size_pt=11.0,
    )
    out["class"] = "modern"
    assert M.METRICS["font_class"].score(item, out, None) is True
    assert M.METRICS["font_close"].score(item, out, None) == 1.0
    assert M.METRICS["font_close"].score(item, dict(out, **{"class": "old-style"}), None) == 0.5
    assert M.METRICS["font_top1"].score(item, out, None) is False
    assert M.METRICS["font_top3"].score(item, out, None) is True
    assert M.METRICS["font_style"].score(item, out, None) is True
    assert M.METRICS["font_size_err"].score(item, out, None) == pytest.approx(0.1)
    for name in ("font_class", "font_top1", "font_style"):
        assert M.METRICS[name].score(item, None, "failed") is False
    assert M.METRICS["font_close"].score(item, None, "failed") == 0.0
    assert M.METRICS["font_size_err"].score(item, None, "failed") is None
    bare = dict(reference={})
    for name in ("font_class", "font_close", "font_top1", "font_top3", "font_style", "font_size_err"):
        assert M.METRICS[name].score(bare, out, None) is None
    assert M.METRICS["font_class"].score(dict(reference=dict(**{"class": "modern"})), out, None) is True


def test_shot_cut_metrics_match_one_to_one_within_the_tolerance():
    item = {"reference": {"cuts": [10.0, 20.0, 30.0]}}
    out = {"cuts": [{"time": 10.3}, {"time": 10.4}, {"time": 29.0}, {"time": 50.0}]}
    assert (
        M.match_cuts([10.0, 20.0, 30.0], [10.3, 10.4, 29.0, 50.0]) == 1
    )  # one answer per reference cut; 29.0 is a second off
    assert M.METRICS["cut_miss"].score(item, out, None) == (2, 3)
    assert M.METRICS["cut_false"].score(item, out, None) == (3, 4)
    assert M.METRICS["cut_f1"].score(item, out, None) == 2 / 7
    loose = {"reference": {"cuts": [10.0, 20.0, 30.0], "tolerance_s": 1.0}}
    assert M.METRICS["cut_miss"].score(loose, out, None) == (1, 3)
    # a failed job: every cut missed, none claimed falsely, F1 0
    assert M.METRICS["cut_miss"].score(item, None, "boom") == (3, 3)
    assert M.METRICS["cut_false"].score(item, None, "boom") is None
    assert M.METRICS["cut_f1"].score(item, None, "boom") == 0.0
    # one shot, nothing claimed: right; no reference: the metric does not apply
    assert M.METRICS["cut_f1"].score({"reference": {"cuts": []}}, {"cuts": []}, None) == 1.0
    assert (
        M.METRICS["cut_f1"].score({"reference": {"cuts": []}}, None, "boom") == 0.0
    )  # failing is not finding one shot
    # the most pairs, not nearest first: (1.0, 1.25) would strand both others
    assert M.match_cuts([1.65, 1.0], [0.6, 1.25]) == 2
    assert M.METRICS["cut_miss"].score({"reference": {}}, out, None) is None
    assert M.METRICS["cut_false"].score({}, out, None) is None and M.METRICS["cut_f1"].score({}, out, None) is None
    assert M.METRICS["cut_f1"].better == "higher" and M.METRICS["cut_miss"].better == "lower"


def test_line_recall_counts_whole_lines_found_in_any_order():
    ref = dict(reference=dict(text="SIGNOR BLITZ\nthe house that Jack built\n\nAND GUTTA PERCHA GOODS."))
    m = M.METRICS["line_recall"]
    assert m.score(ref, dict(text="SIGNOR BLITZ the house that Jack built AND GUTTA PERCHA GOODS."), None) == (3, 3)
    assert m.score(ref, dict(text="SIGNOR BUOITZ\nthe house that Jack built"), None) == (
        2,
        3,
    )  # half a line is found; the last is missed
    assert m.score(ref, dict(text="AND GUTTA PERCHA GOODS.\nSIGNOR BLITZ"), None) == (
        2,
        3,
    )  # read out of order: still found
    # a common word is credited once: "the" read once does not find two lines that are only "the ..."
    two = dict(reference=dict(text="the end\nthe sea"))
    assert m.score(two, dict(text="the"), None) == (1, 2)
    assert m.score(ref, None, "boom") == (0, 3)
    assert m.score({}, dict(text="x"), None) is None
    assert M.found_words(["a", "b", "a"], ["a"]) == [True, False, False]


def test_print_read_is_the_inked_share_of_the_text_blocks_inside_the_reading_s_lines(tmp_path):
    from PIL import Image, ImageDraw

    im = Image.new("L", (400, 300), 235)
    d = ImageDraw.Draw(im)
    for bar in [(50, 50, 349, 59), (50, 80, 349, 89)]:  # two printed lines of equal ink
        d.rectangle(bar, fill=20)
    scan = str(tmp_path / "scan.png")
    im.save(scan, dpi=(200, 200))
    item = dict(
        input=dict(image=scan),
        reference=dict(page=dict(width=400, height=300, dpi=200, blocks=[dict(box=[50, 50, 300, 40])])),
    )
    m = M.METRICS["print_read"]
    both = dict(width=400, lines=[dict(box=[50, 50, 300, 10]), dict(box=[50, 80, 300, 10])])
    assert m.score(item, both, None) == pytest.approx(1.0)
    assert m.score(item, dict(width=400, lines=[dict(box=[50, 50, 300, 10])]), None) == pytest.approx(0.5, abs=0.02)
    assert m.score(item, dict(width=800, lines=[dict(box=[100, 100, 600, 20])]), None) == pytest.approx(
        0.5, abs=0.02
    )  # upscaled reading
    assert m.score(item, dict(text="no boxes"), None) is None
    assert m.score(item, None, "boom") == 0.0
    assert m.score(dict(input=dict(image=scan), reference={}), both, None) is None


# ---- diarization ----------------------------------------------------------------------------------------------------------------------------


def _diar_item(turns, clip=(0, 10), **ref):
    return dict(input=dict(path="a.wav", clip=list(clip)), reference=dict(turns=turns, **ref))


def _turns(*ts):
    return dict(turns=[dict(start=a, end=b, speaker=s) for a, b, s in ts])


def test_der_counts_missed_false_and_confused_speech_after_the_best_mapping():
    item = _diar_item([[0, 4, "a"], [4, 8, "b"], [7, 9, "a"]])
    out = _turns((0, 4.5, "S1"), (4.5, 9, "S2"))
    # 4-4.5 is b's but given to S1 (a's voice): confusion; 7-8 both speak, one answered: missed; 8-9 a's given to S2: confusion
    assert M.METRICS["der"].score(item, out, None) == pytest.approx((2.5, 10.0))
    assert M.METRICS["der_miss"].score(item, out, None) == pytest.approx((1.0, 10.0))
    assert M.METRICS["der_false"].score(item, out, None) == pytest.approx((0.0, 10.0))

    assert M.METRICS["der_confusion"].score(item, out, None) == pytest.approx((1.5, 10.0))
    assert M.METRICS["speaker_count_err"].score(item, out, None) == 0.0


def test_der_names_do_not_matter_and_extra_voices_are_false_alarms_or_confusion():
    item = _diar_item([[0, 5, "Mum"], [5, 10, "Dad"]])
    assert M.METRICS["der"].score(item, _turns((0, 5, "X"), (5, 10, "Y")), None) == pytest.approx((0.0, 10.0))
    split = _turns((0, 5, "X"), (5, 7, "Y"), (7, 10, "Z"))  # Dad heard as two voices: the smaller part is confusion
    assert M.METRICS["der_confusion"].score(item, split, None) == pytest.approx((2.0, 10.0))
    assert M.METRICS["speaker_count_err"].score(item, split, None) == 1.0


def test_der_leaves_out_ignored_stretches_and_a_collar_and_scores_only_the_clip():
    item = _diar_item([[100, 104, "a"], [104, 110, "b"]], clip=(100, 110), ignore=[[106, 108]])
    out = _turns((100, 104, "S1"))  # b's 6 s missed, 2 of them not scored
    assert M.METRICS["der_miss"].score(item, out, None) == pytest.approx((4.0, 8.0))
    collared = _diar_item([[0, 4, "a"], [4, 10, "b"]], collar_s=0.25)
    late = _turns((0, 4.2, "S1"), (4.2, 10, "S2"))  # the boundary 0.2 s late, inside the collar
    assert M.METRICS["der"].score(collared, late, None)[0] == pytest.approx(0.0)
    outside = _diar_item([[0, 4, "a"]], clip=(0, 4))
    assert M.METRICS["der_false"].score(outside, _turns((0, 4, "S1"), (4, 9, "S2")), None) == pytest.approx((0.0, 4.0))


def test_a_failed_diarization_missed_everything_and_an_item_without_turns_is_not_scored():
    item = _diar_item([[0, 3, "a"], [3, 5, "b"]])
    assert M.METRICS["der"].score(item, None, "boom") == pytest.approx((5.0, 5.0))
    assert M.METRICS["der_miss"].score(item, None, "boom") == pytest.approx((5.0, 5.0))
    assert M.METRICS["der_false"].score(item, None, "boom") == pytest.approx((0.0, 5.0))
    assert M.METRICS["speaker_count_err"].score(item, None, "boom") == 2.0
    assert M.METRICS["der"].score(dict(input={}, reference={}), _turns((0, 1, "S1")), None) is None
    no_clip = dict(input=dict(path="a.wav"), reference=dict(turns=[[0, 2, "a"]]))
    assert M.METRICS["der_false"].score(no_clip, _turns((0, 3, "S1")), None) == pytest.approx((1.0, 2.0))


# ---- phonics: one_sound, length_ok (workers/phonics.py measures the clip) ---------------------------------------------------------------
def test_one_sound_and_length_ok(tmp_path):
    import numpy as np
    import soundfile as sf
    from sounds import SR, carrier, hum, silence, vowel

    def wav(name, x):
        p = str(tmp_path / f"{name}.wav")
        sf.write(p, x, SR, subtype="PCM_16")
        return dict(path=p)

    held, short = wav("held", carrier(hum(0.5))), wav("short", carrier(hum(0.1)))
    two = wav("two", np.concatenate([vowel(0.3), silence(0.3), hum(0.5)]))
    m = dict(id="m", input=dict(sound="m"), reference=dict(sound="m"))
    one, ok = M.METRICS["one_sound"].score, M.METRICS["length_ok"].score
    assert one(m, held, None) is True and one(m, two, None) is False and one(m, None, "boom") is False
    assert ok(m, held, None) is True and ok(m, short, None) is False and ok(m, None, "boom") is False
    syl = dict(id="s", input=dict(text="mmmaaannn"), reference=dict(ipa="mæn", min_s=1.0))
    assert ok(syl, held, None) is False and one(syl, held, None) is True
    assert (
        ok(dict(id="x", input=dict(text="hi")), held, None) is None
        and one(dict(id="x", input={}), None, "boom") is None
    )


def test_face_identity_metrics_from_judge_embeddings():
    item = dict(
        reference=dict(
            truth_embedding=[0.8, 0.6],
            ref_embeddings=[[1.0, 0.0], [0.0, 1.0]],
            sibling_embeddings=[[0.6, 0.8]],
            degraded_embedding=[0.0, 1.0],
        )
    )
    out = dict(scored=dict(result=dict(items=[dict(embedding=[1.0, 0.0], norm=23.0)])))
    assert M.METRICS["face_id_truth"].score(item, out, None) == pytest.approx(0.8)
    assert M.METRICS["face_id_copy"].score(item, out, None) == pytest.approx(1.0)
    assert M.METRICS["face_sibling_margin"].score(item, out, None) == pytest.approx(0.2)
    assert M.METRICS["face_id_input"].score(item, out, None) == pytest.approx(0.6)
    assert M.METRICS["face_id_truth"].score(item, None, "boom") is None
    assert M.METRICS["face_id_truth"].score({}, out, None) is None


def test_review_metrics_score_findings_against_known_bugs():
    bugs = [dict(path="a.py", line=40, end_line=44), dict(path="b.py", line=7)]
    it = dict(id="1", reference=dict(bugs=bugs))
    ans = lambda *f: dict(text=json.dumps(dict(findings=list(f))))
    near = dict(path="a.py", line=51, title="t", body="b")  # 7 lines past the bug's last line: still on it
    far = dict(path="a.py", line=60, title="t", body="b")
    other = dict(path="b.py", line=300, title="t", body="b")
    assert M.METRICS["bug_recall"].score(it, ans(near, other), None) == (1, 2)
    assert M.METRICS["bug_recall"].score(it, ans(far, other), None) == (0, 2)
    assert M.METRICS["bug_file_recall"].score(it, ans(far, other), None) == (2, 2)  # the right files, wrong lines
    assert M.METRICS["findings_n"].score(it, ans(near, far, other), None) == 3
    # a failed job, a refusal to answer in JSON and an empty list are all misses, never skipped; an item with no known bug is not scored
    assert M.METRICS["bug_recall"].score(it, None, "boom") == (0, 2)
    assert M.METRICS["bug_recall"].score(it, dict(text="I found nothing."), None) == (0, 2)
    assert M.METRICS["bug_recall"].score(it, ans(), None) == (0, 2)
    assert M.METRICS["bug_recall"].score(dict(id="2"), ans(near), None) is None
    assert M.METRICS["findings_n"].score(it, None, "boom") is None


def test_review_findings_reads_fenced_bare_and_malformed_answers():
    f = dict(path="a.py", line=3, title="t", body="b")
    assert M.review_findings(dict(text="```json\n" + json.dumps(dict(findings=[f])) + "\n```")) == [f]
    assert M.review_findings(dict(text="Here: " + json.dumps([f]))) == [f]
    assert M.review_findings(dict(text=json.dumps(dict(analysis="x", findings=[f, dict(path="a.py"), "no"])))) == [f]
    assert M.review_findings(dict(text="{not json")) == [] and M.review_findings(None) == []
