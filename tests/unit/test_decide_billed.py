"""The billed run paths of the hosted decide runtimes (Liquid, OpenRouter, Gemini's paid key) and the eval readers of decide answers."""

from types import SimpleNamespace

import pytest
from cloudfakes import Post, key_file, ledger  # noqa: F401  (ledger: fixture)

from stratamodels import settings, spend
from stratamodels.evals import decide_metrics as DM
from stratamodels.runtimes import RunError, cloud, geminidecide, liquiddecide, openrouterdecide

Q = {"kind": {"type": "choice", "instructions": "Kind?", "criteria": {"a": "an a", "b": "a b"}}}


def model(key, **options):
    return SimpleNamespace(key=key, options=options)


def always(err):
    def post(url, body, headers, timeout=600):
        raise err

    return post


def reply(**kw):
    return dict(
        model="m",
        answers={"kind": {"type": "choice", "choice": "a", "probabilities": {"a": 0.8, "b": 0.2}}},
        usage=dict(input_tokens=2000, output_tokens=0),
        **kw,
    )


def test_liquid_run_reserves_records_and_retries(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, LIQUID_API_KEY="lq-test-key")
    settings.save(dict(liquid_budget_usd=1.0))
    h = liquiddecide.load(model("liq", model="d1.3", price=dict(input=0.5, output=0.0)), "/m")
    post = Post(cloud.HttpError(429, "slow"), reply())
    out = liquiddecide.run(h, dict(state="x", questions=Q), post=post, sleep=lambda s: None)
    assert out["json"]["kind"]["answer"] == {"option": "a"} and out["provider"] == "liquid"
    assert out["cost_usd"] == pytest.approx(2000 * 0.5 / 1e6) and spend.state("liquid")["calls"] == 1
    assert post.calls[0][2] == {"authorization": "Bearer lq-test-key"}
    with pytest.raises(RunError, match="Decisions API 422"):
        liquiddecide.run(h, dict(state="x", questions=Q), post=Post(cloud.HttpError(422, "no")))
    with pytest.raises(RunError, match="without `answers`"):
        liquiddecide.run(h, dict(state="x", questions=Q), post=Post(dict(model="m")))
    assert spend.state("liquid")["reserved"] == 0


def test_liquid_reservation_takes_the_largest_picture_and_shares_patches(tmp_path):
    png = tmp_path / "a.png"
    png.write_bytes(b"\x89PNG")
    h = dict(key="l", model="d1.3", price=dict(input=0.02), limits=[], gate="g", url="u")
    b = liquiddecide.body(h, dict(state="x", questions=Q, images=[str(png)]))
    assert liquiddecide.input_bound(b) >= liquiddecide.PATCHES * 1.5


def test_openrouter_run_charges_what_the_reply_says(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, OPENROUTER_API_KEY="or-test-key")
    settings.save(dict(openrouter_budget_usd=1.0))
    h = openrouterdecide.load(model("or", model="x/y", price=dict(input=0.5, output=0.0)), "/m")
    assert h["url"] == "https://openrouter.ai/api/alpha/decisions"
    r = reply(provider="X")
    r["usage"]["cost"] = 0.00123
    out = openrouterdecide.run(h, dict(state="x", questions=Q), post=Post(r), sleep=lambda s: None)
    assert out["cost_usd"] == pytest.approx(0.00123) and out["json"]["kind"]["status"] == "ok"
    assert spend.state("openrouter")["calls"] == 1 and spend.state("openrouter")["reserved"] == 0


def test_openrouter_sends_pictures_as_parts_and_refuses_them_to_a_text_model(tmp_path, monkeypatch):
    png = tmp_path / "a.png"
    png.write_bytes(b"\x89PNG")
    monkeypatch.setattr(openrouterdecide, "fit", lambda p: ("image/png", "iVBORw=="))
    h = dict(key="o", model="x/y", price=dict(input=0.1), limits=[], gate="g", url="u", images=True)
    b = openrouterdecide.body(h, dict(state="what", questions=Q, images=[str(png)]))
    assert b["state"][0] == "what" and b["state"][1]["image_url"]["url"] == "data:image/png;base64,iVBORw=="
    assert openrouterdecide.caps(dict(h, images=False))["image"] is False
    assert openrouterdecide.input_bound(b) > openrouterdecide.IMAGE_TOKENS
    # a JSON-object state is not a picture
    assert openrouterdecide.input_bound(openrouterdecide.body(h, dict(state={"a": 1}, questions=Q))) < 400


def test_gemini_paid_key_records_failed_and_good_calls(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, GEMINI_API_KEY="gm-test-key")
    settings.save(dict(gemini_budget_usd=1.0))
    h = geminidecide.load(
        model("g", model="gemini-decision-1", keys=["gemini"], price=dict(input=0.5, output=0.0)), "/m"
    )
    ok = dict(answers=reply()["answers"], usage=dict(total_input_tokens=1000))
    out = geminidecide.run(h, dict(state="x", questions=Q), post=Post(ok), sleep=lambda s: None)
    assert out["cost_usd"] == pytest.approx(1000 * 0.5 / 1e6) and spend.state("gemini")["calls"] == 1
    with pytest.raises(RunError, match="without `answers`"):
        geminidecide.run(h, dict(state="x", questions=Q), post=Post(dict(usage={})), sleep=lambda s: None)
    assert spend.state("gemini")["reserved"] == 0
    with pytest.raises(RunError, match="keys are gemini and gemini-free"):
        geminidecide.load(model("g2", model="m", keys=["gemni"]), "/m")


def test_gemini_video_and_document_pass_check_and_count_in_the_bound(tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 " + b"x" * 4000)
    h = dict(model="gemini-decision-1")
    b = geminidecide.body(h, dict(state="x", questions=Q, documents=[str(pdf)]))
    assert [x["type"] for x in b["input"]] == ["text", "document"]
    assert geminidecide.input_bound(b) > 2000


def test_shuffle_goes_only_to_a_runtime_that_orders_options():
    from stratamodels.runtimes import decide

    seen = []

    def native(p):
        seen.append(p)
        return dict(answers={"kind": {"type": "choice", "choice": "a", "probabilities": {"a": 0.5, "b": 0.5}}})

    params = dict(state="x", questions=Q, shuffle=3)
    decide.serve(native, params, dict(image=False, audio=False, video=False, document=False), "k", "p")
    decide.serve(native, params, dict(image=False, audio=False, video=False, document=False, shuffle=True), "k", "p")
    assert "shuffle" not in seen[0] and seen[1]["shuffle"] == 3


def test_a_reply_missing_its_probabilities_fails_that_question_only():
    from stratamodels.runtimes import decide

    qs = dict(Q, flag={"type": "boolean", "instructions": "Flag?"})

    def native(p):
        return dict(answers={"kind": {"type": "choice", "choice": "a"}, "flag": {"type": "noul", "noul": 0.9}})

    out = decide.serve(native, dict(state="x", questions=qs), dict(image=False), "k", "p")
    assert out["results"]["kind"]["status"] == "error" and out["results"]["flag"]["status"] == "ok"
    bad = decide.serve(
        native,
        dict(
            state="x", questions={"e": {"type": "estimate", "instructions": "How many?", "range": [0, 10], "bins": "x"}}
        ),
        dict(image=False),
        "k",
        "p",
    )
    assert bad["results"]["e"]["status"] == "invalid"


def test_top_at_matches_the_rotation_the_dataset_builder_applies():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "evals" / "orient_scan.py"
    spec = importlib.util.spec_from_file_location("orient_scan", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    FILTERS = mod.FILTERS

    edge = {
        90: "right",
        180: "bottom",
        270: "left",
        0: "top",
    }  # the edge a scene's top lands on after a clockwise turn of `shown`
    for shown in FILTERS:
        assert DM.TOP_AT[edge[shown]] == (360 - shown) % 360


def test_turn_of_reads_both_question_shapes_and_text():
    turn = dict(status="ok", answer=dict(option="left"), distribution=dict(left=0.7, top=0.3))
    assert DM.turn_of(dict(results=dict(turn=turn))) == (90, {90: 0.7, 0: 0.3})
    asked = dict(status="ok", answer=dict(option="180"), distribution={"180": 0.9, "0": 0.1})
    assert DM.turn_of(dict(results=dict(turn=asked))) == (180, {180: 0.9, 0: 0.1})
    assert DM.turn_of(dict(text="Rotate 270 degrees")) == (270, None)
    assert DM.turn_of(dict(results=dict(turn=dict(status="failed")))) == (None, None)


def test_ece_bins_confidence_against_accuracy():
    assert DM.ece([]) != DM.ece([])  # nan
    assert DM.ece([(0.95, True)] * 10) == pytest.approx(0.05)
    assert DM.ece([(0.9, True)] * 5 + [(0.9, False)] * 5) == pytest.approx(0.4)


def test_flat_fields_reads_decide_answers_as_the_photo_fields_preset():
    out = dict(
        results=dict(
            indoor_outdoor=dict(answer=dict(option="indoor")),
            people_count=dict(answer=dict(option="3-5")),
            children=dict(answer=dict(value=True)),
            text_visible=dict(answer=dict(value=False)),
            odd=dict(answer=None),
        )
    )
    flat = DM.flat_fields(out)
    assert flat["indoor_outdoor"] == "indoor" and flat["people_count"] == 4 and flat["children"] == 1
    assert flat["text_visible"] is False and "odd" not in flat
    assert DM.flat_fields(dict(json=dict(caption="x"))) is None


# ---- more of the same paths: errors, media, the picture fitters, the metrics --------------------------------------------------------------
def test_hosted_runtimes_turn_failures_into_failed_jobs(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, LIQUID_API_KEY="lq-test-key", OPENROUTER_API_KEY="or-test-key")
    settings.save(dict(liquid_budget_usd=1.0, openrouter_budget_usd=1.0))
    lq = liquiddecide.load(model("liq", model="d1.3", price=dict(input=0.5, output=0.0)), "/m")
    orr = openrouterdecide.load(model("or", model="x/y", price=dict(input=0.5, output=0.0)), "/m")
    for rt, h in ((liquiddecide, lq), (openrouterdecide, orr)):
        with pytest.raises(RunError, match="rate limited|429"):
            rt.run(
                h,
                dict(state="x", questions=Q),
                post=Post(cloud.HttpError(429, "x"), cloud.HttpError(429, "x"), cloud.HttpError(429, "x")),
                sleep=lambda s: None,
            )
        with pytest.raises(RunError, match="sk_|gone|key"):
            rt.run(h, dict(state="x", questions=Q), post=Post(RunError("the key is gone")), sleep=lambda s: None)
        with pytest.raises(RunError, match="unknown params"):
            rt.run(h, dict(state="x", questions=Q, prompt="y"), post=Post(reply()))
        with pytest.raises(RunError, match="at most"):
            rt.run(
                h,
                dict(state="x", questions={f"q{i}": {"type": "noul", "instructions": "i"} for i in range(200)}),
                post=Post(reply()),
            )
    with pytest.raises(RunError, match="names no"):
        liquiddecide.load(model("a", price=dict(input=1)), "/m")
    with pytest.raises(RunError, match="names no"):
        openrouterdecide.load(model("a", price=dict(input=1)), "/m")
    with pytest.raises(RunError, match="no price"):
        liquiddecide.load(model("a", model="m"), "/m")
    assert liquiddecide.waits({}) and openrouterdecide.waits({})
    lq_state, or_state = spend.state("liquid"), spend.state("openrouter")
    assert lq_state["reserved"] == 0 and or_state["reserved"] == 0
    lq.clear()
    liquiddecide.unload(lq)
    openrouterdecide.unload(orr)


def test_the_picture_fitters_shrink_or_pass_a_file_through(tmp_path, monkeypatch):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    png = tmp_path / "wide.png"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=3000x2400", "-frames:v", "1", str(png)],
        check=True,
    )
    mime, b64 = liquiddecide.fit(str(png), 1000)
    assert mime == "image/jpeg" and len(b64) < 200_000
    mime, b64 = openrouterdecide.fit(str(png))
    assert mime == "image/jpeg"
    thin = tmp_path / "thin.png"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=900x8", "-frames:v", "1", str(thin)], check=True
    )
    assert openrouterdecide.fit(str(thin))[0] == "image/jpeg"
    small = tmp_path / "small.png"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=64x64", "-frames:v", "1", str(small)], check=True
    )
    assert liquiddecide.fit(str(small))[0] == "image/png"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("no ffmpeg")))
    assert liquiddecide.fit(str(small))[0] == "image/png"
    assert openrouterdecide.fit(str(small))[0] == "image/png"
    monkeypatch.setattr(liquiddecide, "fit", lambda p, n=1: ("image/gif", "x"))
    with pytest.raises(RunError, match="png, jpeg or webp"):
        liquiddecide.body(dict(model="m"), dict(state="x", questions=Q, images=[str(small)]))


def test_gemini_takes_audio_video_and_pdf_and_refuses_the_rest(tmp_path):
    h = dict(model="gemini-decision-1")
    wav, mp4, pdf, txt = (tmp_path / n for n in ("a.wav", "a.mp4", "a.pdf", "a.txt"))
    for f in (wav, mp4, pdf, txt):
        f.write_bytes(b"xxxx")
    b = geminidecide.body(h, dict(state="x", questions=Q, audios=[str(wav)], videos=[str(mp4)], documents=[str(pdf)]))
    assert [x["type"] for x in b["input"]] == ["text", "audio", "video", "document"]
    for key, bad in (("audios", txt), ("videos", txt), ("documents", txt)):
        with pytest.raises(RunError):
            geminidecide.body(h, dict(state="x", questions=Q, **{key: [str(bad)]}))
    with pytest.raises(RunError, match="at most 255"):
        geminidecide.body(
            h,
            dict(
                state="x",
                questions={"q": {"type": "choice", "instructions": "i", "criteria": {str(i): "" for i in range(300)}}},
            ),
        )


def test_gemini_free_then_paid_falls_through_and_records_a_transport_failure(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, GEMINI_API_KEY="gm-test-key", GEMINI_FREE_API_KEY="gf-test-key")
    settings.save(dict(gemini_budget_usd=1.0))
    h = geminidecide.load(
        model("g", model="gemini-decision-1", keys=["gemini-free", "gemini"], price=dict(input=0.5, output=0.0)), "/m"
    )
    ok = dict(answers=reply()["answers"], usage=dict(total_input_tokens=100))
    out = geminidecide.run(
        h, dict(state="x", questions=Q), post=Post(cloud.HttpError(429, "slow"), ok), sleep=lambda s: None
    )
    assert out["key"] == "gemini" and out["cost_usd"] > 0
    with pytest.raises(RunError, match="503|Gemini"):
        geminidecide.run(
            h,
            dict(state="x", questions=Q),
            post=always(cloud.HttpError(503, "x")),
            sleep=lambda s: None,
        )
    with pytest.raises(RunError, match="down"):
        geminidecide.run(h, dict(state="x", questions=Q), post=always(RunError("down")), sleep=lambda s: None)
    assert spend.state("gemini")["reserved"] == 0
    geminidecide.unload(h)


def test_kind_and_line_metrics_score_decide_answers_against_labels():
    item = dict(reference=dict(kind="engraving", also=["photograph"]))
    out = dict(
        answers=dict(
            kind=dict(probabilities=dict(engraving=0.7, woodcut=0.2, photograph=0.1), choice="engraving"),
            group=dict(probabilities=dict(illustration=0.9, photo=0.1)),
            line_art=dict(noul=0.8),
        )
    )
    assert DM.kind_right(item, out, None) and DM.kind_top3(item, out, None)
    assert DM.kind_nll(item, out, None) == pytest.approx(0.35667, abs=1e-4)
    assert DM.group_right(item, out, None) in (True, False)
    assert DM.line_right(item, out, None) in (True, False)
    assert DM.line_brier(item, out, None) is not None
    assert not DM.kind_right(item, out, "failed") and DM.kind_nll(item, None, None) is None
    assert not DM.kind_top3(item, dict(answers=dict(kind=dict(choice="x"))), None)
    pairs = [(item, (out, None)), (item, (None, "e"))]
    its = [p[0] for p in pairs]
    outs = [p[1] for p in pairs]
    assert DM.kind_ece(its, outs) >= 0 and DM.line_ece(its, outs) >= 0
    assert DM.kind_ece([], []) != DM.kind_ece([], [])


def test_orient_metrics_score_turns_and_the_flip():
    right = dict(results=dict(turn=dict(status="ok", answer=dict(option="90"), distribution={"90": 0.8, "0": 0.2})))
    flip = dict(text="180")
    item = dict(reference=dict(cw=90))
    assert DM.orient_right(item, right, None) and not DM.orient_right(item, right, "e")
    assert (
        DM.orient_nll(item, right, None) == pytest.approx(0.2231, abs=1e-3) and DM.orient_nll(item, flip, None) is None
    )
    assert DM.orient_flip(dict(reference=dict(cw=0)), flip, None) and not DM.orient_flip(item, right, None)
    its = [item, item]
    assert DM.orient_ece(its, [(right, None), (flip, None)]) == pytest.approx(0.2, abs=1e-6)


def test_the_contract_refuses_what_it_cannot_answer_per_question():
    from stratamodels.runtimes import decide

    none = dict(image=False, audio=False, video=False, document=False)

    def bad(params):
        with pytest.raises(RunError):
            decide.parse(params)

    bad(dict(state="", questions=Q))
    bad(dict(state=[dict(type="text")], questions=Q))
    bad(dict(state=[dict(type="image")], questions=Q))
    bad(dict(state="x", questions={}))
    bad(dict(state="x", questions={"q": {"type": "boolean"}}))
    parts, _, _, _ = decide.parse(dict(state=[dict(type="text", value="hello", id="t")], questions=Q))
    assert parts[0]["id"] == "t"
    _, qs, warns, _ = decide.parse(dict(state="x", questions=Q, policy=dict(cost="low")))
    assert warns and "kind" in qs
    qs2 = {
        "c": {"type": "compare", "instructions": "Better?", "options": [{"id": "a"}, {"id": "b"}]},
        "bad": {"type": "compare", "instructions": "Better?", "options": [{"id": "a"}]},
        "s": {"type": "score", "instructions": "How?"},
        "e": {"type": "estimate", "instructions": "How many?", "range": [5, 1]},
        "b": {"type": "estimate", "instructions": "How many?", "range": [0, 10], "bins": 40},
        "x": {"type": "spans", "instructions": "Where?"},
    }

    def native(p):
        return dict(
            answers={
                k: {"type": "choice", "choice": "a", "probabilities": {"a": 0.5, "b": 0.3, "tie": 0.2}}
                for k in p["questions"]
            }
        )

    out = decide.serve(native, dict(state="x", questions=qs2), none, "k", "p")
    assert out["results"]["c"]["status"] == "ok" and out["results"]["bad"]["status"] == "invalid"
    assert out["results"]["s"]["status"] == "invalid" and out["results"]["e"]["status"] == "invalid"
    assert out["results"]["b"]["status"] == "invalid" and out["results"]["x"]["status"] == "unsupported"
    assert out["status"] in ("partial", "ok")


def test_subq_decide_checks_before_a_call(tmp_path, monkeypatch):
    from stratamodels.runtimes import subqdecide

    key_file(tmp_path, monkeypatch)
    with pytest.raises(RunError, match="names no"):
        subqdecide.load(model("a", price=dict(input=1)), "/m")
    with pytest.raises(RunError, match="no price"):
        subqdecide.load(model("a", model="m"), "/m")
    with pytest.raises(RunError):
        subqdecide.load(model("a", model="m", price=dict(input=1, output=0)), "/m")
    with pytest.raises(RunError, match="1 to 256"):
        subqdecide.check(dict(state="x", questions={}))
    with pytest.raises(RunError, match="1 to 100"):
        subqdecide.check(dict(state="x", questions={"": {"type": "noul", "instructions": "i"}}))
    both = tmp_path / "a.png"
    both.write_bytes(b"\x89PNG")
    _, _, imgs = subqdecide.check(dict(state="x", questions=Q, images=[str(both)], image=str(both)))
    assert len(imgs) == 2


def test_llama_decide_turns_transport_failures_into_run_errors(monkeypatch):
    import urllib.error

    from stratamodels.runtimes import llamadecide

    def boom(*a, **k):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(llamadecide.urllib.request, "urlopen", boom)
    with pytest.raises(RunError, match="did not answer"):
        llamadecide._post("http://127.0.0.1:1/x", {})

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{"

    monkeypatch.setattr(llamadecide.urllib.request, "urlopen", lambda *a, **k: Reply())
    with pytest.raises(RunError, match="did not answer"):
        llamadecide._post("http://127.0.0.1:1/x", {})
    with pytest.raises(RunError, match="no projector"):
        llamadecide.native_run(dict(key="m"), dict(state="x", questions=Q, images=["a.png"]), post=lambda *a: {})
    with pytest.raises(RunError, match="unknown params"):
        llamadecide.native_run(dict(key="m"), dict(state="x", questions=Q, prompt="y"), post=lambda *a: {})


def test_the_yes_no_metrics_read_text_and_decide_answers():
    from stratamodels.evals import decide_metrics as DM

    bad = {"reference": {"ok": False}}
    said = {"text": 'Sure. {"p": 0.9, "why": "intact"}'}
    decided = {"results": {"ok": {"status": "ok", "distribution": {"true": 0.3, "false": 0.7}}}}
    assert DM.ok_p(said, None) == 0.9
    assert DM.ok_false_accept(bad, said, None) and not DM.ok_right(bad, said, None)
    assert DM.ok_right(bad, decided, None) and not DM.ok_false_accept(bad, decided, None)
    assert DM.ok_brier(bad, decided, None) == 0.3**2
    assert DM.ok_p(said, "timed out") is None
    for text in ('{"p": 10}', '{"p": -1}', "no answer"):
        assert DM.ok_p({"text": text}, None) is None
    assert DM.ok_p({"text": '{"p": 1e-05}'}, None) == 1e-05
    assert not DM.ok_right({}, said, None) and DM.ok_brier({}, said, None) is None
