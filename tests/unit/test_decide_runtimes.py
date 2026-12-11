import math

import pytest

from stratamodels.runtimes import RunError, geminidecide, llamadecide

QUESTIONS = {
    "damaged": {"type": "noul", "instructions": "Damaged?", "criteria": {"true": "cracked", "false": "fine"}},
    "kind": {"type": "choice", "instructions": "Kind?", "criteria": {"photo": "a photo", "drawing": ""}},
    "grade": {"type": "score", "instructions": "How bad?", "criteria": ["mild", "bad", "awful"]},
}


def test_gemini_body_maps_questions_and_media(tmp_path):
    png = tmp_path / "a.png"
    png.write_bytes(b"\x89PNG")
    h = dict(model="gemini-decision-1")
    b = geminidecide.body(h, dict(state={"a": 1}, questions=QUESTIONS, images=[str(png)]))
    assert b["model"] == "gemini-decision-1"
    assert [x["type"] for x in b["input"]] == ["text", "image"]
    assert b["questions"]["damaged"]["criteria"] == dict(true_description="cracked", false_description="fine")
    assert b["questions"]["kind"]["criteria"] == {"photo": "a photo", "drawing": ""}
    assert b["questions"]["grade"]["criteria"] == ["mild", "bad", "awful"]


def test_gemini_rejects_bad_names_and_unknown_params():
    h = dict(model="m")
    with pytest.raises(RunError, match="1 to 64"):
        geminidecide.body(h, dict(state="x", questions={"has space": {"type": "noul", "instructions": "i"}}))
    with pytest.raises(RunError, match="unknown params"):
        geminidecide.body(h, dict(state="x", questions=QUESTIONS, prompt="y"))


def test_gemini_falls_to_paid_key_after_free_429(monkeypatch):
    from stratamodels import keys
    from stratamodels.runtimes import cloud

    monkeypatch.setattr(keys, "get", lambda k: k)
    calls = []

    def post(url, body, headers):
        calls.append(headers["x-goog-api-key"])
        if headers["x-goog-api-key"] == "gemini-free":
            raise cloud.HttpError(429, "quota", None)
        return dict(answers={"q": {"type": "noul", "noul": 0.9, "confidence": 0.9}}, usage=dict(total_input_tokens=10))

    h = dict(key="g", model="m", price=None, order=["gemini-free"], limits=[], gate="g", url="u")
    q = {"q": {"type": "noul", "instructions": "i"}}
    with pytest.raises(RunError, match="429"):
        geminidecide.run(h, dict(state="x", questions=q), post=post, sleep=lambda s: None)
    assert calls == ["gemini-free"] * 3


def lp(**probs):
    return [dict(token=t, logprob=math.log(p)) for t, p in probs.items()]


def test_token_probs_sums_variants_and_renormalises():
    top = lp(Yes=0.5, yes=0.1, No=0.2, other=0.2)
    p = llamadecide._token_probs(top, {"yes": "yes", "y": "yes", "no": "no", "n": "no"})
    assert p["yes"] == pytest.approx(0.6 / 0.8) and p["no"] == pytest.approx(0.2 / 0.8)


def test_llama_decide_answers_all_three_types(monkeypatch):
    replies = iter(
        [
            lp(Yes=0.7, No=0.3),
            lp(A=0.2, B=0.8),
            lp(**{"0": 0.1, "1": 0.3, "2": 0.6}),
        ]
    )
    sent = []

    def post(url, body):
        sent.append(body)
        return dict(
            choices=[dict(logprobs=dict(content=[dict(top_logprobs=next(replies))]))], usage=dict(prompt_tokens=7)
        )

    h = dict(key="m", url="http://x", vision=False, system="s")
    r = llamadecide.run(h, dict(state="a mug", questions=QUESTIONS), post=post)
    a = r["answers"]
    assert a["damaged"]["noul"] == pytest.approx(0.7)
    assert a["kind"]["choice"] == "drawing" and a["kind"]["probabilities"]["photo"] == pytest.approx(0.2)
    assert a["grade"]["score"] == pytest.approx(0.3 + 1.2) and a["grade"]["legend"]["2"] == "awful"
    assert r["tokens_in"] == 21 and r["cost_usd"] == 0.0
    assert all(b["max_tokens"] == 1 and b["logprobs"] for b in sent)


def test_llama_decide_shuffle_maps_probabilities_back():
    def post(url, body):
        # always "A": whichever option was shown first gets the mass
        return dict(choices=[dict(logprobs=dict(content=[dict(top_logprobs=lp(A=0.99))]))], usage={})

    h = dict(key="m", url="x", vision=False, system="s")
    q = {"k": {"type": "choice", "instructions": "i", "criteria": {"a": "", "b": "", "c": "", "d": ""}}}
    seen = set()
    for seed in range(8):
        r = llamadecide.run(h, dict(state="s", questions=q, shuffle=seed), post=post)
        seen.add(r["answers"]["k"]["choice"])
    assert len(seen) > 1


def test_llama_decide_without_a_projector_says_pictures_are_unsupported(tmp_path):
    h = dict(key="m", url="x", vision=False, system="s")
    png = tmp_path / "a.png"
    png.write_bytes(b"x")
    r = llamadecide.run(h, dict(state="s", questions=QUESTIONS, images=[str(png)]), post=None)
    assert r["status"] == "failed" and all(v["status"] == "unsupported" for v in r["results"].values())
    assert "does not take image" in r["warnings"][0]


# ---- the universal contract: every decide runtime answers in the shape runtimes/decide.py states --------------------------------------------


def _contract(answers):
    for name, q in QUESTIONS.items():
        a = answers[name]
        assert a["type"] == q["type"] and a["calibrated"] is False
        assert sum(a["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
        assert a["confidence"] == pytest.approx(max(a["probabilities"].values()))
    assert isinstance(answers["damaged"]["answer"], bool) and set(answers["damaged"]["probabilities"]) == {
        "true",
        "false",
    }
    assert answers["kind"]["answer"] in QUESTIONS["kind"]["criteria"]
    assert isinstance(answers["grade"]["answer"], int) and 0 <= answers["grade"]["expected"] <= 2


def test_every_decide_runtime_meets_the_contract(monkeypatch):
    from stratamodels import keys, spend
    from stratamodels.runtimes import subqdecide

    # llama-decide
    replies = iter([lp(Yes=0.7, No=0.3), lp(A=0.2, B=0.8), lp(**{"0": 0.1, "1": 0.3, "2": 0.6})])
    post = lambda url, body: dict(
        choices=[dict(logprobs=dict(content=[dict(top_logprobs=next(replies))]))], usage=dict(prompt_tokens=1)
    )
    local = llamadecide.run(
        dict(key="m", url="x", vision=False, system="s"), dict(state="s", questions=QUESTIONS), post=post
    )
    _contract(local["answers"])
    # a hosted provider's answer, as the two APIs give it
    hosted = dict(
        answers=dict(
            damaged=dict(type="noul", noul=0.8, confidence=0.8),
            kind=dict(type="choice", choice="photo", probabilities=dict(photo=0.9, drawing=0.1), confidence=0.9),
            grade=dict(
                type="score", score=1.4, probabilities={"0": 0.1, "1": 0.4, "2": 0.5}, confidence=0.5, legend={}
            ),
        ),
        usage=dict(total_input_tokens=5, input_tokens=5),
    )
    monkeypatch.setattr(keys, "get", lambda k: k)
    monkeypatch.setattr(spend, "reserve", lambda *a, **k: None)
    monkeypatch.setattr(spend, "release", lambda t: None)
    monkeypatch.setattr(spend, "record", lambda *a, **k: None)
    monkeypatch.setattr(spend, "call_times", lambda *a, **k: [])
    price = dict(input=0.1, output=0.0)
    g = geminidecide.run(
        dict(key="g", model="m", price=None, order=["gemini-free"], limits=[], gate="g", url="u"),
        dict(state="s", questions=QUESTIONS),
        post=lambda u, b, h: hosted,
        sleep=lambda s: None,
    )
    _contract(g["answers"])
    s = subqdecide.run(
        dict(key="s", model="m", price=price, limits=[], gate="s", url="u"),
        dict(state="s", questions=QUESTIONS),
        post=lambda u, b, h: hosted,
        sleep=lambda s: None,
    )
    _contract(s["answers"])


# ---- the design document's API: parts, question types, envelope ---------------------------------------------------------------------------
from stratamodels.runtimes import decide  # noqa: E402

CAPS = dict(image=True, audio=False, video=False, document=False)


def fake_native(p):
    """A model answering every question: yes 0.8, the first option 0.7 of the rest, the top level 0.6."""
    out = {}
    for n, q in p["questions"].items():
        if q["type"] == "noul":
            out[n] = dict(type="noul", noul=0.8, confidence=0.8)
        elif q["type"] == "choice":
            ks = list(q["criteria"])
            rest = 0.3 / max(len(ks) - 1, 1)
            out[n] = dict(
                type="choice",
                choice=ks[0],
                probabilities={k: (0.7 if i == 0 else rest) for i, k in enumerate(ks)},
                confidence=0.7,
            )
        else:
            n_lv = len(q["criteria"])
            pr = {str(i): (0.6 if i == n_lv - 1 else 0.4 / (n_lv - 1)) for i in range(n_lv)}
            out[n] = dict(type="score", score=0, probabilities=pr, confidence=0.6, legend={})
    return dict(answers=decide.canonical(out, p["questions"]), tokens_in=3, tokens_out=0, cost_usd=0.01)


def serve(params, native=fake_native, caps=CAPS, provider="subq"):
    return decide.serve(native, params, caps, "m", provider)


def test_the_document_shape_for_the_three_native_types():
    r = serve(
        dict(
            state=[
                dict(id="meta", type="json", value={"a": 1}),
                dict(id="note", type="text", value="a mug"),
            ],
            questions=dict(
                ok=dict(type="boolean", instructions="Fine?"),
                kind=dict(
                    type="choice",
                    instructions="Kind?",
                    options=[dict(id="a", label="A"), dict(id="b", label="B")],
                    source_ids=["note"],
                ),
                quality=dict(
                    type="score", instructions="Q?", levels=[dict(id="poor", value=0), dict(id="good", value=10)]
                ),
            ),
        )
    )
    assert r["schema_version"] == "decide/1" and r["status"] == "ok" and r["request_id"]
    ok, kind, q = r["results"]["ok"], r["results"]["kind"], r["results"]["quality"]
    assert ok["answer"] == dict(value=True) and ok["distribution"] == {"true": 0.8, "false": pytest.approx(0.2)}
    assert (
        ok["confidence"] is None
        and ok["raw_confidence"] == 0.8
        and ok["probability"] == dict(kind="native", calibrated=False)
    )
    assert (
        kind["answer"] == dict(option="a")
        and set(kind["distribution"]) == {"a", "b"}
        and kind["execution"]["method"] == "native"
    )
    assert (
        q["answer"]["level"] == "good"
        and q["answer"]["expected"] == pytest.approx(0.6 * 10)
        and q["execution"]["model"] == "m"
    )
    assert r["answers"]["kind"]["choice"] == "a" and r["tokens_in"] == 3 and r["provider"] == "subq"


def test_multi_choice_compare_ranking_estimate_are_emulated_and_labelled():
    r = serve(
        dict(
            state="x",
            questions=dict(
                tags=dict(
                    type="multi_choice",
                    instructions="Which?",
                    options=[dict(id="x", label="X"), dict(id="y", label="Y")],
                ),
                better=dict(
                    type="compare",
                    instructions="Which is better?",
                    options=[dict(id="a", label="A"), dict(id="b", label="B")],
                ),
                order=dict(
                    type="ranking",
                    instructions="Rank",
                    items=[dict(id="i1", label="one"), dict(id="i2", label="two")],
                    top_k=1,
                ),
                age=dict(type="estimate", instructions="How old?", range=[0, 100], bins=10, unit="years"),
            ),
        )
    )
    t, b, o, a = (r["results"][k] for k in ("tags", "better", "order", "age"))
    assert t["answer"] == dict(options=["x", "y"]) and sum(t["distribution"].values()) == pytest.approx(1.6)
    assert t["execution"]["method"].startswith("emulated") and "marginal" in t["warnings"][0]
    assert b["answer"]["option"] == "a" and set(b["distribution"]) == {"a", "b", "tie"}
    assert o["answer"]["order"] == ["i1"] and o["probability"]["kind"] == "derived"
    assert (
        a["answer"]["unit"] == "years"
        and 70 <= a["answer"]["value"] <= 80
        and a["answer"]["interval"][0] < a["answer"]["interval"][1]
    )


def test_types_a_model_cannot_answer_are_unsupported_not_faked():
    r = serve(
        dict(
            state="x",
            questions=dict(
                boxes=dict(type="spatial_regions", instructions="Where?"), ok=dict(type="boolean", instructions="Fine?")
            ),
        )
    )
    assert (
        r["status"] == "partial"
        and r["results"]["boxes"]["status"] == "unsupported"
        and r["results"]["ok"]["status"] == "ok"
    )
    assert "dedicated role" in r["results"]["boxes"]["warnings"][0]
    bad = serve(
        dict(
            state="x",
            questions=dict(c=dict(type="choice", instructions="?"), ok=dict(type="boolean", instructions="Fine?")),
        )
    )
    assert bad["results"]["c"]["status"] == "invalid" and bad["status"] == "partial"


def test_a_request_the_model_cannot_take_is_refused_or_unsupported(tmp_path):
    vid = tmp_path / "a.mp4"
    vid.write_bytes(b"x")
    r = serve(
        dict(
            state=[dict(id="v", type="video", path=str(vid))],
            questions=dict(ok=dict(type="boolean", instructions="Fine?")),
        )
    )
    assert r["status"] == "failed" and r["results"]["ok"]["status"] == "unsupported" and "video" in r["warnings"][0]
    for params, msg in (
        (dict(state=[dict(id="v", type="image", asset_id="a1")], questions=QUESTIONS), "asset store"),
        (dict(state="x", questions={"bad id": dict(type="boolean", instructions="i")}), "1 to 64"),
        (dict(state="x", questions=dict(q=dict(type="boolean", instructions="i", source_ids=["nope"]))), "source_ids"),
        (dict(state="x", questions=dict(q=dict(type="maybe", instructions="i"))), "type is one of"),
        (dict(state="x", questions=QUESTIONS, prompt="y"), "unknown params"),
    ):
        with pytest.raises(RunError, match=msg):
            serve(params)
    with pytest.raises(RunError, match="local_only"):
        serve(dict(state="x", questions=QUESTIONS, policy=dict(privacy="local_only")))
    assert (
        serve(dict(state="x", questions=QUESTIONS, policy=dict(privacy="local_only")), provider="local")["status"]
        == "ok"
    )


def test_liquid_wire_omits_noul_criteria_and_sends_data_urls(tmp_path, monkeypatch):
    from stratamodels.runtimes import liquiddecide

    png = tmp_path / "a.png"
    png.write_bytes(b"\x89PNG")
    h = dict(key="l", model="d1.3", price=dict(input=0.02), limits=[], gate="g", url="https://x/v1/systemone")
    b = liquiddecide.body(h, dict(state="x", questions=QUESTIONS, images=[str(png)]))
    assert (
        "criteria" not in b["questions"]["damaged"]
        and b["questions"]["kind"]["criteria"] == QUESTIONS["kind"]["criteria"]
    )
    assert b["images"][0].startswith("data:image/png;base64,") and b["model"] == "d1.3"
    with pytest.raises(RunError, match="at most 128"):
        liquiddecide.body(
            h, dict(state="x", questions={f"q{i}": {"type": "noul", "instructions": "i"} for i in range(129)})
        )
