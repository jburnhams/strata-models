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
        return dict(choices=[dict(logprobs=dict(content=[dict(top_logprobs=next(replies))]))], usage=dict(prompt_tokens=7))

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


def test_llama_decide_needs_a_projector_for_pictures(tmp_path):
    h = dict(key="m", url="x", vision=False, system="s")
    with pytest.raises(RunError, match="no projector"):
        llamadecide.run(h, dict(state="s", questions=QUESTIONS, images=[str(tmp_path / "a.png")]), post=None)
