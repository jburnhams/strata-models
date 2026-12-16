"""The Evals API (stratamodels.evals.api): listing, running in the background, the analysis, the write-up, blind judging, the media file."""

import collections
import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from stratamodels.server.app import create_app


@pytest.fixture
def client(scheduler, setup):
    stop = scheduler.start()
    app = create_app(scheduler)
    yield TestClient(app)
    app.state.eval_summaries.pool.shutdown(
        wait=True
    )  # a refresh still queued would call C.analyse after this test, inside the next one's monkeypatched count
    stop.set()


RACE_SPEC = """name = "fake-race"
question = "Which fake transcriber is best?"
role = "echo"
dataset = "speech"
metrics = ["wer", "failed"]
[decision]
primary = "wer"
baseline = "base"
min_effect = 0.02
guards = {}
[[candidates]]
name = "base"
model = "small"
params = { drop = 4 }
[[candidates]]
name = "better"
model = "big"
params = { drop = 12 }
[[candidates]]
name = "bad"
model = "small"
params = { drop = 2 }
[[candidates]]
name = "worse"
model = "small"
params = { drop = 2 }
options = { tweak = 2 }
"""


def wait_run(client, name):
    for _ in range(1200):  # up to a minute: a loaded machine runs the fake jobs slowly
        st = client.get(f"/api/evals/{name}/status").json()
        if st["state"] != "running":
            return st
        time.sleep(0.05)
    raise AssertionError("the run did not finish")


def test_list_run_analyse_and_report(client):
    d = client.get("/api/evals").json()
    e = d["experiments"][0]
    assert e["name"] == "fake-asr" and e["outputs"] == 0 and e["total"] == 120 and d["datasets"][0]["n"] == 40
    assert client.get("/api/evals/fake-asr/status").json()["state"] == "idle"
    assert client.post("/api/evals/fake-asr/run", params=dict(limit=10)).json()["state"] == "running"
    st = wait_run(client, "fake-asr")
    assert st["state"] == "done" and st["result"]["ran"] == 30
    assert (
        client.post("/api/evals/fake-asr/run").status_code == 202
        and wait_run(client, "fake-asr")["result"]["ran"] == 90
    )
    assert client.get("/api/evals").json()["experiments"][0]["outputs"] == 120
    a = client.get("/api/evals/fake-asr").json()
    assert a["decision"]["recommendation"] == "better" and a["dataset"]["compared"] == 40
    r = client.get("/api/evals/fake-asr/report")
    assert r.status_code == 200 and r.text.startswith("# fake-asr") and "## Method" in r.text
    assert client.get("/api/evals/nope").status_code == 404 and client.post("/api/evals/nope/run").status_code == 404


def test_blind_judging(client, scheduler):
    assert client.get("/api/evals/fake-asr/pair").json() == dict(pair=None)
    client.post("/api/evals/fake-asr/run")
    wait_run(client, "fake-asr")
    p = client.get("/api/evals/fake-asr/pair").json()["pair"]
    assert p["x"] and p["y"] and "path" not in p["input"] and not p["has_media"] and "better" not in p["token"]
    j = client.post("/api/evals/fake-asr/judgments", json=dict(token=p["token"], winner="x")).json()
    assert j["winner"] == j["x"]
    for _ in range(5):
        p = client.get("/api/evals/fake-asr/pair").json()["pair"]
        client.post("/api/evals/fake-asr/judgments", json=dict(token=p["token"], winner="tie"))
    wait_idle(
        client
    )  # each judgment queues a refresh; on a slow runner the analysis takes over QUICK_S and a GET before it lands is served the kept one, marked stale
    assert client.get("/api/evals/fake-asr").json()["judgments"]["n"] == 6
    assert client.post("/api/evals/fake-asr/judgments", json=dict(token=p["token"], winner="z")).status_code == 400
    assert (
        client.post(
            "/api/evals/fake-asr/judgments",
            json=dict(token=p["token"][:-1] + ("0" if p["token"][-1] != "0" else "1"), winner="x"),
        ).status_code
        == 400
    )
    assert client.post("/api/evals/other/judgments", json=dict(token=p["token"], winner="x")).status_code == 400


def test_media_only_for_files_a_dataset_names(client, tmp_path, setup):
    from stratamodels.evals import core as C

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF0000WAVE")
    scan = tmp_path / "leaf.png"
    scan.write_bytes(b"scan")
    C.write_dataset(
        "speech",
        [
            dict(id="a", input=dict(path=str(wav), say="hello there"), reference=dict(text="hello there")),
            dict(id="b", input=dict(say="x"), reference=dict(text="x")),
            dict(
                id="c", input=dict(image=str(scan)), reference=dict(text="x")
            ),  # no recording: the picture candidates work from
        ],
    )
    assert client.get("/api/evals/fake-asr/media/c").content == b"scan"
    r = client.get("/api/evals/fake-asr/media/a")
    assert r.status_code == 200 and r.content == b"RIFF0000WAVE"
    assert (
        client.get("/api/evals/fake-asr/media/b").status_code == 404
        and client.get("/api/evals/fake-asr/media/zz").status_code == 404
    )


def test_broken_specs_and_datasets_are_reported(client, setup):
    import os

    from stratamodels.evals import core as C

    folder = os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs")
    open(os.path.join(folder, "bad.toml"), "w").write("name = ")
    open(os.path.join(folder, "nodata.toml"), "w").write(
        'name = "nodata"\nquestion = "q"\nrole = "echo"\ndataset = "missing"\nmetrics = ["wer"]\n[[candidates]]\nname = "a"\nmodel = "small"\n'
    )
    ex = {e["name"]: e for e in client.get("/api/evals").json()["experiments"]}
    assert (
        "error" in ex["bad"]
        and "no dataset" in ex["nodata"]["error"]
        and client.get("/api/evals/bad").status_code == 400
    )
    assert client.get("/api/evals/nodata").status_code == 400
    for path in ("report", "outputs"):  # a missing dataset is the request's fault on every page, never a 500
        r = client.get(f"/api/evals/nodata/{path}")
        assert r.status_code == 400 and "no dataset" in r.json()["detail"]
    one = os.path.join(folder, "one.toml")
    open(one, "w").write(
        'name = "one"\nquestion = "q"\nrole = "echo"\ndataset = "speech"\nmetrics = ["wer"]\n[[candidates]]\nname = "a"\nmodel = "small"\n'
    )
    assert client.get("/api/evals/one/pair").status_code == 400

    def boom(*a, **k):
        raise RuntimeError("db away")

    C_run = C.run
    C.run = boom
    try:
        client.post("/api/evals/one/run")
        st = wait_run(client, "one")
        assert st["state"] == "failed" and "db away" in st["error"]
    finally:
        C.run = C_run


def test_no_observations_come_back_as_null_not_nan(client):
    from stratamodels.evals.api import finite

    assert finite(dict(a=float("nan"), b=[1.0, float("inf")], c=(2, "x"))) == dict(a=None, b=[1.0, None], c=[2, "x"])
    a = client.get("/api/evals/fake-asr").json()  # nothing run yet: every value is null, and it is valid JSON
    assert a["dataset"]["compared"] == 0


def test_judgments_count_only_while_their_outputs_are_current(client, scheduler):
    from stratamodels.evals import core as C

    client.post("/api/evals/fake-asr/run")
    wait_run(client, "fake-asr")
    for _ in range(4):
        p = client.get("/api/evals/fake-asr/pair").json()["pair"]
        client.post("/api/evals/fake-asr/judgments", json=dict(token=p["token"], winner="x"))
    wait_idle(
        client
    )  # as above: on a slow runner (macOS CI) a GET before the queued refresh lands is served the kept analysis, stale
    assert client.get("/api/evals/fake-asr").json()["judgments"]["n"] == 4
    s = C.load_spec("fake-asr")
    C.forget(s, scheduler.store.engine)  # outputs regenerated: new keys? same keys (same params), so still counted
    assert len(C.judgments(scheduler.store.engine, "fake-asr")) == 4
    keys = {(c.name, it["id"]): "changed" for c in s.candidates for it in C.load_dataset("speech").items}
    assert C.judgments(scheduler.store.engine, "fake-asr", keys) == []


def test_pairs_with_the_same_output_are_not_offered(client, scheduler):
    from stratamodels.evals.api import same

    assert same(
        dict(segments=[dict(text=" Anders' face grew red.")]), dict(segments=[dict(text="anders' face grew red")])
    )
    assert not same(dict(segments=[dict(text="a b")]), dict(segments=[dict(text="a c")]))
    assert same(dict(path="/a.png", seconds=1.0), dict(path="/a.png", seconds=2.0)) and not same(
        dict(path="/a.png"), dict(path="/b.png")
    )
    client.post("/api/evals/fake-asr/run")
    wait_run(client, "fake-asr")
    seen = []
    for _ in range(30):
        p = client.get("/api/evals/fake-asr/pair").json()["pair"]
        assert not same(p["x"], p["y"])
        seen.append((p["item_id"], frozenset(json.dumps(o, sort_keys=True) for o in (p["x"], p["y"]))))
        client.post("/api/evals/fake-asr/judgments", json=dict(token=p["token"], winner="tie"))
    # Unjudged pairs come first, so no pair is offered twice while 80 differ (40 items: base-better and same-better; base and same read
    # alike, so those two pairs show the same outputs and look alike here, hence at most 2). Counting distinct items instead, as this test
    # once did (> 20 of 40 from 30 random draws), failed on some seeds (4182920893, in CI on 2026-11-24).
    assert max(collections.Counter(seen).values()) <= 2


def test_media_of_a_phrase_is_cut_to_its_clip(client, tmp_path, setup, fake_run):
    from stratamodels.evals import core as C

    wav = tmp_path / "long.flac"
    wav.write_bytes(b"RIFF" + b"0" * 1000)
    C.write_dataset(
        "speech", [dict(id="p", input=dict(path=str(wav), clip=[2.0, 3.0], say="x"), reference=dict(text="x"))]
    )
    fake_run.returns["ffmpeg"] = b"RIFFcut"
    whole = client.get("/api/evals/fake-asr/media/p")  # the whole file, typed: the page cues it to the phrase
    assert whole.headers["content-type"] == "audio/flac" and whole.content.startswith(b"RIFF0") and not fake_run.calls
    r = client.get("/api/evals/fake-asr/media/p", params=dict(cut=1))
    assert r.headers["content-type"] == "audio/wav" and r.content == b"RIFFcut"
    cmd = fake_run.calls[-1]
    assert (
        cmd[cmd.index("-ss") + 1] == "0.00" and cmd[cmd.index("-to") + 1] == "5.00"
    )  # 2 s either side, never before 0
    fake_run.code = 1
    assert client.get("/api/evals/fake-asr/media/p", params=dict(cut=1)).content.startswith(
        b"RIFF0"
    )  # ffmpeg failed: the whole file


def test_the_most_different_pairs_come_first(client, scheduler, setup):
    from stratamodels.evals import core as C

    client.post("/api/evals/fake-asr/run")
    wait_run(client, "fake-asr")
    first = client.get("/api/evals/fake-asr/pair").json()
    assert 0 < first["pair"]["similarity"] < 1 and first["remaining"] > 0
    sims = []
    for _ in range(10):
        p = client.get("/api/evals/fake-asr/pair").json()
        sims.append(p["pair"]["similarity"])
        client.post("/api/evals/fake-asr/judgments", json=dict(token=p["pair"]["token"], winner="tie"))
    assert (
        sims == sorted(sims) or max(sims) - min(sims) < 0.05
    )  # least alike first (ties within 0.02 are picked at random)
    import pytest

    with pytest.raises(C.EvalError, match="unknown similarity"):
        C.parse_spec(
            dict(
                name="x",
                question="q",
                role="r",
                dataset="d",
                metrics=["wer"],
                similarity="smell",
                candidates=[dict(name="a", model="m")],
            )
        )


def test_judging_skips_only_judgments_of_current_outputs_and_rescores_new_outputs(client, scheduler):
    from stratamodels.db.models import EvalJudgment
    from stratamodels.evals import core as C

    client.post("/api/evals/fake-asr/run")
    wait_run(client, "fake-asr")
    first = client.get("/api/evals/fake-asr/pair").json()
    n0 = first["remaining"]
    with C.session(
        scheduler.store.engine
    ) as ses:  # a stale judgment (old outputs) of every pair: must not count as judged
        for it in C.load_dataset("speech").items:
            ses.add(
                EvalJudgment(
                    experiment="fake-asr",
                    item_id=it["id"],
                    a="base",
                    b="better",
                    winner="tie",
                    rater="x",
                    at=1.0,
                    a_key="old",
                    b_key="old",
                )
            )
        ses.commit()
    assert client.get("/api/evals/fake-asr/pair").json()["remaining"] == n0
    s = C.load_spec("fake-asr")
    C.forget(s, scheduler.store.engine, "same")
    client.post("/api/evals/fake-asr/run")
    wait_run(client, "fake-asr")
    assert client.get("/api/evals/fake-asr/pair").json()["pair"] is not None


def wait_idle(client):
    pool = client.app.state.eval_summaries
    pool.pool.submit(lambda: None).result(timeout=60)  # the one worker has done what was queued before


def test_the_analysis_is_kept_and_redone_only_when_asked_or_changed(client, monkeypatch):
    from stratamodels.evals import core as C

    wait_idle(
        client
    )  # the service's start-up warm() works the analysis out in the background: let it finish before counting
    calls = []
    real = C.analyse
    monkeypatch.setattr(C, "analyse", lambda *a, **k: calls.append(1) or real(*a, **k))
    a = client.get("/api/evals/fake-asr").json()
    client.get("/api/evals/fake-asr")
    assert len(calls) == 1 and a["summary"]["stale"] is False  # kept
    client.app.state.eval_summaries.memo.clear()  # a restarted service reads it back from the database
    client.get("/api/evals/fake-asr")
    assert len(calls) == 1
    assert (
        client.post("/api/evals/fake-asr/refresh").status_code == 202
    )  # a score pass changes outputs in place: asked for
    wait_idle(client)
    assert len(calls) == 2
    client.post("/api/evals/fake-asr/run", params=dict(limit=5))
    wait_run(client, "fake-asr")
    wait_idle(client)
    assert len(calls) == 3  # a finished run works it out again
    assert client.get("/api/evals/fake-asr").json()["dataset"]["compared"] == 5 and len(calls) == 3


def test_a_slow_analysis_is_served_stale_while_redone_in_the_background(client, monkeypatch):
    import threading

    from stratamodels.evals import summaries as SU

    sm = client.app.state.eval_summaries
    first = client.get("/api/evals/fake-asr").json()
    assert first["dataset"]["compared"] == 0
    monkeypatch.setattr(SU, "QUICK_S", -1.0)  # every analysis counts as slow
    gate = threading.Event()
    from stratamodels.evals import core as C

    real = C.analyse
    monkeypatch.setattr(C, "analyse", lambda *a, **k: gate.wait(30) and real(*a, **k))
    client.post("/api/evals/fake-asr/run", params=dict(limit=4))
    wait_run(client, "fake-asr")
    a = client.get("/api/evals/fake-asr").json()
    assert a["summary"]["stale"] is True and a["dataset"]["compared"] == 0  # the old one at once, not a wait
    gate.set()
    wait_idle(client)
    b = client.get("/api/evals/fake-asr").json()
    assert b["summary"]["stale"] is False and b["dataset"]["compared"] == 4
    assert sm.pending == {}


def test_a_judgment_refreshes_the_kept_analysis(client):
    client.post("/api/evals/fake-asr/run", params=dict(limit=10))
    wait_run(client, "fake-asr")
    wait_idle(client)
    p = client.get("/api/evals/fake-asr/pair").json()["pair"]
    assert client.post("/api/evals/fake-asr/judgments", json=dict(token=p["token"], winner="x")).status_code == 201
    wait_idle(client)
    from stratamodels.evals import core as C

    sig = client.app.state.eval_summaries.memo["fake-asr"][0]
    from stratamodels.evals.summaries import signature

    assert sig == signature(C.load_spec("fake-asr"), client.app.state.eval_summaries.engine())


def test_warm_works_out_every_experiment(client):
    from stratamodels.db.models import EvalSummary
    from stratamodels.evals import core as C

    sm = client.app.state.eval_summaries
    sm.warm()
    wait_idle(client)
    with C.session(sm.engine()) as s:
        assert {r.experiment for r in s.scalars(C.select(EvalSummary))} >= {"fake-asr"}


def test_a_forced_refresh_joining_a_queued_one_keeps_its_force(client, monkeypatch):
    import threading

    from stratamodels.evals import core as C

    sm = client.app.state.eval_summaries
    client.get("/api/evals/fake-asr")  # kept, current
    calls = []
    real = C.analyse
    monkeypatch.setattr(C, "analyse", lambda *a, **k: calls.append(1) or real(*a, **k))
    gate = threading.Event()
    sm.pool.submit(gate.wait, 30)  # the worker busy (warming another experiment)
    sm.refresh("fake-asr")  # ordinary: would find the signature unchanged
    sm.refresh("fake-asr", force=True)  # a score pass finished meanwhile
    gate.set()
    wait_idle(client)
    assert len(calls) == 1


def test_a_run_refreshes_every_experiment_sharing_its_dataset(client, monkeypatch):
    from stratamodels.evals import core as C

    spec = C.load_spec("fake-asr").to_json()
    assert client.put("/api/evals/twin/spec", json=spec).status_code == 200
    wait_idle(client)
    client.get("/api/evals/twin")
    names = []
    real = C.analyse
    monkeypatch.setattr(C, "analyse", lambda s, *a, **k: names.append(s.name) or real(s, *a, **k))
    client.post("/api/evals/fake-asr/run", params=dict(limit=2))
    wait_run(client, "fake-asr")
    wait_idle(client)
    assert sorted(names) == [
        "fake-asr",
        "twin",
    ]  # twin's outputs may have been rescored in place: worked out again though unchanged


JUDGED_SPEC = """name = "fake-asr-judges"
question = "Which fake transcriber, with a model judge beside the person?"
role = "echo"
dataset = "speech"
metrics = ["wer", "failed"]
judge = true
[decision]
primary = "wer"
baseline = "base"
[[candidates]]
name = "base"
model = "small"
params = { drop = 4 }
[[candidates]]
name = "better"
model = "big"
params = { drop = 12 }
[[judges]]
name = "fox"
kind = "text"
role = "other"
model = "other"
params = { favour = "fox" }
auto = true
"""


def wait_judge(client, name, judge):
    for _ in range(1200):
        st = client.get(f"/api/evals/{name}/judges/status").json().get(judge)
        if st and st["state"] != "running":
            return st
        time.sleep(0.05)
    raise AssertionError("the judge did not finish")


def test_model_judge_beside_a_person(client):
    import os

    open(os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs", "fake-asr-judges.toml"), "w").write(
        JUDGED_SPEC
    )
    name = "fake-asr-judges"
    client.post(f"/api/evals/{name}/run", params=dict(limit=3))
    wait_run(client, name)
    p = client.get(f"/api/evals/{name}/pair").json()
    assert p["remaining"] == 3
    j = client.post(f"/api/evals/{name}/judgments", json=dict(token=p["pair"]["token"], winner="tie")).json()
    st = wait_judge(client, name, "fox")  # auto: the judge took the same pair right after the person
    assert st["state"] == "done" and st["result"]["judged"] == 1
    v = client.get(f"/api/evals/{name}/verdicts/{j['item_id']}").json()["judgments"]
    assert [x["rater"] for x in v] == ["fox", "jonathan"] and v[0]["winner"] == "better" and v[1]["winner"] == "tie"
    assert (
        client.get(f"/api/evals/{name}/pair").json()["remaining"] == 2
    )  # the judge's verdict does not make a pair judged for people
    for _ in range(200):  # the kept analysis catches up with the judge's verdict in the background
        a = client.get(f"/api/evals/{name}").json()
        if a.get("judges", {}).get("fox", {}).get("judged") == 1:
            break
        time.sleep(0.05)
    assert (
        a["judges"]["fox"]["with_people"] == 1
        and a["judges"]["fox"]["tally"]["person_tie"] == 1
        and a["judgments"]["n"] == 1
    )
    assert client.post(f"/api/evals/{name}/judges/nope/run").status_code == 404
    assert client.post(f"/api/evals/{name}/judges/fox/run").json()["state"] == "running"
    assert (
        wait_judge(client, name, "fox")["result"]["judged"] == 0
    )  # pairs = judged: nothing new until people judge more
    d = client.get(f"/api/evals/{name}/judges/fox/disagreements").json()  # the person said tie, the judge "better"
    assert (
        d["judge"] == "fox"
        and len(d["pairs"]) == 1
        and d["pairs"][0]["person"] == "tie"
        and not d["pairs"][0]["borderline"]
    )
    assert client.get(f"/api/evals/{name}/judges/nope/disagreements").status_code == 404
    jid = d["pairs"][0]["judgment_id"]
    assert client.post(f"/api/evals/{name}/judgments/{jid}/borderline", json=dict(borderline=True)).json() == dict(
        id=jid, borderline=True
    )
    assert client.get(f"/api/evals/{name}/judges/fox/disagreements").json()["pairs"][0]["borderline"]
    assert client.post(f"/api/evals/{name}/judgments/999999/borderline", json=dict(borderline=True)).status_code == 404
    for _ in range(200):
        a = client.get(f"/api/evals/{name}").json()
        if a["judges"]["fox"]["tally"].get("borderline") == 1:
            break
        time.sleep(0.05)
    assert a["judges"]["fox"]["with_people"] == 0 and "ranking" in a["judges"]["fox"]


def test_a_pair_comes_back_in_time_and_the_rest_are_scored_behind_it(client, scheduler, monkeypatch):
    import threading
    import time

    from stratamodels.evals import api as A
    from stratamodels.evals import similarity as SIM

    client.post("/api/evals/fake-asr/run")
    wait_run(client, "fake-asr")
    calls, real = [], SIM.similarity

    def slow(x, y, kind=None):
        calls.append(1)
        time.sleep(0.01)
        return real(x, y, kind)

    monkeypatch.setattr(SIM, "similarity", slow)
    monkeypatch.setattr(A, "PAIR_SCORE_S", 0.0)  # no time: score until one pair is usable, leave the rest
    first = client.get("/api/evals/fake-asr/pair").json()
    assert first["pair"] is not None and len(calls) >= 1
    for t in threading.enumerate():
        if t.name == "pair-scores-fake-asr":
            t.join(10)
    n = len(calls)
    assert n > 1  # the rest were scored in the background
    client.get("/api/evals/fake-asr/pair")
    assert len(calls) == n  # and kept: the next request scores nothing again


def test_judged_pairs_come_back_when_only_identical_ones_are_left_unjudged(client, scheduler, monkeypatch):
    import json

    from stratamodels.evals import similarity as SIM

    client.post("/api/evals/fake-asr/run")
    wait_run(client, "fake-asr")
    differs = []

    def one_differs(x, y, kind=None):  # the first pair scored is the only one whose outputs differ
        k = json.dumps(sorted([json.dumps(x, sort_keys=True), json.dumps(y, sort_keys=True)]))
        if not differs:
            differs.append(k)
        return 0.5 if k == differs[0] else 1.0

    monkeypatch.setattr(SIM, "similarity", one_differs)
    for _ in range(10):  # judge the differing pairs (outputs that repeat across candidates can make more than one)
        p = client.get("/api/evals/fake-asr/pair").json()
        assert p["pair"] is not None
        client.post("/api/evals/fake-asr/judgments", json=dict(token=p["pair"]["token"], winner="tie"))
        if p["remaining"] <= 1:
            break
    again = client.get("/api/evals/fake-asr/pair").json()  # only identical pairs are unjudged: a judged one comes back
    assert again["pair"] is not None and again["remaining"] == 0


def test_media_serves_an_items_reference_previews_and_nothing_else(client, tmp_path, setup):
    from stratamodels.evals import core as C

    clip, preview, face, other = (tmp_path / n for n in ("c.mkv", "c.source.mp4", "c.source.face.mp4", "secret.mp4"))
    for f in (clip, preview, face, other):
        f.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    ref = dict(text="x", preview=str(preview), crops=[dict(id="face", path=str(face)), dict(id="bad"), "junk"])
    C.write_dataset(
        "speech",
        [
            dict(id="v", input=dict(path=str(clip), say="x"), reference=ref),
            dict(id="w", input=dict(say="x"), reference=None),
        ],
    )
    r = client.get("/api/evals/fake-asr/media/v", params=dict(file=str(preview)))
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    assert client.get("/api/evals/fake-asr/media/v", params=dict(file=str(face))).status_code == 200
    assert (
        client.get("/api/evals/fake-asr/media/v", params=dict(file=str(other))).status_code == 404
    )  # a file the item does not name
    assert client.get("/api/evals/fake-asr/media/w", params=dict(file=str(preview))).status_code == 404
    assert client.get("/api/evals/fake-asr/media/zz", params=dict(file=str(preview))).status_code == 404
    face.unlink()
    assert client.get("/api/evals/fake-asr/media/v", params=dict(file=str(face))).status_code == 404  # named but gone


ALL_PAIRS_SPEC = """name = "fake-asr-all-pairs"
question = "Which of three fake transcribers, judged every pair against every other?"
role = "echo"
dataset = "speech"
metrics = ["judged", "failed"]
[decision]
primary = "judged"
baseline = "base"
pairs = "{pairs}"
[[candidates]]
name = "base"
model = "small"
params = {{ drop = 4 }}
[[candidates]]
name = "mid"
model = "small"
params = {{ drop = 8 }}
[[candidates]]
name = "better"
model = "big"
params = {{ drop = 12 }}
"""


@pytest.mark.parametrize(("pairs", "offered"), [("baseline", 2), ("all", 3)])
def test_a_judged_eval_offers_every_pair_when_asked(client, pairs, offered):
    # pipelines that all beat the baseline are ranked against each other (Bradley-Terry): pairs = "all" offers mid against better too
    import os

    name = "fake-asr-all-pairs"
    open(os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs", f"{name}.toml"), "w").write(
        ALL_PAIRS_SPEC.format(pairs=pairs)
    )
    client.post(f"/api/evals/{name}/run", params=dict(limit=1))
    wait_run(client, name)
    seen = set()
    for _ in range(offered):
        p = client.get(f"/api/evals/{name}/pair").json()
        j = client.post(f"/api/evals/{name}/judgments", json=dict(token=p["pair"]["token"], winner="x")).json()
        seen.add(frozenset((j["x"], j["y"])))
    assert len(seen) == offered and (frozenset(("mid", "better")) in seen) == (pairs == "all")


@pytest.mark.parametrize(
    ("pairs", "error"),
    [
        ("some", "pairs is baseline, all or a list"),
        ([["a", "a"]], "pairs is baseline, all or a list"),
        ([["a", "b", "c"]], "pairs is baseline, all or a list"),
        ([], "pairs is baseline, all or a list"),
        ([["a", "z"]], "pairs names no candidate"),
    ],
)
def test_pairs_must_be_baseline_all_or_named_pairs_of_candidates(pairs, error):
    from stratamodels.evals import core as C

    with pytest.raises(C.EvalError, match=error):
        C.parse_spec(
            dict(
                name="x",
                question="q",
                role="echo",
                dataset="d",
                metrics=["judged"],
                decision=dict(primary="judged", pairs=pairs),
                candidates=[dict(name="a", model="m"), dict(name="b", model="m")],
            )
        )


def test_a_judged_eval_with_named_pairs_offers_those_and_no_others(client):
    # a preregistered experiment asks about its contrasts only: mid v better and base v better, never base v mid
    import os

    from stratamodels.evals import core as C

    name = "fake-asr-all-pairs"
    spec = (
        ALL_PAIRS_SPEC.replace('pairs = "{pairs}"', 'pairs = [["mid", "better"], ["better", "base"]]')
        .replace("{{", "{")
        .replace("}}", "}")
    )
    open(os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs", f"{name}.toml"), "w").write(spec)
    client.post(f"/api/evals/{name}/run", params=dict(limit=1))
    wait_run(client, name)
    seen = set()
    while (p := client.get(f"/api/evals/{name}/pair").json()["pair"]) and len(seen) < 3:
        j = client.post(f"/api/evals/{name}/judgments", json=dict(token=p["token"], winner="x")).json()
        if frozenset((j["x"], j["y"])) in seen:
            break  # every offered pair judged: judged ones come round again
        seen.add(frozenset((j["x"], j["y"])))
    assert seen == {frozenset(("mid", "better")), frozenset(("better", "base"))}
    assert C.load_spec(name).pairs == [["mid", "better"], ["better", "base"]]


def test_a_candidate_culled_from_judging_is_in_no_new_pair(client):
    import os

    from stratamodels.evals import core as C

    client.post("/api/evals/fake-asr/run")
    wait_run(client, "fake-asr")
    path = os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs", "fake-asr.toml")
    text = open(path).read()
    open(path, "w").write(text.replace("options = { tweak = 1 }", "options = { tweak = 1 }\njudge = false"))
    assert (
        C.load_spec("fake-asr").candidate("same").judge is False
        and "judge" not in C.load_spec("fake-asr").candidate("base").to_json()
    )
    for _ in range(8):
        p = client.get("/api/evals/fake-asr/pair").json()["pair"]
        j = client.post("/api/evals/fake-asr/judgments", json=dict(token=p["token"], winner="tie")).json()
        assert {j["x"], j["y"]} == {"base", "better"}
    assert (
        client.get("/api/evals/fake-asr").json()["candidates"]["same"]["metrics"]["wer"]["value"] is not None
    )  # its results still count
    with pytest.raises(C.EvalError, match="true or false"):
        C.parse_spec(
            dict(
                name="x",
                question="q",
                role="r",
                dataset="d",
                metrics=["failed"],
                candidates=[dict(name="a", model="m", judge="no")],
            )
        )


def test_a_first_analysis_that_takes_long_answers_pending_with_its_progress(client, monkeypatch):
    """A big experiment's first analysis takes minutes (the page metrics binarise every scan): the page gets a stub marked pending, with the
    step under way, rather than hanging, and the analysis itself when it is done."""
    import threading

    from stratamodels.evals import core as C
    from stratamodels.evals import summaries as SU

    wait_idle(client)
    sm = client.app.state.eval_summaries
    sm.memo.clear()
    from stratamodels.db.models import EvalSummary

    with C.session(sm.engine()) as s:  # never analysed
        s.query(EvalSummary).delete()
        s.commit()
    monkeypatch.setattr(SU, "QUICK_S", 0.05)
    gate = threading.Event()
    real = C.analyse

    def slow(spec, engine, progress=None, **k):
        progress("scoring base (wer)", 0, 6)
        gate.wait(30)
        return real(spec, engine, progress=progress, **k)

    monkeypatch.setattr(C, "analyse", slow)
    a = client.get("/api/evals/fake-asr").json()
    assert a["summary"]["pending"] is True and a["experiment"]["name"] == "fake-asr"
    assert a["summary"]["progress"]["step"] == "scoring base (wer)" and a["summary"]["progress"]["total"] == 6
    assert client.get("/api/evals/fake-asr/progress").json()["analysis"]["step"] == "scoring base (wer)"
    assert (
        client.get("/api/evals/fake-asr").json()["summary"]["pending"] is True
    )  # asked again: the same work, not a second one
    r = client.get("/api/evals/fake-asr/report")
    assert r.status_code == 202 and "still being worked out (scoring base (wer))" in r.text
    gate.set()
    for _ in range(200):
        b = client.get("/api/evals/fake-asr").json()
        if not b["summary"].get("pending"):
            break
        time.sleep(0.05)
    assert b["summary"]["stale"] is False and "decision" in b and sm.working == {}


def test_analyse_tells_its_progress():
    import inspect

    from stratamodels.evals import core as C

    assert "progress" in inspect.signature(C.analyse).parameters


def test_progress_says_where_a_run_stands_and_what_the_queue_runs_for_it(client, monkeypatch):
    p = client.get("/api/evals/fake-asr/progress").json()
    assert [(c["name"], c["done"], c["total"], c["failed"]) for c in p["candidates"]] == [
        ("base", 0, 40, 0),
        ("better", 0, 40, 0),
        ("same", 0, 40, 0),
    ]
    assert p["jobs"] == [] and p["run"] is None
    client.post("/api/evals/fake-asr/run", params=dict(limit=3))
    wait_run(client, "fake-asr")
    p = client.get("/api/evals/fake-asr/progress").json()
    assert [c["done"] for c in p["candidates"]] == [3, 3, 3] and p["run"]["state"] == "done"
    from stratamodels.evals import core as C

    say = C.load_dataset("speech").items[7]["input"]["say"]
    fake = [
        dict(
            id=9,
            app="evals",
            kind="run",
            status="running",
            role="echo",
            model="big",
            params=dict(say=say),
            submitted_at=1.0,
            started_at=2.0,
        ),
        dict(
            id=10,
            app="strata-scan",
            kind="run",
            status="running",
            role="echo",
            model="big",
            params=dict(say=say),
            submitted_at=1.0,
            started_at=2.0,
        ),
        dict(
            id=11,
            app="evals",
            kind="run",
            status="queued",
            role="echo",
            model="small",
            params=dict(say="another dataset"),
            submitted_at=1.0,
            started_at=None,
        ),
    ]
    from stratamodels import store as STORE

    monkeypatch.setattr(STORE.Store, "running", lambda self: fake[:2])
    monkeypatch.setattr(STORE.Store, "queued", lambda self: fake[2:])
    jobs = client.get("/api/evals/fake-asr/progress").json()["jobs"]
    assert jobs == [dict(id=9, status="running", role="echo", model="big", item="u7", submitted_at=1.0, started_at=2.0)]


def test_progress_counts_each_pipeline_step(client):
    import os

    specs = os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs")
    with open(os.path.join(specs, "fake-pipe.toml"), "w") as f:
        f.write("""name = "fake-pipe"
question = "q"
role = "echo"
dataset = "speech"
metrics = ["failed"]
[decision]
primary = "failed"
baseline = "base"
[[candidates]]
name = "base"
model = "small"
[[candidates]]
name = "sampled"
model = "big"
items = 3
[[candidates]]
name = "two-step"
model = "small"
[[candidates.stages]]
role = "echo"
model = "big"
input = "{say}"
send = "say"
into = "say"
""")
    p = client.get("/api/evals/fake-pipe/progress").json()
    two = next(c for c in p["candidates"] if c["name"] == "two-step")
    assert two["done"] == 0 and two["steps"] == [dict(role="echo", model="big", done=0, failed=0)]
    client.post("/api/evals/fake-pipe/run", params=dict(limit=2))
    wait_run(client, "fake-pipe")
    cands = {c["name"]: c for c in client.get("/api/evals/fake-pipe/progress").json()["candidates"]}
    two = cands["two-step"]
    assert two["done"] == 2 and two["steps"] == [dict(role="echo", model="big", done=2, failed=0)]
    assert (cands["sampled"]["done"], cands["sampled"]["total"]) == (2, 3)  # its sample is its whole run
    client.post("/api/evals/fake-pipe/run", params=dict(candidate="sampled"))
    wait_run(client, "fake-pipe")
    cands = {c["name"]: c for c in client.get("/api/evals/fake-pipe/progress").json()["candidates"]}
    assert (cands["sampled"]["done"], cands["sampled"]["total"]) == (3, 3)


def test_http_push_dataset_spec_and_recorded_outputs(client):
    # Validation guards on PUT /api/evals/datasets/{name}.
    assert client.put("/api/evals/datasets/..bad", json=dict(items=[])).status_code == 400
    assert client.put("/api/evals/datasets/ext-demo", json=dict(items=[])).status_code == 400
    assert (
        client.put(
            "/api/evals/datasets/ext-demo",
            json=dict(items=[dict(id="a", input=dict(say="hi")), dict(id="a", input=dict(say="dup"))]),
        ).status_code
        == 400
    )
    assert (
        client.put(
            "/api/evals/datasets/ext-demo",
            json=dict(items=[dict(id="a", input=dict(say="hi"), tags=123)]),
        ).status_code
        == 400
    )

    items = [
        dict(id=f"it{i}", input=dict(say=f"hello {i}"), reference=dict(text=f"hello {i}"), tags=dict(kind="short"))
        for i in range(6)
    ]
    ds = client.put("/api/evals/datasets/ext-demo", json=dict(description="pushed from external app", items=items))
    assert ds.status_code == 200
    assert ds.json()["name"] == "ext-demo" and ds.json()["n"] == 6

    spec = {
        "question": "Does arm-b beat arm-a on exact text?",
        "role": "echo",
        "dataset": "ext-demo",
        "metrics": ["wer", "exact_match", "failed"],
        "decision": {"primary": "wer", "baseline": "arm-a", "min_effect": 0.05},
        "candidates": [
            {"name": "arm-a", "model": "ext:arm-a"},
            {"name": "arm-b", "model": "ext:arm-b"},
        ],
    }
    sp = client.put("/api/evals/ext-exp/spec", json=spec)
    assert sp.status_code == 200

    # Validation guards on PUT /api/evals/{name}/outputs/{candidate}.
    assert client.put("/api/evals/nope/outputs/arm-a", json=dict(records=[])).status_code == 404
    assert (
        client.put("/api/evals/ext-exp/outputs/nope", json=dict(records=[dict(item_id="it0", output={})])).status_code
        == 400
    )
    assert client.put("/api/evals/ext-exp/outputs/arm-a", json=dict(records=[])).status_code == 400
    assert (
        client.put(
            "/api/evals/ext-exp/outputs/arm-a",
            json=dict(records=[dict(item_id="missing", output=dict(text="x"))]),
        ).status_code
        == 400
    )
    assert client.put("/api/evals/ext-exp/outputs/arm-a", json=dict(records=[dict(item_id="it0")])).status_code == 400
    assert (
        client.put(
            "/api/evals/ext-exp/outputs/arm-a",
            json=dict(records=[dict(item_id="it0", output=dict(text="x"), run_s="not-a-number")]),
        ).status_code
        == 400
    )

    # Push outputs for both candidates directly over HTTP (no filesystem writes or models.toml edits).
    r_a = client.put(
        "/api/evals/ext-exp/outputs/arm-a",
        json=dict(records=[dict(item_id=f"it{i}", output=dict(text="wrong words"), run_s=0.5) for i in range(6)]),
    )
    assert r_a.status_code == 200 and r_a.json()["recorded"] == 6
    r_b = client.put(
        "/api/evals/ext-exp/outputs/arm-b",
        json=dict(records=[dict(item_id=f"it{i}", output=dict(text=f"hello {i}"), run_s=0.4) for i in range(6)]),
    )
    assert r_b.status_code == 200 and r_b.json()["recorded"] == 6

    wait_idle(client)
    analysis = client.get("/api/evals/ext-exp").json()
    assert analysis["dataset"]["compared"] == 6
    by_cand = analysis["candidates"]
    assert by_cand["arm-b"]["metrics"]["wer"]["value"] == 0.0
    assert by_cand["arm-a"]["metrics"]["wer"]["value"] > 0.5
    report = client.get("/api/evals/ext-exp/report")
    assert report.status_code == 200 and "# ext-exp" in report.text
    pair = client.get("/api/evals/ext-exp/pair").json()["pair"]
    assert pair is not None and pair["x"] != pair["y"]
    assert client.post("/api/evals/ext-exp/judgments", json=dict(token=pair["token"], winner="x")).status_code == 201
    wait_idle(client)
    assert client.get("/api/evals/ext-exp").json()["judgments"]["n"] == 1

    # Retrying with identical outputs preserves existing judgments.
    r_retry = client.put(
        "/api/evals/ext-exp/outputs/arm-a",
        json=dict(records=[dict(item_id=f"it{i}", output=dict(text="wrong words"), run_s=0.5) for i in range(6)]),
    )
    assert r_retry.status_code == 200
    wait_idle(client)
    assert client.get("/api/evals/ext-exp").json()["judgments"]["n"] == 1

    # Upserting an already-recorded item replaces it, invalidates stale judgments referencing replaced keys,
    # and refreshes a second experiment on another dataset sharing the same result keys.
    assert (
        client.put("/api/evals/datasets/ext-demo-copy", json=dict(description="copy", items=items)).status_code == 200
    )
    spec_copy = {**spec, "dataset": "ext-demo-copy"}
    assert client.put("/api/evals/ext-exp-copy/spec", json=spec_copy).status_code == 200
    wait_idle(client)
    assert client.get("/api/evals/ext-exp-copy").json()["candidates"]["arm-a"]["metrics"]["wer"]["value"] > 0.5

    # Fetch a second judging token before replacing arm-a; after replacement, that stale token must be rejected.
    stale_pair = client.get("/api/evals/ext-exp/pair").json()["pair"]
    assert stale_pair is not None

    r_upd = client.put(
        "/api/evals/ext-exp/outputs/arm-a",
        json=dict(records=[dict(item_id=f"it{i}", output=dict(text=f"hello {i}"), run_s=0.3) for i in range(6)]),
    )
    assert r_upd.status_code == 200 and r_upd.json()["recorded"] == 6
    assert (
        client.post("/api/evals/ext-exp/judgments", json=dict(token=stale_pair["token"], winner="x")).status_code == 400
    )
    wait_idle(client)
    updated_exp = client.get("/api/evals/ext-exp").json()
    assert updated_exp["candidates"]["arm-a"]["metrics"]["wer"]["value"] == 0.0
    assert "judgments" not in updated_exp
    assert client.get("/api/evals/ext-exp-copy").json()["candidates"]["arm-a"]["metrics"]["wer"]["value"] == 0.0


def test_the_run_button_races_a_spec_with_four_or_more_candidates(client):
    open(os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs", "fake-race.toml"), "w").write(RACE_SPEC)
    assert client.post("/api/evals/fake-race/run").status_code == 202
    st = wait_run(client, "fake-race")
    assert st["state"] == "done" and set(st["result"]["dropped"]) == {"bad", "worse"}
    assert client.post("/api/evals/fake-race/run", params=dict(exhaustive=True)).status_code == 202
    assert wait_run(client, "fake-race")["result"].get("dropped") is None  # the same candidates, now every item
