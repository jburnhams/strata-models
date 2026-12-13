"""Job rows (stratamodels.store): listing with a cursor, usage per app, model stats, pruning old results."""

from sqlalchemy.orm import Session

from stratamodels.store import memory_store


def test_list_filters_and_pages_newest_first(clock):
    s = memory_store(clock)
    for i in range(5):
        s.add(kind="run", role="faces" if i % 2 else "transcribe", model="m", app=f"app{i % 2}", priority="batch")
    assert [j["id"] for j in s.list(limit=2)] == [5, 4] and [j["id"] for j in s.list(before=4, limit=2)] == [3, 2]
    assert {j["role"] for j in s.list(role="faces")} == {"faces"} and all(
        j["app"] == "app0" for j in s.list(app="app0")
    )
    assert s.list(status="done") == [] and s.list(kind="lease") == [] and "result" not in s.list()[0]
    assert s.update(999, status="done") is None and s.get(999) is None


def test_usage_counts_run_time_and_lease_hold_time(clock):
    s = memory_store(clock)
    a = s.add(kind="run", role="faces", model="m", app="bh", priority="batch")
    s.update(a["id"], status="done", started_at=clock.t, finished_at=clock.t + 3, run_s=2.5)
    b = s.add(kind="run", role="faces", model="m", app="bh", priority="batch")
    s.update(b["id"], status="failed", started_at=clock.t, finished_at=clock.t + 1)
    lease = s.add(kind="lease", app="stills", priority="batch")
    s.update(lease["id"], status="running", started_at=clock.t)
    s.add(kind="run", role="faces", model="m", app="never-ran", priority="batch")
    clock.t += 30
    rows = {(r["app"], r["kind"]): r for r in s.usage(0)}
    assert rows[("bh", "run")] == dict(app="bh", kind="run", role="faces", jobs=2, failed=1, gpu_s=2.5)
    assert rows[("stills", "lease")]["gpu_s"] == 30.0 and ("never-ran", "run") not in rows
    assert s.model_stats() == {"m": dict(jobs=1, mean_run_s=2.5, last_at=clock.t - 27)}
    assert s.get(a["id"])["wait_s"] == 0


def test_prune_drops_old_results_and_recover_fails_running_jobs(clock):
    s = memory_store(clock)
    j = s.add(kind="run", role="r", model="m", app="a", priority="batch")
    s.update(j["id"], status="done", result=dict(x=1), finished_at=clock.t)
    clock.t += 8 * 86400
    assert s.prune() == 1 and s.get(j["id"])["result"] is None and s.get(j["id"])["status"] == "done"
    r = s.add(kind="run", role="r", model="m", app="a", priority="batch", status="running")
    assert s.recover() == 1 and s.get(r["id"])["status"] == "failed"


def test_results_and_files_are_rows_of_their_own(clock):
    from stratamodels.store import paths

    s = memory_store(clock)
    j = s.add(
        kind="run",
        role="image-generate",
        model="m",
        app="a",
        priority="batch",
        params=dict(
            prompt="x",
            ref_images=["/in/a.png", "/in/a.png"],
            clip_path="/in/c.wav",
            name="rel/x.png",
            __options__=dict(path="/no"),
        ),
    )
    assert s.files(job_id=j["id"]) == [
        dict(job_id=j["id"], direction="input", path=p, created_at=clock.t) for p in ("/in/a.png", "/in/c.wav")
    ]
    clock.t += 5
    done = s.update(j["id"], status="done", finished_at=clock.t, result=dict(path="/out/1.png", seed=3))
    assert (
        done["result"] == dict(path="/out/1.png", seed=3)
        and s.get(j["id"])["result"]["seed"] == 3
        and s.get(j["id"], result=False).get("result", "none") == "none"
    )
    assert s.files(path="/out/1.png") == [
        dict(job_id=j["id"], direction="output", path="/out/1.png", created_at=clock.t)
    ]
    assert s.update(j["id"], result=dict(n=2))["result"] == dict(n=2)  # a second write replaces the output
    lease = s.add(kind="lease", app="a", priority="batch", params=dict(path="/not/a/run"))
    assert s.files(job_id=lease["id"]) == []
    assert paths(dict(files=["C:\\x\\y.png", "rel"], other="/skip", deep=[dict(audio_path="/z.wav")])) == [
        "C:\\x\\y.png",
        "/z.wav",
    ]
    assert paths(
        dict(shots=[["/frames/a.png", "/frames/b.png"], ["/frames/c.png"]])
    ) == [  # colour-estimate: a list of lists
        "/frames/a.png",
        "/frames/b.png",
        "/frames/c.png",
    ]
    assert s.claim(j["id"], status="running") is None


def test_call_health_counts_calls_failures_and_the_median_of_the_answered_ones_per_model():
    st = memory_store()
    now = 1000.0
    for key, ok, secs, at in (
        ("a", True, 2.0, now),
        ("a", True, 4.0, now),
        ("a", True, 9.0, now),
        ("a", False, 0.3, now),
        ("b", False, 1.0, now),
        ("c", True, 1.0, now - 500),
        (None, True, 1.0, now),
    ):
        st.add_api_call(at=at, provider="nim", model="x", ok=ok, seconds=secs, model_key=key)
    h = st.call_health(since=now - 100)
    assert h == {
        "a": dict(n=4, failed=1, median_s=4.0),
        "b": dict(n=1, failed=1, median_s=None),
    }  # c is too old, no key is not a model


def test_call_health_gives_seconds_per_token_equivalent_and_the_median_call_size():
    st = memory_store()
    for secs, t_in, t_out in ((2.0, 500, 100), (4.0, 1000, 200), (6.0, 1500, 300)):
        st.add_api_call(  # half of the input was read from the cache: it counts like the rest
            at=1000.0,
            provider="nim",
            model="x",
            ok=True,
            seconds=secs,
            model_key="a",
            tokens_in=t_in,
            cache_read=t_in,
            tokens_out=t_out,
        )
    st.add_api_call(
        at=1000.0, provider="nim", model="x", ok=False, seconds=1.0, model_key="a", tokens_in=9, tokens_out=0
    )
    h = st.call_health(since=900.0)["a"]
    weights = [100 + 1000 / 50, 200 + 2000 / 50, 300 + 3000 / 50]  # output plus input / 50
    assert (
        h["s_per_kw"] == round(12.0 / sum(weights) * 1000, 4) and h["median_weight"] == weights[1]
    )  # the failed call is not timed


def test_call_health_leaves_out_batch_calls_whose_seconds_are_the_wait():
    st = memory_store()
    st.add_api_call(at=1000.0, provider="gemini", model="x", ok=True, seconds=3.0, model_key="a")
    st.add_api_call(at=1000.0, provider="gemini", model="x", ok=True, seconds=7200.0, model_key="a", batch="b1")
    assert st.call_health(since=900.0) == {"a": dict(n=1, failed=0, median_s=3.0)}


def test_light_list_matches_the_plain_list_with_the_scheduling_keys_only(clock):
    s = memory_store(clock)
    for i in range(6):
        s.add(
            kind="run",
            role="faces" if i % 2 else "text",
            model="m",
            app=f"app{i % 2}",
            priority="batch",
            params=dict(prompt="p" * 500, batch=True, n=i),
        )
    for kw in (dict(), dict(app="app0"), dict(role="faces", before=6), dict(before=4, limit=2), dict(status="done")):
        plain, light = s.list(**kw), s.list(light=True, **kw)
        assert [j["id"] for j in light] == [j["id"] for j in plain]
        for a, b in zip(plain, light, strict=True):
            assert {k: v for k, v in a.items() if k != "params"} == {k: v for k, v in b.items() if k != "params"}
            assert set(b["params"]) <= {"batch"} and bool(b["params"].get("batch")) == bool(a["params"]["batch"])


def test_call_health_counts_the_recent_calls_and_the_failures_since_the_last_answer():
    st = memory_store()
    now = 1000.0
    for key, at, ok in (
        ("a", 100.0, False),  # before the window
        ("a", 940.0, True),
        ("a", 950.0, False),
        ("a", 960.0, False),
        ("a", 970.0, False),  # three failures in a row since the answer
        ("b", 950.0, False),
        ("b", 990.0, True),  # failed, then answered
    ):
        st.add_api_call(at=at, provider="nim", model="m", ok=ok, seconds=1.0, model_key=key)
    h = st.call_health(since=0.0, recent_since=now - 100)
    assert (h["a"]["n"], h["a"]["recent_n"], h["a"]["recent_streak"]) == (5, 4, 3)
    assert (h["b"]["recent_n"], h["b"]["recent_streak"]) == (2, 0)


def test_clean_takes_nul_characters_out_of_nested_params():
    from stratamodels.store import clean

    got = clean({"messages": [{"role": "tool", "content": "Title(�\x00x)"}], "k\x00": 1, "n": 2})
    assert got == {"messages": [{"role": "tool", "content": "Title(�x)"}], "k": 1, "n": 2}


def test_a_job_is_stored_without_nul_characters_and_old_ones_are_repaired():
    from stratamodels.db.models import Job

    st = memory_store()
    j = st.add(kind="run", role="chat", model="m", app="a", priority="high", params=dict(prompt="a\x00b"))
    assert st.get(j["id"])["params"]["prompt"] == "ab"  # cleaned on the way in
    with Session(st.engine) as s:  # one that got in another way, and one that is already done
        s.add(
            Job(
                kind="run",
                role="chat",
                model="m",
                app="a",
                priority="high",
                status="queued",
                submitted_at=1.0,
                params=dict(prompt="c\x00d"),
            )
        )
        s.add(
            Job(
                kind="run",
                role="chat",
                model="m",
                app="a",
                priority="high",
                status="done",
                submitted_at=1.0,
                params=dict(prompt="e\x00f"),
            )
        )
        s.commit()
    assert st.repair_nul() == 1  # the queued one only
    assert st.repair_nul(everything=True) == 1  # then the done one
    assert st.repair_nul(everything=True) == 0
    assert sorted(x["params"]["prompt"] for x in st.queued()) == ["ab", "cd"]
