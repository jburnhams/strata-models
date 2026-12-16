"""The model leaderboard (stratamodels.leaderboard and GET /api/leaderboard): one row per model, from the job table, the API ledger, the catalogue and the kept eval verdicts."""

import pytest
from cloudfakes import ledger  # noqa: F401  (fixture)
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from stratamodels import leaderboard
from stratamodels.db.models import Job
from stratamodels.registry import Registry
from stratamodels.routing import Catalogue
from stratamodels.server.app import create_app
from stratamodels.store import memory_store

NOW = 1_800_000_000.0


def catalogue():
    return Catalogue.from_dict(
        dict(
            backends={
                "local-gpu": dict(kind="local", order=0),
                "local-cpu": dict(kind="local", order=0),
                "claude-api": dict(kind="api", order=3, allowance="spend:claude"),
                "nvidia-nim": dict(kind="api", order=1, allowance="spend:nim"),
            },
            offers={
                "haiku": dict(
                    backend="claude-api",
                    model="claude-haiku-5-5",
                    roles=["text"],
                    tier=3,
                    group="small",
                    priority=10,
                    price={"in": 1.0, "out": 5.0},
                ),
                "kimi": dict(
                    backend="nvidia-nim",
                    model="kimi",
                    roles=["text"],
                    tier=4,
                    free=True,
                    group="large",
                    price={"in": 0.0, "out": 0.0},
                ),
            },
            local={"qwen": {"tier": 2, "group": "medium"}},
        )
    )


def registry():
    return Registry.from_dict(
        dict(
            roles=dict(text=dict(model="qwen")),
            models={
                "qwen": dict(runtime="fake", roles=["text"], vram_gb=7.5),
                "haiku": dict(runtime="claude-api", roles=["text"], vram_gb=0, options=dict(model="claude-haiku-5-5")),
                "kimi": dict(
                    runtime="nim", roles=["text"], vram_gb=0, options=dict(model="kimi", backend="nvidia-nim")
                ),
                "qwen~app": dict(runtime="fake", roles=["text"], vram_gb=7.5),
                "replay": dict(runtime="recorded", roles=["text"], vram_gb=0),
            },
        )
    )


def seeded():
    st = memory_store(lambda: NOW)
    with Session(st.engine) as s:
        for status, secs in (("done", 2.0), ("done", 4.0), ("failed", 1.0)):
            s.add(
                Job(
                    kind="run",
                    app="a",
                    priority="high",
                    status=status,
                    submitted_at=NOW - 100,
                    model="qwen",
                    role="text",
                    started_at=NOW - 99,
                    finished_at=NOW - 50,
                    run_s=secs,
                )
            )
        s.add(
            Job(
                kind="run",
                app="a",
                priority="high",
                status="done",
                submitted_at=NOW - 9e6,
                model="qwen",
                role="text",
                finished_at=NOW - 9e6,
                run_s=50.0,
            )
        )  # before the window
        s.commit()
    for ok, secs, cost in ((True, 3.0, 0.01), (True, 1.0, 0.03), (False, None, 0.0)):
        st.add_api_call(
            at=NOW - 10,
            provider="claude",
            model="claude-haiku-5-5",
            model_key="haiku",
            app="a",
            tokens_in=1000,
            tokens_out=200,
            cost_usd=cost,
            ok=ok,
            seconds=secs,
        )
    return st


def test_rows_describe_each_model_and_leave_out_variants_and_recorded_outputs():
    rows = {
        r["key"]: r for r in leaderboard.build(registry(), catalogue(), seeded(), since=NOW - 86400, resident={"qwen"})
    }
    assert set(rows) == {"qwen", "haiku", "kimi"}
    q, h, k = rows["qwen"], rows["haiku"], rows["kimi"]
    assert (q["where"], q["tier"], q["group"], q["free"], q["paid"], q["resident"], q["default_for"]) == (
        "local",
        2,
        "medium",
        False,
        False,
        True,
        ["text"],
    )
    assert (q["calls"], q["failed"], q["error_rate"], q["median_s"], q["gpu_s"], q["cost_usd"]) == (
        3,
        1,
        pytest.approx(1 / 3),
        4.0,
        6.0,
        None,
    )
    assert (h["where"], h["tier"], h["group"], h["priority"], h["paid"], h["price_in"], h["price_out"]) == (
        "cloud",
        3,
        "small",
        10,
        True,
        1.0,
        5.0,
    )
    assert (h["calls"], h["failed"], h["median_s"], h["tokens_in"], h["tokens_out"]) == (3, 1, 3.0, 3000, 600)
    assert h["cost_usd"] == pytest.approx(0.04) and h["usd_per_call"] == pytest.approx(0.04 / 3)
    assert (k["free"], k["paid"], k["calls"], k["error_rate"], k["median_s"]) == (True, False, 0, None, None)


def test_the_window_decides_what_counts():
    rows = {r["key"]: r for r in leaderboard.build(registry(), catalogue(), seeded(), since=NOW - 1e7)}
    assert rows["qwen"]["calls"] == 4 and rows["qwen"]["gpu_s"] == 56.0


def test_eval_verdicts_are_counted_once_per_experiment_and_netted():
    found = {
        ("text", "haiku"): [
            dict(experiment="e1", candidate="haiku", verdict="better", why=""),
            dict(experiment="e2", candidate="haiku", verdict="worse", why=""),
            dict(experiment="e3", candidate="haiku", verdict="better", why=""),
        ],
        ("vl", "haiku"): [
            dict(experiment="e1", candidate="haiku", verdict="better", why="")
        ],  # the same experiment again under another role
        ("text", "qwen"): [dict(experiment="e1", candidate="base", verdict="baseline", why="")],
    }
    rows = {r["key"]: r for r in leaderboard.build(registry(), catalogue(), seeded(), found=found, since=0)}
    assert rows["haiku"]["evals"] == dict(
        better=2, worse=1, same=0, baseline=0, verdict="same", net=1, experiments=["e1", "e2", "e3"]
    )
    assert rows["qwen"]["evals"]["verdict"] == "baseline" and rows["kimi"]["evals"] == dict(
        better=0, worse=0, same=0, baseline=0, verdict=None, net=0, experiments=[]
    )


def test_config_table_overrides_the_catalogue_tags_and_a_model_too_big_for_the_card_says_why():
    rows = {
        r["key"]: r
        for r in leaderboard.build(
            registry(),
            catalogue(),
            seeded(),
            config={"haiku": dict(size="large", capabilities=["tools"], priority=3)},
            since=0,
            card_gb=6.0,
        )
    }
    assert (rows["haiku"]["group"], rows["haiku"]["priority"], rows["haiku"]["capabilities"]) == ("large", 3, ["tools"])
    assert rows["qwen"]["callable"] is False and rows["qwen"]["why_not"] == "needs 7.5 GB, the card gives 6.0"


def test_the_endpoint_serves_the_rows(scheduler, ledger):  # noqa: F811
    c = TestClient(create_app(scheduler))
    d = c.get("/api/leaderboard", params=dict(days=7)).json()
    assert d["days"] == 7 and {m["key"] for m in d["models"]} >= {"small"} and all("evals" in m for m in d["models"])
    assert c.get("/api/leaderboard", params=dict(days=9999)).json()["days"] == 400.0


def test_batch_only_calls_count_and_a_cpu_model_has_no_gpu_time():
    st = seeded()
    for _ in range(2):  # sent through a batch API: `call_health` leaves them out, the ledger counts them
        st.add_api_call(
            at=NOW - 5,
            provider="gemini",
            model="kimi",
            model_key="kimi",
            app="a",
            tokens_in=10,
            tokens_out=5,
            cost_usd=0.5,
            ok=True,
            seconds=9000.0,
            batch="b1",
        )
    reg = Registry.from_dict(
        dict(
            roles=dict(text=dict(model="kimi")),
            models={
                "kimi": dict(
                    runtime="nim", roles=["text"], vram_gb=0, options=dict(model="kimi", backend="nvidia-nim")
                ),
                "tess": dict(runtime="fake", roles=["text"], vram_gb=0),
            },
        )
    )
    with Session(st.engine) as s:
        s.add(
            Job(
                kind="run",
                app="a",
                priority="high",
                status="done",
                submitted_at=NOW - 9,
                model="tess",
                role="text",
                finished_at=NOW - 5,
                run_s=3.0,
            )
        )
        s.commit()
    rows = {r["key"]: r for r in leaderboard.build(reg, catalogue(), st, since=0)}
    assert (
        rows["kimi"]["calls"],
        rows["kimi"]["cost_usd"],
        rows["kimi"]["usd_per_call"],
        rows["kimi"]["median_s"],
    ) == (2, 1.0, 0.5, None)
    assert (rows["tess"]["calls"], rows["tess"]["gpu_s"]) == (1, None)
