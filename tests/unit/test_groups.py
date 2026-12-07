"""Model groups (stratamodels.groups, routing.group_members, the scheduler's fallback): a job names small, medium or large; it runs on the
group's cheapest model that takes what it needs, and moves to the next one only when a model is out of capacity."""

import dataclasses

import pytest

from stratamodels import groups, routing, spend
from stratamodels.registry import Registry
from stratamodels.runtimes import RunError, fake
from stratamodels.scheduler import GROUP, QueueError, Scheduler
from stratamodels.store import memory_store

# ---- what a failure means ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "msg",
    [
        "NVIDIA NIM 429: slow down",
        "HTTP 429: Too Many Requests",
        "HTTP 529: overloaded_error",
        "HTTP 503: the model is overloaded, try again later",
        "You have hit your usage limit. Try again in 5 hours.",
        "quota exceeded for this key",
        "model 'b' is no longer served",
    ],
)
def test_capacity_and_availability_failures_move_on(msg):
    assert groups.is_capacity(RunError(msg))


@pytest.mark.parametrize(
    "msg",
    [
        "HTTP 400: quota value is invalid",  # a bad request names its 4xx, whatever else it says
        "HTTP 401: invalid x-api-key",
        "HTTP 403: forbidden",
        "HTTP 422: schema is malformed",
        "no JSON answer (finish length, 12 characters of text): 'x'",
        "ValueError: boom",
    ],
)
def test_bad_requests_and_model_errors_do_not_move_on(msg):
    assert not groups.is_capacity(RunError(msg))


def test_a_budget_refusal_moves_on():
    assert groups.is_capacity(spend.OverBudget("the call would take the key past its budget"))


def test_a_request_needs_pictures_for_picture_roles_audio_for_audio_and_tools_when_sent():
    assert groups.needs("vision-language") == {"images"}
    assert groups.needs("transcribe", {}) == {"audio"}
    assert groups.needs("text", {"tools": [{"name": "x"}]}) == {"tools"}
    assert groups.needs("text", {"tools": []}) == set()


# ---- the catalogue's groups -----------------------------------------------------------------------------------------------------------------


def test_every_tagged_offer_is_in_a_group_and_haiku_sonnet_opus_are_the_three_guides():
    c = routing.Catalogue.load()
    assert {c.offers[k].group for k in ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")} == {
        "small",
        "medium",
        "large",
    }
    assert c.offers["claude-haiku-5-5"].group == "small" and c.offers["claude-opus-5-5"].group == "large"
    assert "tools" in c.offers["claude-sonnet-5-5"].capabilities
    untagged = sorted(k for k, o in c.offers.items() if not o.group)
    assert untagged == ["nim-nemotron-parse"]  # no tier in the catalogue: left out until someone tags it
    assert all(o.group in routing.SIZES for o in c.offers.values() if o.group)


# ---- which models a group holds -------------------------------------------------------------------------------------------------------------


def _catalogue():
    return routing.Catalogue.from_dict(
        dict(
            backends={
                "local-cpu": dict(kind="local", order=0),
                "agy": dict(kind="subscription", order=1, allowance="agy"),
                "claude": dict(kind="api", order=3),
            },
            offers={
                "agy-c": dict(
                    backend="agy", model="c", roles=["text", "vision-language"], tier=3, images=True, group="small"
                ),
                "claude-b": dict(
                    backend="claude",
                    model="b",
                    roles=["text", "vision-language"],
                    tier=3,
                    images=True,
                    group="small",
                    capabilities=["tools"],
                    price={"in": 0.1, "out": 0.5},
                ),
                "claude-big": dict(backend="claude", model="big", roles=["text"], tier=5, group="large"),
            },
            local={"loc": dict(tier=2, group="small"), "vl": dict(tier=2, group="small", capabilities=["images"])},
        )
    )


def _registry():
    m = dict(runtime="fake", vram_gb=0)
    return Registry.from_dict(
        dict(
            roles=dict(text=dict(model="loc"), **{"vision-language": dict(model="vl")}),
            models=dict(
                loc=dict(m, roles=["text"]),
                vl=dict(m, roles=["vision-language", "text"]),
                b=dict(m, roles=["text", "vision-language"], options=dict(backend="claude", model="b")),
                c=dict(m, roles=["text", "vision-language"], options=dict(backend="agy", model="c")),
                big=dict(m, roles=["text"], options=dict(backend="claude", model="big")),
            ),
        )
    )


def test_a_group_lists_its_models_cheapest_first_local_then_subscription_then_api():
    cat, reg = _catalogue(), _registry()
    assert routing.group_members(cat, reg, "text", "small") == ["loc", "vl", "c", "b"]
    assert routing.group_members(cat, reg, "text", "large") == ["big"]


def test_a_group_only_holds_models_that_take_what_the_request_needs():
    cat, reg = _catalogue(), _registry()
    assert routing.group_members(cat, reg, "text", "small", {"tools"}) == ["b"]
    assert routing.group_members(cat, reg, "vision-language", "small", {"images"}) == ["vl", "c", "b"]
    assert routing.group_members(cat, reg, "text", "medium") == []


def test_an_unknown_group_is_refused():
    with pytest.raises(ValueError, match="one of small, medium, large"):
        routing.group_members(_catalogue(), _registry(), "text", "tiny")


# ---- the scheduler: a group job falls back on capacity errors only --------------------------------------------------------------------------


@pytest.fixture
def grouped(monkeypatch, clock, tmp_path):
    """A scheduler whose group `small` is [a, b, c] for text jobs. Each model's run is recorded in `ran`; a model named in `failing` raises the
    message it maps to."""
    reg = Registry.from_dict(
        dict(
            roles=dict(text=dict(model="a")),
            models=dict(
                a=dict(runtime="fake", roles=["text"], vram_gb=0),
                b=dict(runtime="fake", roles=["text"], vram_gb=0),
                c=dict(runtime="fake", roles=["text"], vram_gb=0),
            ),
        )
    )
    ran, failing = [], {}

    def run(handle, params):
        assert GROUP not in params  # the group's bookkeeping stays with the scheduler
        ran.append(handle["model"])
        if handle["model"] in failing:
            raise RunError(failing[handle["model"]])
        return dict(model=handle["model"])

    monkeypatch.setattr(fake, "run", run)
    s = Scheduler(memory_store(clock), reg, str(tmp_path / "models"), clock=clock)
    s.groups = lambda role, group, need: ["a", "b", "c"] if (role, group) == ("text", "small") and not need else []
    s.ran, s.failing = ran, failing
    return s


def test_a_group_job_runs_on_its_first_model_and_keeps_the_rest(grouped):
    j = grouped.submit("text", {}, "app", model="small")
    assert j["model"] == "a" and j["params"][GROUP]["next"] == ["b", "c"]
    done = grouped.step()
    assert done["status"] == "done" and done["result"] == dict(model="a") and grouped.ran == ["a"]


def test_a_capacity_error_requeues_the_job_for_the_next_model_with_the_failure_kept(grouped):
    grouped.failing["a"] = "HTTP 429: rate limit exceeded"
    j = grouped.submit("text", {}, "app", model="small")
    back = grouped.step()  # a is out of capacity: the job waits again, for b
    assert back["status"] == "queued" and back["model"] == "b"
    assert grouped.store.get(j["id"])["params"][GROUP]["next"] == ["c"]
    assert grouped.store.get(j["id"])["params"][GROUP]["tried"][0]["model"] == "a"
    done = grouped.step()
    assert done["status"] == "done" and done["model"] == "b" and grouped.ran == ["a", "b"]


def test_a_bad_request_fails_the_job_and_does_not_try_the_next_model(grouped):
    grouped.failing["a"] = "HTTP 400: the prompt is malformed"
    j = grouped.submit("text", {}, "app", model="small")
    done = grouped.step()
    assert done["id"] == j["id"] and done["status"] == "failed" and "malformed" in done["error"]
    assert grouped.ran == ["a"]


def test_the_last_model_of_a_group_fails_the_job_with_its_error(grouped):
    for k in ("a", "b", "c"):
        grouped.failing[k] = "HTTP 429: rate limit exceeded"
    j = grouped.submit("text", {}, "app", model="small")
    results = [grouped.step() for _ in range(3)]
    assert [r["status"] for r in results] == ["queued", "queued", "failed"]
    assert grouped.ran == ["a", "b", "c"] and "429" in grouped.store.get(j["id"])["error"]


def test_a_group_with_no_model_for_the_request_is_refused_before_queueing(grouped):
    grouped.groups = lambda role, group, need: []
    with pytest.raises(QueueError, match="no small model can serve 'vision-language' with images"):
        grouped.submit("vision-language", {}, "app", model="small")
    assert grouped.store.queued() == []


def test_a_group_name_is_refused_with_load_options(grouped):
    with pytest.raises(QueueError, match="cannot take load options"):
        grouped.submit("text", {}, "app", model="small", options={"x": 1})


def test_a_model_registered_under_a_group_name_keeps_its_name(grouped):
    grouped.registry.models["small"] = dataclasses.replace(grouped.registry.models["a"], key="small")
    j = grouped.submit("text", {}, "app", model="small")
    assert j["model"] == "small" and GROUP not in j["params"]


def test_a_service_without_groups_refuses_a_group_name_and_names_a_model_instead(grouped):
    grouped.groups = None
    with pytest.raises(QueueError, match="not set up"):
        grouped.submit("text", {}, "app", model="small")


def test_the_service_resolves_groups_against_its_registry_and_catalogue(monkeypatch):
    from stratamodels import runtimes
    from stratamodels.server.app import group_resolver

    reg = Registry.from_dict(
        dict(
            roles=dict(text=dict(model="haiku")),
            models=dict(
                haiku=dict(runtime="claude-api", roles=["text"], vram_gb=0, options=dict(model="claude-haiku-5-5"))
            ),
        )
    )
    monkeypatch.setattr(
        runtimes, "available", lambda: {}
    )  # the runtimes this machine can run (a key is set for claude-api)
    keys = group_resolver(routing.Catalogue.load(), reg, card_gb=11.0)
    assert keys("text", "small", set()) == ["haiku"]
    assert keys("text", "small", {"images"}) == ["haiku"]  # Haiku's offer takes pictures
    assert keys("text", "large", set()) == []  # no served model of that group for this role
    monkeypatch.setattr(runtimes, "available", lambda: {"claude-api": ["the key ANTHROPIC_API_KEY"]})
    assert (
        group_resolver(routing.Catalogue.load(), reg, card_gb=11.0)("text", "small", set()) == []
    )  # no key: not a candidate


def test_a_bulk_call_to_a_group_gives_every_job_the_same_fallback_and_no_batch_mark(grouped):
    ids = grouped.submit_many("text", [{"x": 1}, {"x": 2}], "app", model="small")
    rows = [grouped.store.get(i) for i in ids]
    assert [r["model"] for r in rows] == ["a", "a"]
    assert all(r["params"][GROUP]["next"] == ["b", "c"] and r["params"][GROUP]["group"] == "small" for r in rows)
