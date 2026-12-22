"""Model groups (stratamodels.groups, routing.group_members, the scheduler's fallback): a job names small, medium or large; it runs on the
group's cheapest model that takes what it needs, and moves to the next one only when a model is out of capacity."""

import collections
import dataclasses

import pytest

from stratamodels import groups, routing, spend
from stratamodels.registry import Registry
from stratamodels.runtimes import RunError, fake
from stratamodels.scheduler import ALLOW_LARGE, GROUP, QueueError, Scheduler
from stratamodels.store import memory_store

# ---- what a failure means ------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "msg",
    [
        "NVIDIA NIM 429: slow down",
        "HTTP 429: Too Many Requests",
        "HTTP 529: overloaded_error",
        "HTTP 503: the model is overloaded, try again later",
        'Meta Model API 504: {"error":{"code":"backend_connection_lost","message":"request timed out"}}',
        'Meta Model API 500: {"error":{"code":"backend_connection_lost","message":"internal server error"}}',
        "HTTP 502: bad gateway",
        "You have hit your usage limit. Try again in 5 hours.",
        "quota exceeded for this key",
        "model 'b' is no longer served",
        "codex: codex 5h has 0% left (resets in 3h), try again after the reset or use another model",
    ],
)
def test_capacity_and_availability_failures_move_on(msg):
    assert groups.is_capacity(RunError(msg))


@pytest.mark.parametrize(
    "msg",
    [
        "HTTP 400: quota value is invalid",  # a bad request names its 4xx, whatever else it says
        "HTTP 403: forbidden",  # a request refused by policy can be any model's answer: it counts towards the three
        "HTTP 400: the text mentions error 404 and gone",
        "HTTP 422: schema is malformed",
        "no JSON answer (finish length, 12 characters of text): 'x'",
        "ValueError: boom",
    ],
)
def test_bad_requests_and_model_errors_do_not_move_on(msg):
    assert not groups.is_capacity(RunError(msg))


@pytest.mark.parametrize(
    "msg",
    [
        "HTTP 401: invalid x-api-key",  # this model's key is refused, not the request
        'OpenRouter API 404: {"error":{"message":"No endpoints found matching your data policy"}}',
        "NVIDIA NIM 410: Gone",
    ],
)
def test_a_model_that_cannot_be_used_at_all_is_no_fault_of_the_request(msg):
    assert groups.is_capacity(RunError(msg))
    assert groups.fault(RunError(msg)) == "capacity"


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
        "small,small-fast",  # Haiku is in the quick end of small as well as small itself
        "medium",
        "large",
    }
    assert c.offers["claude-haiku-5-5"].group == "small,small-fast" and c.offers["claude-opus-5-5"].group == "large"
    assert "tools" in c.offers["claude-sonnet-5-5"].capabilities
    untagged = sorted(k for k, o in c.offers.items() if not o.group)
    assert untagged == ["nim-nemotron-parse"]  # no tier in the catalogue: left out until someone tags it
    assert all(g in routing.SIZES for o in c.offers.values() for g in routing.groups_of(o.group))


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


def test_a_priority_number_orders_a_group_before_cost_and_the_table_overrides_it():
    cat, reg = _catalogue(), _registry()
    cat.local["vl"]["priority"] = 20
    assert routing.group_members(cat, reg, "text", "small") == ["vl", "loc", "c", "b"]  # numbered first, then by cost
    config = {
        k: dict(size="small", capabilities=[], priority=p)
        for k, p in (("b", 10), ("c", None), ("loc", 30), ("vl", None))
    }
    # vl keeps the catalogue's 20; c has no number anywhere, so it goes last
    assert routing.group_members(cat, reg, "text", "small", config=config) == ["b", "vl", "loc", "c"]


def test_the_catalogue_numbers_every_model_of_a_group_differently():
    cat, reg = routing.Catalogue.load(), Registry.load()
    for role in ("chat", "text", "summarise", "write", "vision-language", "judge-text", "judge-vision", "ocr"):
        for size in routing.SIZES:
            members = routing.group_members(cat, reg, role, size, missing={})
            numbers = {o["key"]: o["priority"] for o in routing.options(cat, reg, role, missing={})}
            got = [numbers[k] for k in members]
            assert None not in got and len(set(got)) == len(got), (role, size, dict(zip(members, got)))


def test_a_group_lists_its_models_cheapest_first_local_then_subscription_then_api():
    cat, reg = _catalogue(), _registry()
    assert routing.group_members(cat, reg, "text", "small") == ["loc", "vl", "c", "b"]
    assert routing.group_members(cat, reg, "text", "large") == ["big"]


def test_a_group_only_holds_models_that_take_what_the_request_needs():
    cat, reg = _catalogue(), _registry()
    assert routing.group_members(cat, reg, "text", "small", {"tools"}) == ["b"]
    assert routing.group_members(cat, reg, "vision-language", "small", {"images"}) == ["vl", "c", "b"]
    assert routing.group_members(cat, reg, "text", "medium") == []


def test_a_model_can_be_in_several_groups():
    cat = _catalogue()
    cat.offers["claude-b"] = dataclasses.replace(cat.offers["claude-b"], group=routing.tag_of(["small", "small-fast"]))
    reg = _registry()
    assert cat.offers["claude-b"].group == "small,small-fast"
    assert routing.group_members(cat, reg, "text", "small-fast") == ["b"]
    assert "b" in routing.group_members(cat, reg, "text", "small")  # in both, at its priority
    assert "b" not in routing.group_members(cat, reg, "text", "large")
    assert routing.group_members(cat, reg, "text", "free-small-fast") == []  # b is not a free model
    assert routing.split_group("free-small-fast") == (True, "small-fast")
    assert "free-small-fast" in routing.GROUPS


def test_tags_read_and_write_lists_and_comma_separated_text():
    assert routing.groups_of("small, small-fast") == ("small", "small-fast")
    assert routing.groups_of(["large", "large"]) == ("large",)
    assert routing.groups_of("") == () and routing.groups_of(None) == ()
    assert routing.tag_of(("small", "small-fast")) == "small,small-fast"
    assert (
        routing.Catalogue.from_dict(
            dict(
                backends={"b": dict(kind="api")},
                offers={"o": dict(backend="b", model="m", roles=["text"], group=["small", "small-fast"])},
            )
        )
        .offers["o"]
        .group
        == "small,small-fast"
    )


def test_a_free_model_in_two_groups_is_in_both_free_groups():
    cat = _catalogue()
    cat.offers["claude-b"] = dataclasses.replace(cat.offers["claude-b"], group="small,small-fast", free=True)
    reg = _registry()
    assert "b" in routing.group_members(cat, reg, "text", "free-small")
    assert "b" in routing.group_members(cat, reg, "text", "free-small-fast")


def test_an_unknown_group_is_refused():
    with pytest.raises(ValueError, match="one of small, small-fast, medium, large"):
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
        assert (
            GROUP not in params and ALLOW_LARGE not in params
        )  # the scheduler's bookkeeping never reaches the runtime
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


def test_one_models_bad_request_goes_on_to_the_next_model_and_it_is_kept_as_a_refusal(grouped):
    grouped.failing["a"] = "HTTP 400: missing a thought_signature"
    j = grouped.submit("text", {}, "app", model="small")
    back = grouped.step()  # a refused it, maybe for a reason of its own: b gets it
    assert back["status"] == "queued" and back["model"] == "b"
    assert grouped.store.get(j["id"])["params"][GROUP]["tried"][0]["fault"] == "request"
    done = grouped.step()
    assert done["status"] == "done" and done["model"] == "b" and grouped.ran == ["a", "b"]


def test_the_same_refusal_from_three_different_models_fails_the_job_as_a_bad_request(grouped):
    for k in ("a", "b", "c"):
        grouped.failing[k] = "HTTP 400: the prompt is malformed"
    j = grouped.submit("text", {}, "app", model="small")
    assert [grouped.step()["status"] for _ in range(3)] == ["queued", "queued", "failed"]
    assert grouped.ran == ["a", "b", "c"] and len(grouped.store.get(j["id"])["params"][GROUP]["tried"]) == 2


def test_capacity_failures_do_not_count_towards_a_bad_request(grouped):
    grouped.failing["a"] = "HTTP 429: rate limit exceeded"
    grouped.failing["b"] = "HTTP 400: the prompt is malformed"
    j = grouped.submit("text", {}, "app", model="small")
    assert [grouped.step()["status"] for _ in range(3)] == ["queued", "queued", "done"]
    assert grouped.ran == ["a", "b", "c"] and j["id"]


def test_the_fault_of_a_failure_and_when_a_group_stops_trying():
    assert groups.fault(RunError("HTTP 500: backend_connection_lost")) == "capacity"
    assert groups.fault(RunError("HTTP 400: nope")) == "request"
    tried = [dict(model="a", error="x", fault="request"), dict(model="b", error="x", fault="capacity")]
    assert groups.next_model(RunError("HTTP 400: nope"), tried)
    assert not groups.next_model(RunError("HTTP 400: nope"), [*tried, dict(model="c", error="x", fault="request")])
    assert groups.next_model(
        RunError("HTTP 400: nope"), [dict(model="a", fault="request")] * 2
    )  # the same model twice is one model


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
    keys = group_resolver(routing.Catalogue.load(), lambda: reg, card_gb=11.0)
    assert keys("text", "small", set()) == ["haiku"]
    assert keys("text", "small", {"images"}) == ["haiku"]  # Haiku's offer takes pictures
    assert keys("text", "large", set()) == []  # no served model of that group for this role
    monkeypatch.setattr(runtimes, "available", lambda: {"claude-api": ["the key ANTHROPIC_API_KEY"]})
    assert (
        group_resolver(routing.Catalogue.load(), lambda: reg, card_gb=11.0)("text", "small", set()) == []
    )  # no key: not a candidate


def test_a_bulk_call_to_a_group_gives_every_job_the_same_fallback_and_no_batch_mark(grouped):
    ids = grouped.submit_many("text", [{"x": 1}, {"x": 2}], "app", model="small")
    rows = [grouped.store.get(i) for i in ids]
    assert [r["model"] for r in rows] == ["a", "a"]
    assert all(r["params"][GROUP]["next"] == ["b", "c"] and r["params"][GROUP]["group"] == "small" for r in rows)


# ---- large-class models: a reason with the request (Jonathan, 2026-12-07) ------------------------------------------------------------------


@pytest.fixture
def large(grouped):
    grouped.group_of = lambda key: "large" if key == "c" else ""
    return grouped


def test_a_large_model_refuses_a_request_with_no_reason(large):
    with pytest.raises(QueueError, match='allowLarge="<the reason>"'):
        large.submit("text", {}, "app", model="c")
    with pytest.raises(QueueError, match="allowLarge"):
        large.submit("text", {"allowLarge": "   "}, "app", model="c")
    assert large.store.queued() == []


def test_a_large_model_takes_a_request_with_a_reason_and_keeps_the_reason_with_the_job(large):
    j = large.submit("text", {"allowLarge": "hard OCR page"}, "app", model="c")
    assert j["params"][ALLOW_LARGE] == "hard OCR page"
    done = large.step()
    assert done["status"] == "done" and large.ran == ["c"]
    assert done["params"][ALLOW_LARGE] == "hard OCR page"  # kept for later validation


def test_a_large_group_refuses_a_request_with_no_reason_and_takes_one_with_it(large):
    large.groups = lambda role, group, need: ["c"] if group == "large" else []
    with pytest.raises(QueueError, match="allowLarge"):
        large.submit("text", {}, "app", model="large")
    assert large.submit("text", {"allowLarge": "a judge pass"}, "app", model="large")["model"] == "c"


def test_a_bulk_call_to_a_large_model_needs_a_reason_on_every_job(large):
    with pytest.raises(QueueError, match="allowLarge"):
        large.submit_many("text", [{"allowLarge": "one"}, {}], "app", model="c")
    ids = large.submit_many("text", [{"allowLarge": "one"}, {"allowLarge": "two"}], "app", model="c")
    assert [large.store.get(i)["params"][ALLOW_LARGE] for i in ids] == ["one", "two"]


def test_a_small_model_needs_no_reason(grouped):
    assert grouped.submit("text", {}, "app", model="a")["model"] == "a"


def test_the_catalogue_names_the_group_of_every_registry_model_and_a_variant_takes_its_base(grouped):
    cat = routing.Catalogue.load()
    reg = Registry.from_dict(
        dict(
            roles=dict(text=dict(model="haiku")),
            models=dict(
                haiku=dict(runtime="claude-api", roles=["text"], vram_gb=0, options=dict(model="claude-haiku-5-5")),
                opus=dict(runtime="claude-api", roles=["text"], vram_gb=0, options=dict(model="claude-opus-5-5")),
            ),
        )
    )
    groups_of = routing.model_groups(cat, reg)
    assert groups_of == {"haiku": "small,small-fast", "opus": "large"}
    assert groups_of.get("opus", "") == "large"  # the scheduler strips a variant key to its base before this lookup


def test_a_client_cannot_set_the_group_state_of_a_job(grouped):
    # the fallback state belongs to the service: a client naming it gets a plain job, not a fallback it chose
    j = grouped.submit("text", {"x": 1, GROUP: {"next": ["z"], "tried": [], "group": "small"}}, "app", model="a")
    assert GROUP not in grouped.store.get(j["id"])["params"]


@pytest.mark.parametrize("msg", ["Claude API 402: quota exceeded", "HTTP 413: too large"])
def test_every_4xx_but_429_is_a_bad_request_even_when_it_names_quota(msg):
    assert not groups.is_capacity(RunError(msg))


@pytest.mark.parametrize("msg", ["no ANTHROPIC_API_KEY: set it in the environment", "no key for the Gemini API"])
def test_a_missing_key_moves_on_to_the_next_model(msg):
    assert groups.is_capacity(RunError(msg))


def test_a_chat_with_a_picture_or_clip_needs_a_model_that_takes_it():
    chat = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]}
    audio = {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]}
    assert groups.needs("chat", chat) == {"images"}
    assert groups.needs("chat", audio) == {"audio"}
    assert groups.needs("chat", {"messages": [{"role": "user", "content": "plain"}]}) == set()


def test_a_model_name_with_a_status_like_number_is_not_a_status():
    # "llama-405b" names a model: a queued member that is no longer served moves on to the next one
    assert groups.is_capacity(RunError("model 'llama-405b' is no longer served"))
    assert not groups.is_capacity(RunError("HTTP 405: method not allowed"))


def test_the_paid_argon_api_model_is_large_so_it_needs_a_reason():
    # it once had no catalogue offer, hence no group, and the allowLarge gate never fired for it (2026-12-07)
    groups_of = routing.model_groups(routing.Catalogue.load(), Registry.load())
    assert groups_of["gemini-4-argon-api"] == "large"
    assert groups_of["claude-opus-5-5-api"] == "large"


def test_the_newer_gemini_api_models_have_their_size_groups():
    reg = Registry.load()
    groups_of = routing.model_groups(routing.Catalogue.load(), reg)
    assert [groups_of[f"gemini-{m}-api"] for m in ("3.6-flash", "4-hydrogen", "4-neon", "4-carbon")] == [
        "medium",
        "medium",
        "large",
        "large",
    ]
    keys = {m: reg.models[f"gemini-{m}-api"].options["keys"] for m in ("3.6-flash", "4-hydrogen", "4-neon", "4-carbon")}
    assert keys["3.6-flash"] == keys["4-hydrogen"] == ["gemini-free", "gemini"]
    assert keys["4-neon"] == keys["4-carbon"] == ["gemini"]


def test_every_registry_model_has_a_size_group():
    # an untagged model is refused at submit, so a model added to models.toml without a catalogue.toml tag fails here first
    reg = Registry.load()
    groups_of = routing.model_groups(routing.Catalogue.load(), reg)
    assert (
        sorted(k for k in reg.models if "~" not in k and reg.models[k].runtime != "recorded" and k not in groups_of)
        == []
    )  # a recording serves nothing


@pytest.mark.parametrize(
    ("size", "model"),
    [("small", "parakeet-tdt-0-6b-v3"), ("medium", "cohere-transcribe-2")],
)
def test_transcribe_offers_one_local_model_a_size(size, model):
    """Audio stays on this machine: no cloud model is in a transcribe group to fall back to."""
    keys = routing.group_members(routing.Catalogue.load(), Registry.load(), "transcribe", size, {"audio"}, card_gb=11.0)
    assert keys == [model]


def test_equal_priorities_take_turns_and_the_others_are_the_fallback():
    cat, reg = _catalogue(), _registry()
    config = {
        k: dict(size="small", capabilities=[], priority=p) for k, p in (("b", 10), ("c", 10), ("loc", 10), ("vl", 20))
    }
    runs = [routing.group_members(cat, reg, "text", "small", config=config, turn=t) for t in range(4)]
    firsts = [r[0] for r in runs]
    tied = routing.group_members(cat, reg, "text", "small", config=config)[:3]
    assert firsts[:3] == tied and firsts[3] == tied[0]  # each takes its turn, then it starts over
    assert all(r[3] == "vl" and set(r[:3]) == set(tied) for r in runs)  # a lower priority never jumps the queue
    # no priority number: the cost order stands, whatever the turn
    plain = {k: dict(size="small", capabilities=[], priority=None) for k in ("b", "c", "loc", "vl")}
    assert len({tuple(routing.group_members(cat, reg, "text", "small", config=plain, turn=t)) for t in range(4)}) == 1


def test_a_busy_model_among_equals_goes_after_the_idle_ones():
    cat, reg = _catalogue(), _registry()
    config = {k: dict(size="small", capabilities=[], priority=10) for k in ("b", "c", "loc", "vl")}
    # c is at its limit (1.0 of its `parallel`), b half way: equal priorities are ordered by load, then by turn
    for t in range(4):
        got = routing.group_members(cat, reg, "text", "small", config=config, turn=t, load={"c": 1.0, "b": 0.5})
        assert got[-2:] == ["b", "c"] and set(got[:2]) == {"loc", "vl"}


def test_load_of_counts_open_jobs_against_each_models_own_limit(grouped, monkeypatch):
    m = grouped.registry.models["a"]
    caps = dict(a=4, b=1)  # a takes four at once, b one: two jobs on a are a lighter load than one on b
    monkeypatch.setattr(
        type(m),
        "options",
        property(lambda self: dict(parallel=caps[self.key]) if self.key in caps else {}),
        raising=False,
    )
    grouped.submit("text", dict(prompt="x"), "t", model="a")
    grouped.submit("text", dict(prompt="x"), "t", model="a")
    grouped.submit("text", dict(prompt="x"), "t", model="b")
    load = grouped.load_of()
    assert load["a"] == pytest.approx(0.5) and load["b"] == pytest.approx(1.0) and "c" not in load


def test_load_counts_the_vendors_requests_a_minute_too(grouped, monkeypatch):
    from stratamodels.runtimes import cloud

    m = grouped.registry.models["a"]
    monkeypatch.setattr(
        type(m),
        "options",
        property(
            lambda self: (
                dict(model="v", limits=[dict(calls=10, per="minute"), dict(calls=1000, per="day")])
                if self.key == "a"
                else {}
            )
        ),
        raising=False,
    )
    monkeypatch.setattr(
        cloud,
        "used",
        lambda key, seconds=60.0: (8 if seconds == 60 else 900) if key == cloud.gate_key(m.runtime, "v") else 0,
    )
    assert grouped.load_of()["a"] == pytest.approx(0.9)  # the day is the nearer limit


def test_a_bulk_call_to_a_group_takes_the_turns_one_job_at_a_time(grouped):
    turns = iter([["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]])
    grouped.groups = lambda role, group, need: next(turns)
    ids = grouped.submit_many("text", [dict(prompt=str(i)) for i in range(4)], "t", model="small")
    rows = [grouped.store.get(i) for i in ids]
    assert [r["model"] for r in rows] == ["a", "b", "c", "a"]  # the orders go round, as separate requests would
    assert [r["params"][GROUP]["next"] for r in rows[:3]] == [["b", "c"], ["c", "a"], ["a", "b"]]


def test_the_free_groups_pick_free_models_by_capability():
    cat, reg = routing.Catalogue.load(), Registry.load()
    assert routing.split_group("free") == (True, None) and routing.split_group("free-medium") == (True, "medium")
    assert routing.split_group("small") == (False, "small")
    opts = {o["key"]: o for o in routing.options(cat, reg, "text", missing={})}
    free = routing.group_members(cat, reg, "text", "free", missing={})
    assert free and all(opts[k]["free"] for k in free)
    assert (
        "iceman-contributor-free-opencode-api" in free and "glm-5.3-opencode-go" not in free
    )  # a plan model is not free
    for size in routing.SIZES:  # free-<size> is the free models of that size
        assert set(routing.group_members(cat, reg, "text", f"free-{size}", missing={})) == {
            k for k in free if opts[k]["group"] == size
        }
    pics = routing.group_members(cat, reg, "vision-language", "free", needs=("images",), missing={})
    vl = {o["key"]: o for o in routing.options(cat, reg, "vision-language", missing={})}
    assert all("images" in vl[k]["capabilities"] and vl[k]["free"] for k in pics)
    with pytest.raises(ValueError, match="free-large"):
        routing.group_members(cat, reg, "text", "free-huge", missing={})


def test_a_large_group_with_no_reason_tries_a_free_model_before_refusing(large):
    large.group_of = lambda key: "large" if key == "c" else "small"
    large.groups = lambda role, group, need: {"large": ["c"], "free": ["a", "b"]}.get(group, [])
    j = large.submit("text", {}, "app", model="large")
    assert j["model"] == "a" and j["params"][GROUP]["next"] == ["b"] and j["params"][GROUP]["group"] == "free"
    assert (
        large.submit("text", {"allowLarge": "a judge pass"}, "app", model="large")["model"] == "c"
    )  # a reason keeps the large group
    ids = large.submit_many(
        "text", [{"allowLarge": "one"}, {}], "app", model="large"
    )  # one job without a reason: the call goes free
    assert [large.store.get(i)["model"] for i in ids] == ["a", "a"]
    large.groups = lambda role, group, need: {"large": ["c"]}.get(
        group, []
    )  # no free model can serve it: the refusal stands
    with pytest.raises(QueueError, match="allowLarge"):
        large.submit("text", {}, "app", model="large")


def test_avoiding_a_free_model_does_not_leave_only_one_that_needs_a_reason(large):
    """`large:-a` with no reason: b would be next but it needs one, so the avoided free model runs it rather than a refusal."""
    large.groups = lambda role, group, need: ["a", "b"] if group == "large" else []
    large.group_of, large.free_of = (lambda key: "large"), (lambda key: key == "a")
    j = large.submit("text", {}, "app", model="large:-a")
    assert j["model"] == "a" and j["params"][GROUP]["next"] == ["b"]
    ids = large.submit_many("text", [{"allowLarge": "one"}, {}], "app", model="large:-a")
    assert [large.store.get(i)["model"] for i in ids] == ["a", "a"]
    assert large.submit("text", {"allowLarge": "a second read"}, "app", model="large:-a")["model"] == "b"
    large.free_of = lambda key: False  # nothing allowed without a reason: refused, as before
    with pytest.raises(QueueError, match="allowLarge"):
        large.submit("text", {}, "app", model="large:-a")


def test_a_free_model_is_exempt_from_allow_large_and_a_named_large_model_still_refuses(large):
    large.free_of = lambda key: key == "c"
    assert large.submit("text", {}, "app", model="c")["model"] == "c"
    large.free_of = lambda key: False
    with pytest.raises(QueueError, match="allowLarge"):
        large.submit("text", {}, "app", model="c")


def test_the_catalogue_marks_a_free_model_from_its_offer():
    cat, reg = routing.Catalogue.load(), Registry.load()
    assert routing.model_free(cat, reg.models["iceman-contributor-free-opencode-api"])
    assert not routing.model_free(cat, reg.models["glm-5.3-opencode-go"])


def test_a_model_with_a_zero_price_today_is_free_until_the_price_starts(monkeypatch):
    from types import SimpleNamespace

    promo = [
        dict(**{"from": "2026-01-01"}, input=0.0, output=0.0),
        dict(**{"from": "2026-12-14"}, input=0.1, output=0.5),
    ]
    m = SimpleNamespace(options=dict(price=promo))
    monkeypatch.setattr(spend, "clock", lambda: 1797000000.0)  # 2026-12-11
    assert routing.zero_priced(m)
    monkeypatch.setattr(spend, "clock", lambda: 1797400000.0)  # 2026-12-16
    assert not routing.zero_priced(m)
    assert not routing.zero_priced(SimpleNamespace(options={})) and routing.zero_priced(
        SimpleNamespace(options=dict(price=dict(input=0.0, output=0.0)))
    )
    cat, reg = routing.Catalogue.load(), Registry.load()
    monkeypatch.setattr(spend, "clock", lambda: 1797000000.0)
    assert routing.model_free(cat, reg.models["muse-ember-1.1-api"])  # free to 2026-12-15
    monkeypatch.setattr(spend, "clock", lambda: 1797400000.0)
    assert not routing.model_free(cat, reg.models["muse-ember-1.1-api"])  # priced from 2026-12-16
    assert routing.model_free(
        cat, reg.models["subq-savant-1.4-api"]
    )  # SubQ: free for a limited time, no end date (2026-12-16)
    assert not routing.model_free(
        cat, reg.models["muse-ember-1.1-free-opencode-api"]
    )  # OpenCode's Ember: free to 2026-12-15, no longer tagged free


def test_a_size_group_tries_its_free_models_first_whatever_their_priority():
    cat, reg = routing.Catalogue.load(), Registry.load()
    opts = {o["key"]: o for o in routing.options(cat, reg, "text", missing={})}
    for size in routing.SIZES:
        members = routing.group_members(cat, reg, "text", size, missing={})
        flags = [bool(opts[k]["free"]) for k in members]
        assert flags == sorted(flags, reverse=True), (size, members)  # every free model before any other
    assert any(opts[k]["free"] for k in routing.group_members(cat, reg, "text", "medium", missing={}))


def test_a_large_group_whose_first_model_is_free_needs_no_reason(large):
    large.groups = lambda role, group, need: {"large": ["c"], "free": ["a"]}.get(group, [])
    large.free_of = lambda key: key == "c"
    assert large.submit("text", {}, "app", model="large")["model"] == "c"


# ---- the group queue: a waiting group job moves to the first model with room ---------------------------------------------------------------


@pytest.fixture
def waiting_group(grouped, monkeypatch):
    """The grouped scheduler with fake as a hosted API (wait lane), every model taking one call at a time."""
    monkeypatch.setattr(fake, "waits", lambda options: True, raising=False)
    for m in grouped.registry.models.values():
        m.options["parallel"] = 1
    return grouped


def test_a_job_behind_a_full_model_moves_to_the_next_model_with_room(waiting_group):
    s = waiting_group
    j = s.submit("text", {}, "app", model="small")
    assert j["model"] == "a"
    s.waiters["a"] = 1  # a's one call is under way
    picked = s._pick_cpu(s.store.queued())
    assert picked["id"] == j["id"] and picked["model"] == "b"
    row = s.store.get(j["id"])
    assert row["model"] == "b" and row["params"][GROUP]["next"] == ["c", "a"]  # a stays as a fallback, at the end
    assert any("group queue" in e["text"] for e in s.events)


def test_moving_a_group_job_from_the_light_queue_scan_keeps_its_whole_params(waiting_group):
    """The dispatcher reads the queue with only the scheduling keys (store.queued(light=True)); the move must not store that thin row."""
    s = waiting_group
    j = s.submit("text", {"prompt": "p" * 3000, "max_tokens": 7, "images": ["/x.png"]}, "app", model="small")
    s.waiters["a"] = 1
    light = s.store.queued(light=True)
    assert "prompt" not in light[0]["params"]
    picked = s._pick_cpu(light)
    assert picked["model"] == "b"
    p = s.store.get(j["id"])["params"]
    assert p["prompt"] == "p" * 3000 and p["max_tokens"] == 7 and p["images"] == ["/x.png"] and GROUP in p


def test_a_group_job_that_moves_keeps_the_model_it_avoids_last(waiting_group):
    s = waiting_group
    j = s.submit("text", {}, "app", model="small:-a")
    (many,) = s.submit_many("text", [{}], "app", model="small:-a")
    s.waiters["b"] = 1
    s._pick_cpu(s.store.queued())
    row = s.store.get(j["id"])
    assert row["model"] == "c" and row["params"][GROUP]["next"] == ["b", "a"]  # b, just left, still comes before a
    assert s.store.get(many)["params"][GROUP]["avoid"] == "-a"
    moved = s._next_in_group(row, RuntimeError("HTTP 503: overloaded"))
    assert moved["model"] == "b" and moved["params"][GROUP]["avoid"] == "-a"


def test_each_free_slot_takes_one_job_not_the_whole_backlog(waiting_group):
    s = waiting_group
    ids = [s.submit("text", {}, "app", model="small")["id"] for _ in range(3)]
    s.waiters["a"] = 1
    s._pick_cpu(s.store.queued())
    on = sorted(s.store.get(i)["model"] for i in ids)
    assert on == ["a", "b", "c"]  # one each: a stays full, b and c each get one of the waiting jobs


def test_a_job_stays_when_its_model_has_room_or_no_other_model_does(waiting_group):
    s = waiting_group
    j = s.submit("text", {}, "app", model="small")
    assert s._pick_cpu(s.store.queued())["model"] == "a"  # room on a: nothing moves
    s.waiters.update(a=1, b=1, c=1)
    assert s._pick_cpu(s.store.queued()) is None and s.store.get(j["id"])["model"] == "a"  # everything full: it waits
    named = s.submit("text", {}, "app", model="a")  # a job that named its model never moves
    assert GROUP not in named["params"] and s._rebalance(named, collections.Counter()) is None


def test_a_model_whose_rate_window_is_used_up_counts_as_full(waiting_group, monkeypatch):
    s = waiting_group
    j = s.submit("text", {}, "app", model="small")
    monkeypatch.setattr(s, "_rate_full", lambda key: key == "a")
    assert s._pick_cpu(s.store.queued())["model"] == "b" and s.store.get(j["id"])["model"] == "b"


# ---- the free group is for throughput: equal models, ordered by room, then speed and reliability --------------------------------------------


def test_the_free_group_puts_models_with_room_first_and_the_fastest_most_reliable_of_them_first():
    cat, reg = routing.Catalogue.load(), Registry.load()
    plain = routing.group_members(cat, reg, "text", "free", missing={})
    assert len(plain) >= 3
    a, b, c = plain[:3]
    health = {
        a: dict(n=40, failed=0, median_s=9.0),
        b: dict(n=40, failed=0, median_s=2.0),
        c: dict(n=40, failed=30, median_s=3.0),
    }
    ordered = routing.group_members(cat, reg, "text", "free", missing={}, health=health)
    assert (
        ordered.index(b) < ordered.index(a) < ordered.index(c)
    )  # b fast and reliable, a slow, c fast but failing three in four
    full = routing.group_members(cat, reg, "text", "free", missing={}, health=health, load={b: 1.0, a: 0.4})
    assert full.index(a) < full.index(b) and full.index(c) < full.index(
        b
    )  # b has no room: it goes after those that have
    jammed = routing.group_members(cat, reg, "text", "free", missing={}, load={k: 1.0 + i for i, k in enumerate(plain)})
    assert jammed == plain  # all full: the least loaded first


def test_health_score_prefers_fast_and_reliable_and_gives_a_new_model_a_neutral_start():
    fast, slow = dict(n=20, failed=0, median_s=1.0), dict(n=20, failed=0, median_s=8.0)
    assert routing.health_score(fast) > routing.health_score(slow)
    flaky = dict(n=20, failed=15, median_s=1.0)
    assert routing.health_score(flaky) < routing.health_score(fast)
    assert routing.health_score(None, 5.0) == routing.health_score(
        dict(n=0, failed=0, median_s=None), 5.0
    )  # no calls: the typical speed
    assert routing.health_score(dict(n=1, failed=1, median_s=None), 5.0) < routing.health_score(None, 5.0)


def test_a_free_group_job_gives_up_at_a_429_instead_of_trying_again(grouped, monkeypatch):
    from stratamodels.runtimes import cloud

    seen = []

    def run(handle, params):
        seen.append((handle["model"], cloud.FAST.get(), cloud.tries(3)))
        return dict(model=handle["model"])

    monkeypatch.setattr(fake, "run", run)
    grouped.groups = lambda role, group, need: ["a", "b"] if group == "free" else []
    grouped.submit("text", {}, "app", model="free")
    grouped.submit("text", {}, "app", model="a")
    grouped.step()
    grouped.step()
    assert seen == [
        ("a", True, 1),
        ("a", False, 3),
    ]  # a job for the free group makes one call; a job for a model keeps its retries
    assert cloud.FAST.get() is False


def test_the_recent_health_reader_reads_the_ledger_and_keeps_the_last_reading_on_a_failure():
    from stratamodels.server.app import recent_health

    now = [1000.0]
    calls = []

    class Store:
        def call_health(self, since, recent_since=None):
            calls.append(since)
            if len(calls) == 3:
                raise RuntimeError("db busy")
            return {"m": dict(n=len(calls), failed=0, median_s=1.0)}

    read = recent_health(Store(), clock=lambda: now[0])
    assert read()["m"]["n"] == 1 and read()["m"]["n"] == 1 and len(calls) == 1  # cached
    now[0] += 20
    assert read()["m"]["n"] == 2
    now[0] += 20
    assert read()["m"]["n"] == 2  # the failed read keeps the last one


def test_the_free_slot_goes_to_the_highest_priority_job_not_the_oldest(waiting_group):
    s = waiting_group
    low = s.submit("text", {}, "app", priority="low", model="small")  # older, low priority
    high = s.submit("text", {}, "app", priority="high", model="small")
    s.waiters.update(a=1, c=1)  # a and c are full: b has the only free slot
    picked = s._pick_cpu(s.store.queued())
    assert picked["id"] == high["id"] and s.store.get(high["id"])["model"] == "b"
    assert s.store.get(low["id"])["model"] == "a"  # the low priority job waits on a


def test_a_rate_window_is_seeded_from_the_ledger_before_it_is_read(waiting_group, monkeypatch):
    s = waiting_group
    seeded = []
    monkeypatch.setattr(s, "_seed_gate", lambda key, m, limits: seeded.append(key) or "gate")
    s.registry.models["a"].options.update(model="x", limits=[dict(calls=1, per="minute")])
    from stratamodels.runtimes import cloud

    monkeypatch.setattr(cloud, "share", lambda gate, limits: 1.0)
    assert s._rate_full("a") and seeded == ["a"]


def test_the_group_queue_skips_models_it_cannot_use_and_reads_limits_it_cannot_parse_as_not_full(
    waiting_group, monkeypatch
):
    s = waiting_group
    j = s.submit("text", {}, "app", model="small")
    s.waiters["a"] = 1
    s.registry.models["b"].options["limits"] = [
        dict(calls=0, per="minute")
    ]  # unreadable: not a reason to refuse the model
    s.registry.models["b"].options["model"] = "x"
    assert s._rate_full("b") is False and s._rate_full("nope") is False
    monkeypatch.setattr(type(s.registry.models["c"]), "served", property(lambda self: self.key != "b"), raising=False)
    s._pick_cpu(s.store.queued())
    assert s.store.get(j["id"])["model"] in {"b", "c"}


def test_a_gate_is_seeded_from_the_ledger_of_the_models_provider(waiting_group, monkeypatch):
    from stratamodels.runtimes import cloud

    s = waiting_group
    m = s.registry.models["a"]
    m.options.update(model="x", limits=[dict(calls=5, per="minute")])
    seeded = []
    monkeypatch.setattr(cloud, "seed", lambda gate, limits, fetch: seeded.append((gate, limits)))
    monkeypatch.setattr(fake, "PROVIDER", "nim", raising=False)
    assert s._seed_gate("a", m, cloud.limits_of(m.options)) == cloud.gate_key("fake", "x") and seeded


def test_the_group_queue_leaves_a_job_alone_when_the_row_vanished_and_survives_unreadable_registry_entries(
    waiting_group, monkeypatch
):
    s = waiting_group
    j = s.submit("text", {}, "app", model="small")
    s.waiters["a"] = 1
    monkeypatch.setattr(s.store, "update", lambda *a, **k: None)  # withdrawn between the read and the move
    assert s._rebalance(s.store.get(j["id"]), collections.Counter()) is None
    monkeypatch.undo()
    # a model whose limits cannot be read does not stop the load figures; one whose runtime is unknown seeds nothing
    s.registry.models["c"].options.update(model="y", limits=[dict(calls="many", per="minute")])
    s.registry.models["b"].options.update(model="x")
    assert isinstance(s.load_of(), dict)
    m = s.registry.models["b"]
    monkeypatch.setattr("stratamodels.scheduler.runtimes.get", lambda name: (_ for _ in ()).throw(KeyError(name)))
    assert s._seed_gate("b", m, [(5, 60.0)]) == "fake:x"


# ---- a preferred model ---------------------------------------------------------------------------------------------------------------------


def test_a_group_name_followed_by_a_model_is_that_group_preferring_it():
    assert groups.split_preference("free:muse-ember-1.1-api") == ("free", "muse-ember-1.1-api")
    assert groups.split_preference("small:a") == ("small", "a")
    assert groups.split_preference("small") == ("small", None)
    assert groups.split_preference("a:b") == ("a:b", None)  # not a group: left for the registry to refuse or serve
    assert groups.split_preference("small:") == ("small:", None)
    assert groups.split_preference("small:a", registered={"small:a"}) == ("small:a", None)  # a registered name wins
    assert groups.split_preference(None) == (None, None)


def test_a_preferred_model_goes_first_only_if_the_group_has_it():
    assert groups.order(["a", "b", "c"], "c") == ["c", "a", "b"]
    assert groups.order(["a", "b", "c"], "z") == ["a", "b", "c"]
    assert groups.order(["a", "b", "c"], None) == ["a", "b", "c"]


def test_a_job_preferring_a_model_runs_there_first_and_falls_back_in_the_groups_order(grouped):
    j = grouped.submit("text", {}, "app", model="small:c")
    assert j["model"] == "c" and j["params"][GROUP]["next"] == ["a", "b"]
    assert grouped.submit("text", {}, "app", model="small:zzz")["model"] == "a"  # no longer in the group: not preferred
    grouped.failing["c"] = "HTTP 503: overloaded"
    done = grouped.step()  # c is out of capacity: the group's own order takes over
    assert done["status"] == "queued" and done["model"] == "a"


def test_a_minus_names_the_models_a_group_tries_last():
    assert groups.split_preference("small:-a") == ("small", "-a")
    assert groups.split_preference("small:-a,b") == ("small", "-a,b")
    assert groups.split_preference("small:-") == ("small:-", None)  # names nothing: left for the registry to refuse
    assert groups.order(["a", "b", "c"], "-a") == ["b", "c", "a"]
    assert groups.order(["a", "b", "c"], "-b, a,b") == ["c", "b", "a"]  # a repeated name keeps its first place
    assert groups.order(["a", "b", "c"], "-z") == ["a", "b", "c"]
    assert groups.order(["a"], "-a") == ["a"]  # a preference only: nothing else to run on


def test_a_job_avoiding_a_model_runs_on_another_and_keeps_the_avoided_one_as_the_last_resort(grouped):
    j = grouped.submit("text", {}, "app", model="small:-a")
    assert j["model"] == "b" and j["params"][GROUP] == {
        "next": ["c", "a"],
        "tried": [],
        "group": "small",
        "avoid": "-a",
    }
    grouped.failing.update(b="HTTP 503: overloaded", c="HTTP 503: overloaded")
    done = [grouped.step() for _ in range(3)][-1]
    assert done["status"] == "done" and done["model"] == "a"


def test_a_bulk_call_avoiding_a_model_puts_it_last_in_every_order(grouped):
    ids = grouped.submit_many("text", [{}, {}, {}], "app", model="small:-a")
    assert [grouped.store.get(i)["params"][GROUP]["next"][-1] for i in ids] == ["a", "a", "a"]


def test_a_bulk_call_preferring_a_model_puts_it_first_in_every_order(grouped):
    ids = grouped.submit_many("text", [{}, {}], "app", model="small:b")
    first = [grouped.store.get(i)["model"] for i in ids]
    assert first == ["b", "b"]


def test_a_bulk_call_with_an_upsample_step_still_passes_the_preference_to_each_job(grouped, monkeypatch):
    grouped.registry.models["b"].options["upsample"] = {}  # the one-job-at-a-time branch
    asked = []
    real = grouped.submit

    def spy(role, params, app, priority, model, options, **kw):
        asked.append(model)
        return real(role, params, app, priority, model, options, **kw)

    monkeypatch.setattr(grouped, "submit", spy)
    grouped.submit_many("text", [{}, {}], "app", model="small:b")
    assert asked == ["small:b", "small:b"]


def test_a_model_the_provider_no_longer_serves_counts_as_no_capacity():
    assert groups.is_capacity(RunError("NVIDIA NIM 410: Gone"))
    assert groups.is_capacity(RunError("HTTP 410: the model is gone"))
    assert not groups.is_capacity(RunError("HTTP 4100: no"))


def test_the_free_chat_pool_names_every_model_that_calls_tools():
    """The OpenRouter, NIM and OpenCode models added 2026-12-12 are registered models that hold `chat`, match an offer (so routing sees them
    as callable, not "not registered") and are offered with the `tools` capability."""
    cat, reg = routing.Catalogue.load(), Registry.load()
    opts = {o["key"]: o for o in routing.options(cat, reg, "chat", missing={})}
    keys = [
        "openrouter-gemma-4-31b-api",
        "openrouter-gemma-4-26b-a4b-api",
        "openrouter-flint-v1.1-api",
        "nim-nemotron-3-ultra",
        "nim-mistral-large-4",
        "nim-nemotron-3.5-super-vl",
        "iceman-contributor-free-opencode-api",
        "muse-ember-1.1-free-opencode-api",
        "subq-savant-1.4-free-opencode-api",
        "beam-contributor-opencode-api",
    ]
    for key in keys:
        assert key in opts, key
        assert opts[key]["registered"], key
        assert "tools" in (opts[key].get("capabilities") or ()), key


def test_a_model_that_has_just_failed_every_call_is_tried_after_all_the_others():
    ok = dict(n=100, failed=1, median_s=5.0, recent_n=10, recent_streak=0)
    dead = dict(n=100, failed=50, median_s=1.0, recent_n=6, recent_streak=6)  # fast, but its quota is gone
    mixed = dict(
        n=100, failed=50, median_s=1.0, recent_n=5, recent_streak=3
    )  # answered twice, then three failures in a row: broken too
    healed = dict(n=100, failed=50, median_s=1.0, recent_n=5, recent_streak=0)  # failed, then answered: not broken
    probing = dict(n=100, failed=50, median_s=1.0, recent_n=2, recent_streak=2)  # too few failures in a row to say
    assert routing.broken(dead) and routing.broken(mixed)
    assert not any(routing.broken(h) for h in (ok, healed, probing, None))
    health = {"ok": ok, "dead": dead, "full": ok}
    order = sorted(["dead", "ok", "full"], key=lambda k: routing.free_order(k, {"full": 2.0}, health))
    assert order == ["ok", "full", "dead"]  # even a full model comes before a broken one


def test_a_model_given_bigger_requests_is_not_ranked_slower_for_them():
    """Seconds are scored per token-equivalent (output plus input / 50) at the typical call size, so the same speed on bigger requests ties."""
    small = dict(n=50, failed=0, median_s=4.0, s_per_kw=40.0, median_weight=100.0)  # 4 s for a 100-token call
    big = dict(
        n=50, failed=0, median_s=20.0, s_per_kw=40.0, median_weight=500.0
    )  # 20 s for a 500-token call: the same speed
    slow = dict(
        n=50, failed=0, median_s=4.0, s_per_kw=80.0, median_weight=50.0
    )  # 4 s for a smaller call: twice as slow
    health = {"small": small, "big": big, "slow": slow}
    assert routing.typical_weight(health) == 100.0
    assert routing.speed_s(small, 100.0) == routing.speed_s(big, 100.0) == 4.0
    order = sorted(health, key=lambda k: routing.free_order(k, {}, health))
    assert order[-1] == "slow" and set(order[:2]) == {"small", "big"}
    assert routing.free_order("small", {}, health) == routing.free_order("big", {}, health)  # equal, not 5x apart
    assert routing.speed_s(dict(median_s=7.0), 100.0) == 7.0  # no token data: the median seconds as before
