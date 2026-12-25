"""Which models are kept loaded (stratamodels.keepready) and how the scheduler loads them when it has nothing to do."""

import pytest

from stratamodels import keepready
from stratamodels import scheduler as scheduling
from stratamodels.runtimes import fake

HOUR = 3600.0


class Model:
    def __init__(self, vram_gb):
        self.vram_gb = vram_gb


def _rows(key, hours_ago, now, waited=False):
    return [(key, int((now - h * HOUR) // HOUR), waited) for h in hours_ago]


def test_ranking_weighs_how_often_how_lately_who_waited_and_size():
    now = 1_000_000.0
    models = {k: Model(2.0) for k in ("often", "lately", "old", "waited", "once")} | {"big": Model(8.0)}
    used = (
        _rows("often", [1, 2, 3, 4, 5, 6], now)
        + _rows("lately", [1, 2, 3], now)
        + _rows("old", [120, 121, 122], now)
        + _rows("waited", [1, 2, 3], now, waited=True)
        + _rows("big", [1, 2, 3, 4, 5, 6], now)
        + _rows("once", [1], now, waited=True)
        + _rows("gone", [1, 2, 3], now)
    )
    assert keepready.rank(used, now, models.get) == ["waited", "often", "lately", "big", "old"]


def test_packing_takes_the_best_that_fit():
    sizes = dict(a=4, b=6, c=2, d=1)
    assert keepready.pack(["a", "b", "c", "d"], sizes.get, 7) == ["a", "c", "d"]


@pytest.fixture
def keeping(scheduler, clock):
    """The fake scheduler keeping 4 GB ready, after `small` (role echo) was asked for in three hours."""
    scheduler.keep_ready_gb = 4.0
    for _ in range(3):
        scheduler.submit("echo", {}, "a")
        scheduler.step()
        clock.t += HOUR
    return scheduler


def test_a_popular_model_is_loaded_back_when_nothing_is_queued(keeping):
    keeping._unload("small", "test")
    keeping.step()
    assert keeping.kept == ["small"]
    assert list(keeping.resident) == ["small"]
    assert len(fake.LOADED) == 1
    assert keeping.step() is None


def test_it_is_not_unloaded_for_being_idle_and_is_evicted_last(keeping, clock):
    keeping.step()
    keeping.idle_unload_s = 60.0
    keeping.submit("other", {}, "b")
    keeping.step()
    clock.t += 120
    keeping._unload_idle()
    assert list(keeping.resident) == ["small"]
    keeping.submit("other", {}, "b")
    keeping.step()
    keeping._make_room(keeping.free_mb(keeping._state()) + 1)  # one model has to go; `small` is the older
    assert list(keeping.resident) == ["small"]


def test_it_takes_another_models_place_only_after_a_quiet_spell(keeping, clock):
    keeping._unload("small", "test")
    keeping.probe.other_mb = 12288 - 1024 - 2048 - 100  # room for one 2 GB model, not two
    keeping.submit("other", {}, "b")
    keeping.step()
    keeping.step()
    assert list(keeping.resident) == ["other"]  # no free room, and not quiet for long yet
    clock.t += scheduling.QUIET_S
    keeping.step()
    assert list(keeping.resident) == ["small"]
    assert any("small is wanted more often" in e["text"] for e in keeping.events)


def test_nothing_is_loaded_beside_a_lease_or_after_being_unloaded_by_hand(keeping):
    keeping._unload("small", "test")
    lease = keeping.lease("x", vram_gb=1)
    keeping.step()
    assert keeping.step() is None
    assert not keeping.resident
    keeping.release(lease["id"])
    keeping.step()
    assert list(keeping.resident) == ["small"]
    keeping.request("unload", "small")
    keeping.step()
    assert not keeping.resident


def test_a_model_that_will_not_load_is_left_for_a_while(keeping, clock, monkeypatch):
    keeping._unload("small", "test")
    tried = []

    def broken(model, models_dir):
        tried.append(model.key)
        raise RuntimeError("no file")

    monkeypatch.setattr(fake, "load", broken)
    keeping.step()
    keeping.step()
    assert tried == ["small"]
    clock.t += scheduling.RETRY_LOAD_S + 1
    keeping.step()
    assert tried == ["small", "small"]
