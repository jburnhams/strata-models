"""The Model config table (stratamodels.modelconfig): seeded from the catalogue, edited on the page, read by routing's groups and by the
scheduler on every call; the API refuses a size or capability the table does not take."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from stratamodels import modelconfig, routing
from stratamodels.db.models import ModelRole, ModelRow, RoleRow
from stratamodels.registry import Registry
from stratamodels.store import memory_store


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def _db(clock=Clock()):
    """A migrated store with two models: haiku (the Claude API, which the catalogue tags small with tools) and loc (a local model, with no
    catalogue tag), both serving the text role."""
    store = memory_store(clock)
    _add_models(store, [("haiku", "claude-api", 0.0, dict(model="claude-haiku-5-5")), ("loc", "fake", 2.0, {})])
    return store


def _add_models(store, models):
    """Rows for models and the text role. Flushed in steps: the foreign keys need each parent in the table first, and no relationship orders
    the unit of work."""
    with Session(store.engine) as s:
        for key, runtime, vram, opts in models:
            s.add(ModelRow(key=key, runtime=runtime, name=key, vram_gb=vram, updated_at=0.0, options=opts))
        s.flush()
        s.add(RoleRow(key="text", model=models[0][0], updated_at=0.0))
        s.flush()
        for i, (key, *_rest) in enumerate(models):
            s.add(ModelRole(model=key, role="text", position=i))
        s.commit()


def _catalogue():
    return routing.Catalogue.load()


def test_the_seed_takes_the_catalogue_tags_and_then_follows_them_until_an_edit():
    store = _db()
    reg = Registry.from_db(store.engine)
    assert modelconfig.seed(store.engine, _catalogue(), reg) == 2  # both models get a row; loc's is untagged
    rows = modelconfig.rows(store.engine)
    assert rows["haiku"] == dict(
        size="small,small-fast", capabilities=["images", "tools"], priority=170, edited=False
    )  # the offer takes pictures too
    assert rows["loc"] == dict(size="", capabilities=[], priority=None, edited=False)
    assert modelconfig.seed(store.engine, _catalogue(), reg) == 0  # nothing changed: nothing written


def test_an_edited_row_is_kept_over_the_catalogue():
    store = _db()
    reg = Registry.from_db(store.engine)
    modelconfig.seed(store.engine, _catalogue(), reg)
    modelconfig.save(store.engine, "haiku", "medium", ["tools", "images"])
    assert modelconfig.seed(store.engine, _catalogue(), reg) == 0
    assert modelconfig.rows(store.engine)["haiku"] == dict(
        size="medium", capabilities=["images", "tools"], priority=None, edited=True
    )
    modelconfig.save(store.engine, "haiku", "medium", [], priority=5)
    assert modelconfig.seed(store.engine, _catalogue(), reg) == 0
    assert modelconfig.load(store.engine)["haiku"]["priority"] == 5


def test_a_size_or_capability_the_table_does_not_take_is_refused():
    store = _db()
    with pytest.raises(modelconfig.ConfigError, match="a group is one of"):
        modelconfig.save(store.engine, "haiku", "tiny", [])
    with pytest.raises(modelconfig.ConfigError, match="capabilities are"):
        modelconfig.save(store.engine, "haiku", "small", ["telepathy"])
    for bad in (0, 10000):
        with pytest.raises(modelconfig.ConfigError, match="priority is between"):
            modelconfig.save(store.engine, "haiku", "small", [], priority=bad)
    with pytest.raises(LookupError, match="no model"):
        modelconfig.save(store.engine, "ghost", "small", [])


def test_routing_reads_the_table_over_the_catalogue():
    store = _db()
    reg = Registry.from_db(store.engine)
    cat = _catalogue()
    assert routing.group_members(cat, reg, "text", "small", config=modelconfig.load(store.engine)) == ["haiku"]
    modelconfig.save(store.engine, "haiku", "large", [])
    cfg = modelconfig.load(store.engine)
    assert routing.group_members(cat, reg, "text", "small", config=cfg) == []
    assert routing.group_members(cat, reg, "text", "large", config=cfg) == ["haiku"]
    assert (
        routing.group_members(cat, reg, "text", "large", {"tools"}, config=cfg) == []
    )  # no tools now: the table says so
    assert modelconfig.size_of(store.engine, "haiku~abc12345") == "large"  # a variant reads its base's row


def test_a_row_takes_several_groups_in_a_list_or_a_tag_and_refuses_an_unknown_one():
    store = _db()
    saved = modelconfig.save(store.engine, "haiku", ["small", "small-fast"], [])
    assert saved["size"] == "small,small-fast" and modelconfig.size_of(store.engine, "haiku") == "small,small-fast"
    assert modelconfig.save(store.engine, "haiku", "small-fast , large", [])["size"] == "small-fast,large"
    assert modelconfig.save(store.engine, "haiku", "", [])["size"] == ""
    with pytest.raises(modelconfig.ConfigError, match="'tiny'"):
        modelconfig.save(store.engine, "haiku", "small,tiny", [])


def test_the_config_api_lists_and_edits_the_table(scheduler):
    from stratamodels.server.app import create_app

    store = memory_store(Clock())
    _add_models(store, [("haiku", "claude-api", 0.0, dict(model="claude-haiku-5-5"))])
    scheduler.store = store
    scheduler.registry = Registry.from_db(store.engine)
    client = TestClient(create_app(scheduler, None))
    listed = client.get("/api/model-config").json()
    assert "small" in listed["sizes"] and listed["capabilities"] == ["tools", "images", "audio"]
    haiku = next(m for m in listed["models"] if m["key"] == "haiku")
    assert haiku["catalogue"]["size"] == "small,small-fast" and haiku["edited"] is False
    assert (
        client.put("/api/model-config/haiku", json=dict(size="large", capabilities=["tools"])).json()["edited"] is True
    )
    assert client.put("/api/model-config/haiku", json=dict(size="tiny")).status_code == 400
    assert client.put("/api/model-config/ghost", json=dict(size="small")).status_code == 404
    again = client.get("/api/model-config").json()
    row = next(m for m in again["models"] if m["key"] == "haiku")
    assert (row["size"], row["priority"]) == ("large", 170)  # none saved: the catalogue's number shows
    client.put("/api/model-config/haiku", json=dict(size="large", priority=5))
    listed = client.get("/api/model-config").json()
    assert next(m for m in listed["models"] if m["key"] == "haiku")["priority"] == 5
