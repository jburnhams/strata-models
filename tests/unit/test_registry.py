"""The registry (stratamodels.registry): the built-in file, the machine's override, resolving a role to its model, and refusing bad files."""

import pytest

from stratamodels import settings
from stratamodels.registry import Registry, RegistryError


def test_the_builtin_registry_names_a_model_for_every_role():
    r = Registry.load()
    assert r.resolve("faces").key == "buffalo_l" and r.resolve("transcribe").key == "whisper-large-v3-turbo"
    assert r.resolve("transcribe-fast", "whisper-large-v3-turbo").runtime == "venv-worker"
    assert (
        r.models["qwen3.5-9b-vl"].served
        and not r.models["yolo11s-pose"].served
        and "strata-360" in r.models["yolo11s-pose"].used_by
    )
    d = r.to_json()
    assert {x["key"] for x in d["roles"]} >= {"faces", "transcribe"} and all("served" in m for m in d["models"])


def test_an_override_in_the_data_folder_changes_one_role_and_one_option(tmp_path):
    (tmp_path / "models.toml").write_text(
        '[roles.transcribe]\nmodel = "whisper-large-v3-turbo"\n[models.buffalo_l]\nvram_gb = 2.5\n[roles.transcribe-fast]\ndescription = "lyrics"\n',
        encoding="utf8",
    )
    import os

    os.environ["STRATAMODELS_DATA"] = str(tmp_path)
    r = Registry.load()
    assert (
        r.resolve("transcribe").key == "whisper-large-v3-turbo"
        and r.models["buffalo_l"].vram_gb == 2.5
        and r.models["buffalo_l"].runtime == "insightface"
    )
    assert r.roles["transcribe-fast"].description == "lyrics" and r.roles["transcribe-fast"].model == "whisper-small"
    assert settings.data_dir() == str(tmp_path)


def test_bad_registries_are_refused(tmp_path):
    with pytest.raises(RegistryError, match="not in the registry"):
        Registry.from_dict(dict(roles=dict(a=dict(model="x")), models={}))
    with pytest.raises(RegistryError, match="whose roles"):
        Registry.from_dict(dict(roles=dict(a=dict(model="x")), models=dict(x=dict(runtime="fake", roles=["b"]))))
    with pytest.raises(RegistryError, match="names no model"):
        Registry.from_dict(dict(roles=dict(a=dict()), models={}))
    with pytest.raises(RegistryError, match="model 'x'"):
        Registry.from_dict(dict(models=dict(x=dict(roles=["a"]))))
    with pytest.raises(RegistryError, match="model 'x'"):
        Registry.from_dict(dict(models=dict(x=dict(runtime="fake", vram_gb="lots"))))
    bad = tmp_path / "bad.toml"
    bad.write_text("[roles\n", encoding="utf8")
    with pytest.raises(RegistryError, match="bad.toml"):
        Registry.load(builtin=str(bad))


@pytest.fixture
def engine():
    from stratamodels.store import memory_store

    return memory_store().engine


def _toml(tmp_path, text, name="models.toml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf8")
    return str(p)


BASE = '[roles.echo]\nmodel = "small"\ndescription = "echo"\n[models.small]\nruntime = "fake"\nroles = ["echo"]\nvram_gb = 2\n[models.big]\nruntime = "fake"\nroles = ["echo"]\nvram_gb = 6\n'


def test_the_builtin_file_seeds_the_tables_and_the_tables_drive_the_registry(engine):
    from stratamodels import registry as reg

    out = reg.seed(engine)
    r = Registry.from_db(engine)
    f = Registry.load()
    assert (
        "model buffalo_l" in out["added"]
        and sorted(r.to_json()["roles"], key=str) == sorted(f.to_json()["roles"], key=str)
        and {m["key"]: m for m in r.to_json()["models"]} == {m["key"]: m for m in f.to_json()["models"]}
    )
    assert reg.seed(engine) == dict(added=[], updated=[], kept=[], problems=[])  # nothing changed: nothing written


def test_a_changed_file_updates_rows_nobody_edited_and_keeps_edited_ones(engine, tmp_path, clock):
    from stratamodels import registry as reg

    b = _toml(tmp_path, BASE)
    none = str(tmp_path / "none.toml")
    logs = []
    reg.seed(engine, b, none, clock, log=logs.append)
    assert "added 3" in logs[0]
    reg.save_model(engine, "small", vram_gb=1.5)
    b = _toml(
        tmp_path,
        BASE.replace("vram_gb = 2", "vram_gb = 3")
        .replace("vram_gb = 6", "vram_gb = 7")
        .replace('model = "small"', 'model = "big"'),
    )
    out = reg.seed(engine, b, none, clock)
    assert out == dict(added=[], updated=["model big", "role echo"], kept=["model small"], problems=[])
    r = Registry.from_db(engine)
    assert r.models["small"].vram_gb == 1.5 and r.models["big"].vram_gb == 7 and r.resolve("echo").key == "big"
    reg.follow_seed(engine, "model", "small")
    reg.seed(engine, b, none, clock)
    assert Registry.from_db(engine).models["small"].vram_gb == 3
    with pytest.raises(RegistryError, match="no model"):
        reg.follow_seed(engine, "model", "nope")
    with pytest.raises(RegistryError, match="names model 'gone'"):
        reg.seed(engine, _toml(tmp_path, '[roles.x]\nmodel = "gone"\n', "bad.toml"), none, clock)


def test_edits_choose_models_add_models_and_refuse_broken_ones(engine, tmp_path):
    from stratamodels import registry as reg

    reg.seed(engine, _toml(tmp_path, BASE), str(tmp_path / "none.toml"))
    assert reg.set_role(engine, "echo", "big").resolve("echo").key == "big"
    with pytest.raises(RegistryError, match="not in the registry"):
        reg.set_role(engine, "echo", "nope")
    assert Registry.from_db(engine).resolve("echo").key == "big"  # a refused edit wrote nothing
    r = reg.save_model(engine, "tiny", roles=["echo", "other"], runtime="fake", vram_gb=0.5, options=dict(a=1))
    assert (
        r.models["tiny"].roles == ("echo", "other")
        and r.models["tiny"].options == dict(a=1)
        and r.resolve("echo", "tiny").key == "tiny"
    )
    assert (
        reg.set_role(engine, "other", "tiny", description="new").roles["other"].description == "new"
        and reg.set_role(engine, "other", description="newer").roles["other"].model == "tiny"
    )
    with pytest.raises(RegistryError, match="does not list"):
        reg.save_model(engine, "tiny", roles=["echo"])
    with pytest.raises(RegistryError, match="needs a model"):
        reg.set_role(engine, "fresh")
    with pytest.raises(RegistryError, match="needs a runtime"):
        reg.save_model(engine, "new")
    with pytest.raises(RegistryError, match="unknown model fields"):
        reg.save_model(engine, "tiny", colour="red")
    with pytest.raises(RegistryError, match="variant"):
        reg.save_model(engine, "tiny~1", runtime="fake")
    with pytest.raises(RegistryError, match="model 'tiny'"):
        reg.save_model(engine, "tiny", vram_gb="lots")


def test_preferences_give_an_app_its_own_model_and_default_params(engine, tmp_path, clock):
    from stratamodels import registry as reg
    from stratamodels.runtimes import fake
    from stratamodels.scheduler import Scheduler
    from stratamodels.store import Store

    reg.seed(engine, _toml(tmp_path, BASE), str(tmp_path / "none.toml"))
    r = reg.set_preference(engine, "bh", "echo", "big", dict(lang="en"), "bigger for bh")
    assert (
        r.preference("bh", "echo").to_json()
        == dict(app="bh", role="echo", model="big", params=dict(lang="en"), note="bigger for bh")
        and r.to_json()["preferences"][0]["app"] == "bh"
    )
    s = Scheduler(Store(engine, clock), r, str(tmp_path), clock=clock)
    fake.LOADED.clear()
    j = s.submit("echo", dict(x=1), "bh")
    assert j["model"] == "big" and j["params"] == dict(lang="en", x=1)
    assert (
        s.submit("echo", dict(lang="fr"), "bh")["params"] == dict(lang="fr")
        and s.submit("echo", {}, "bh", model="small")["model"] == "small"
    )
    assert s.submit("echo", {}, "other")["model"] == "small"
    assert reg.set_preference(engine, "bh", "echo", None, dict(lang="de")).preference("bh", "echo").model is None
    assert (
        reg.set_preference(engine, "bh", "echo").preference("bh", "echo") is None
        and reg.set_preference(engine, "bh", "echo").preferences == {}
    )
    with pytest.raises(RegistryError, match="no role"):
        reg.set_preference(engine, "bh", "nope", "big")
    with pytest.raises(RegistryError, match="does not serve"):
        reg.set_preference(engine, "bh", "echo", "missing")
    with pytest.raises(RegistryError, match="object"):
        reg.set_preference(engine, "bh", "echo", params=[1])
    s.registry.variant("small", dict(z=1))
    assert any("~" in k for k in s.reload_registry().models)  # variants survive a reload


def test_a_seed_that_would_break_an_edited_role_is_refused_and_writes_nothing(engine, tmp_path, clock):
    from stratamodels import registry as reg

    none = str(tmp_path / "none.toml")
    reg.seed(engine, _toml(tmp_path, BASE), none, clock)
    reg.set_role(engine, "echo", model="big")  # edited here: echo on big
    b = _toml(
        tmp_path,
        BASE.replace(
            '[models.big]\nruntime = "fake"\nroles = ["echo"]', '[models.big]\nruntime = "fake"\nroles = []'
        ).replace("vram_gb = 6", "vram_gb = 7"),
    )
    with pytest.raises(RegistryError, match="nothing written"):
        reg.seed(engine, b, none, clock)
    r = Registry.from_db(engine)
    assert r.resolve("echo").key == "big" and r.models["big"].vram_gb == 6 and "echo" in r.models["big"].roles


def test_an_edited_row_on_a_removed_runtime_moves_to_its_successor(engine, tmp_path, clock):
    from stratamodels import registry as reg

    old = '[roles.t]\nmodel = "w"\n[models.w]\nruntime = "faster-whisper"\nname = "small"\nroles = ["t"]\nvram_gb = 1\noptions = { compute_type = "float16" }\n'
    none = str(tmp_path / "none.toml")
    reg.seed(engine, _toml(tmp_path, old), none, clock)
    reg.save_model(engine, "w", vram_gb=0.8)  # edited here: the seed would normally leave it alone
    new = old.replace('runtime = "faster-whisper"', 'runtime = "venv-worker"').replace(
        "options = { compute_type", 'options = { worker = "whisper", venv = "whisper", compute_type'
    )
    out = reg.seed(engine, _toml(tmp_path, new), none, clock)
    m = Registry.from_db(engine).models["w"]
    assert out["updated"] == ["model w (runtime venv-worker)"] and m.runtime == "venv-worker" and m.vram_gb == 0.8
    assert m.options == dict(worker="whisper", venv="whisper", compute_type="float16") and m.served


def test_cleanup_models_run_on_a_gpu_accounted_model():
    # A 1x cleanup model goes on the card: the candidate must run on a model the scheduler counts VRAM for, not the CPU lane's video-lanczos.
    import os
    import tomllib

    from stratamodels import registry

    d = tomllib.load(open(registry.BUILTIN, "rb"))
    assert d["models"]["video-lanczos"]["vram_gb"] == 0.0 and d["models"]["video-lanczos-cleanup"]["vram_gb"] > 0
    spec = tomllib.load(
        open(os.path.join(os.path.dirname(__file__), "..", "..", "evals", "specs", "vhs-chroma-cleanup.toml"), "rb")
    )
    for c in spec["candidates"]:
        if (c.get("params") or {}).get("cleanup", {}).get("model"):
            assert c["model"] == "video-lanczos-cleanup", c["name"]


def test_the_settings_hash_follows_runtime_file_and_options_not_their_order():
    import dataclasses

    from stratamodels.registry import settings_hash

    r = Registry.load()
    m = r.models["buffalo_l"]
    assert m.settings_hash == settings_hash(m.runtime, m.name, dict(reversed(list(m.options.items()))))
    assert dataclasses.replace(m, options=dict(m.options, det_size=1024)).settings_hash != m.settings_hash
    assert dataclasses.replace(m, name="other.onnx").settings_hash != m.settings_hash
    assert (
        dataclasses.replace(m, vram_gb=9).settings_hash == m.settings_hash
    )  # a budget figure does not change the output
    assert settings_hash("x", "y", None) == settings_hash("x", "y", {})
    roles = {x["key"]: x for x in r.to_json()["roles"]}
    assert roles["faces"]["settings_hash"] == r.resolve("faces").settings_hash
    r.roles["faces"] = dataclasses.replace(r.roles["faces"], model="gone")
    assert {x["key"]: x for x in r.to_json()["roles"]}["faces"]["settings_hash"] is None


def test_a_models_context_size_comes_from_the_entry_or_what_llama_loads_with(engine, tmp_path):
    from stratamodels import registry as reg

    reg.seed(engine, _toml(tmp_path, BASE), str(tmp_path / "none.toml"))
    r = reg.save_model(engine, "tiny", runtime="fake", vram_gb=0.5, context_tokens=32000)
    assert r.models["tiny"].context == 32000
    assert r.models["tiny"].to_json()["context_tokens"] == 32000
    assert r.models["tiny"].to_json()["context"] == 32000
    unknown = reg.save_model(engine, "unknown", runtime="fake", vram_gb=0.5).models["unknown"]
    assert unknown.context is None
    assert unknown.to_json()["context"] is None
    # a llama.cpp model: its ctx, else its runtime's default, and a -c in its own args wins as it does on the command line
    r = reg.save_model(engine, "l1", runtime="llama-server", vram_gb=1, options=dict(ctx=65536))
    assert r.models["l1"].context == 65536
    assert r.models["l1"].context_tokens is None  # the catalogue's own figure is not filled in
    assert reg.save_model(engine, "l2", runtime="llama-server", vram_gb=1).models["l2"].context == 8192
    assert reg.save_model(engine, "l3", runtime="llama-embed", vram_gb=1).models["l3"].context == 2048
    r = reg.save_model(engine, "l4", runtime="llama-server", vram_gb=1, options=dict(ctx=4096, args=["-c", "16384"]))
    assert r.models["l4"].context == 16384
    r = reg.save_model(
        engine, "l5", runtime="llama-server", vram_gb=1, options=dict(ctx=4096, args=["--ctx-size=2048"])
    )
    assert r.models["l5"].context == 2048
    # a variant loaded with another ctx reports it, not the catalogue's
    reg.save_model(engine, "l6", runtime="llama-server", vram_gb=1, context_tokens=65536, options=dict(ctx=65536))
    registry = Registry.from_db(engine)
    assert registry.variant("l6", dict(ctx=32768)).context == 32768
    assert registry.variant("l6", dict(temperature=0)).context == 65536
    assert Registry.from_db(engine).models["tiny"].context_tokens == 32000  # kept in the database


def test_context_tokens_updates_clears_and_refuses_what_is_not_a_size(engine, tmp_path):
    from stratamodels import registry as reg

    reg.seed(engine, _toml(tmp_path, BASE), str(tmp_path / "none.toml"))
    reg.save_model(engine, "tiny", runtime="fake", vram_gb=0.5, context_tokens=32000)
    assert reg.save_model(engine, "tiny", context_tokens=64000).models["tiny"].context_tokens == 64000
    assert reg.save_model(engine, "tiny", context_tokens=None).models["tiny"].context_tokens is None
    for bad in (-1, -0.5, 1.5, True, "x"):
        with pytest.raises((RegistryError, ValueError)):
            reg.save_model(engine, "bad", runtime="fake", vram_gb=0.5, context_tokens=bad)
    assert (
        reg.save_model(engine, "zero", runtime="fake", vram_gb=0.5, context_tokens=0).models["zero"].context_tokens
        is None
    )
    assert (
        reg.save_model(engine, "whole", runtime="fake", vram_gb=0.5, context_tokens=1000.0)
        .models["whole"]
        .context_tokens
        == 1000
    )


def test_the_catalogue_file_sets_a_context_size_and_it_is_not_in_the_settings_hash(engine, tmp_path):
    from stratamodels import registry as reg

    plain = BASE
    sized = BASE.replace("[models.big]\nruntime", "[models.big]\ncontext_tokens = 4_000_000\nruntime", 1)
    reg.seed(engine, _toml(tmp_path, plain), str(tmp_path / "none.toml"))
    before = Registry.from_db(engine).models["big"]
    assert before.context_tokens is None
    reg.seed(engine, _toml(tmp_path, sized), str(tmp_path / "none.toml"))
    after = Registry.from_db(engine).models["big"]
    assert after.context_tokens == 4_000_000  # the file's entry updates a row nobody edited
    assert after.settings_hash == before.settings_hash  # no cached result is made again
    assert Registry.load().models["subq-savant-1.4-api"].context_tokens == 4_000_000


MATCHED = (
    '[roles.judge]\nmodel = "a"\nneeds = ["json-schema"]\ndescription = "judge"\n'
    '[models.a]\nruntime = "fake"\ncapabilities = ["json-schema"]\nvram_gb = 1\n'
    '[models.b]\nruntime = "fake"\ncapabilities = ["json-schema", "tools"]\nvram_gb = 1\n'
    '[models.c]\nruntime = "fake"\nvram_gb = 1\n'
)


def test_a_matched_role_is_served_by_every_model_with_its_capabilities_and_no_list():
    r = Registry.from_dict(__import__("tomllib").loads(MATCHED))
    assert r.models["a"].roles == ("judge",) and r.models["b"].roles == ("judge",) and r.models["c"].roles == ()
    assert r.resolve("judge", "b").key == "b"
    with pytest.raises(RegistryError, match="lacks json-schema"):
        r.resolve("judge", "c")


def test_a_matched_roles_first_pick_must_have_what_it_needs():
    d = __import__("tomllib").loads(MATCHED.replace('model = "a"\nneeds', 'model = "c"\nneeds'))
    with pytest.raises(RegistryError, match="lacks what it needs: json-schema"):
        Registry.from_dict(d)


def test_a_context_floor_counts_only_where_the_context_is_known():
    d = __import__("tomllib").loads(
        MATCHED.replace('needs = ["json-schema"]', 'needs = ["json-schema"]\nmin_context = 8000')
        + '[models.d]\nruntime = "fake"\ncapabilities = ["json-schema"]\ncontext_tokens = 4000\nvram_gb = 1\n'
    )
    r = Registry.from_dict(d)
    assert (
        "judge" in r.models["a"].roles and "judge" not in r.models["d"].roles
    )  # a: unknown, passes; d: known, too small
    with pytest.raises(RegistryError, match=r"lacks context >= 8000"):
        r.resolve("judge", "d")


def test_a_pinned_role_needs_no_list_or_capability_and_bars_nobody():
    d = __import__("tomllib").loads(
        '[roles.restore]\nmodel = "m"\npinned = true\n[roles.echo]\nmodel = "m"\n'
        '[models.m]\nruntime = "fake"\nroles = ["echo"]\nvram_gb = 1\n'
        '[models.n]\nruntime = "fake"\nroles = ["restore", "echo"]\nvram_gb = 1\n'
    )
    r = Registry.from_dict(d)
    assert set(r.models["m"].roles) == {"echo", "restore"} and set(r.models["n"].roles) == {
        "restore",
        "echo",
    }  # n lists it: an eval candidate
    assert r.resolve("restore").key == "m"


def test_the_tables_keep_needs_capabilities_and_pins_and_a_stale_role_does_not_stop_the_seed(engine, tmp_path, clock):
    from stratamodels import registry as reg
    from stratamodels.db import session
    from stratamodels.db.models import ModelRow, RoleRow

    none = str(tmp_path / "none.toml")
    out = reg.seed(engine, _toml(tmp_path, MATCHED), none, clock)
    assert out["problems"] == []
    r = Registry.from_db(engine)
    assert r.roles["judge"].needs == ("json-schema",) and r.models["b"].capabilities == ("json-schema", "tools")
    assert r.resolve("judge", "b").key == "b"
    with session(engine) as s:  # a row left by another branch: its model cannot serve it
        s.add(RoleRow(key="stale", model="c", description="", updated_at=clock(), needs=["tools"], seed_hash="old"))
        s.commit()
    assert "stale" in " ".join(Registry.from_db(engine).problems) and "stale" not in Registry.from_db(engine).roles
    out = reg.seed(
        engine, _toml(tmp_path, MATCHED.replace("vram_gb = 1\n[models.b]", "vram_gb = 2\n[models.b]")), none, clock
    )
    assert out["updated"] == ["model a"] and any("stale" in p for p in out["problems"])
    with session(engine) as s:
        assert s.get(ModelRow, "a").vram_gb == 2


def test_pins_and_needs_round_trip_through_the_tables_and_roles_can_be_edited_here(engine, tmp_path, clock):
    from stratamodels import registry as reg

    none = str(tmp_path / "none.toml")
    text = MATCHED + '[roles.restore]\nmodel = "c"\npinned = true\n'
    reg.seed(engine, _toml(tmp_path, text), none, clock)
    r = Registry.from_db(engine)
    assert r.roles["restore"].pinned and r.resolve("restore").key == "c" and "restore" in r.models["c"].roles
    assert "restore" not in r.models["a"].roles
    with pytest.raises(
        RegistryError, match="lacks what it needs: tools"
    ):  # an edit that leaves the role unservable is refused
        reg.set_role(engine, "judge", needs=["json-schema", "tools"], min_context=8000)
    r = reg.set_role(engine, "judge", model="b", needs=["json-schema", "tools"], min_context=8000)
    assert r.roles["judge"].needs == ("json-schema", "tools") and r.roles["judge"].min_context == 8000
    assert r.resolve("judge").key == "b" and "judge" not in r.models["a"].roles
    r = reg.set_role(engine, "judge", needs=[], min_context=0, pinned=True)
    assert r.roles["judge"].needs == () and r.roles["judge"].min_context is None and r.roles["judge"].pinned
    assert r.to_json()["roles"][0]["pinned"] is not None and r.to_json()["problems"] == []


def test_a_stale_row_does_not_stop_unrelated_edits_or_seeds_but_a_new_break_of_an_edited_role_still_does(
    engine, tmp_path, clock
):
    from stratamodels import registry as reg
    from stratamodels.db import session
    from stratamodels.db.models import RoleRow

    none = str(tmp_path / "none.toml")
    reg.seed(engine, _toml(tmp_path, MATCHED), none, clock)
    with session(engine) as s:  # already broken before: edited, and its model cannot serve it
        s.add(RoleRow(key="old", model="c", description="", updated_at=clock(), needs=["tools"], edited=True))
        s.commit()
    r = reg.save_model(engine, "a", vram_gb=3)  # unrelated edit: not refused for the old problem
    assert r.models["a"].vram_gb == 3 and any("old" in p for p in r.problems)
    changed = MATCHED.replace('[models.b]\nruntime = "fake"', '[models.b]\nruntime = "fake"\nlicence = "x"')
    out = reg.seed(engine, _toml(tmp_path, changed), none, clock)
    assert out["updated"] == ["model b"] and any("old" in p for p in out["problems"])  # the seed went ahead
    reg.set_role(engine, "judge", needs=["json-schema"])
    with pytest.raises(RegistryError, match="judge"):  # a new break of a role edited here is still refused
        reg.set_role(engine, "judge", needs=["vision"])


def test_an_explicit_list_serves_a_matched_role_even_without_the_capability():
    d = __import__("tomllib").loads(
        MATCHED.replace('[models.c]\nruntime = "fake"', '[models.c]\nruntime = "fake"\nroles = ["judge"]')
    )
    r = Registry.from_dict(d)
    assert r.resolve("judge", "c").key == "c"  # listed by hand: an eval candidate


def test_capabilities_can_be_cleared_and_a_bad_min_context_is_a_registry_error_not_a_crash(engine, tmp_path, clock):
    from stratamodels import registry as reg

    none = str(tmp_path / "none.toml")
    reg.seed(engine, _toml(tmp_path, MATCHED), none, clock)
    assert reg.save_model(engine, "b", capabilities=[]).models["b"].capabilities == ()
    r = Registry.from_db(engine)
    with pytest.raises(RegistryError, match="lacks json-schema"):  # cleared: b no longer matches the role
        r.resolve("judge", "b")
    with pytest.raises(RegistryError, match="negative"):
        reg.set_role(engine, "judge", min_context=-1)
    with pytest.raises(RegistryError, match="whole number"):
        reg.set_role(engine, "judge", min_context=1.5)


def test_a_stale_problem_whose_wording_changes_is_still_not_the_edits_doing(engine, tmp_path, clock):
    from stratamodels import registry as reg
    from stratamodels.db import session
    from stratamodels.db.models import RoleRow

    none = str(tmp_path / "none.toml")
    reg.seed(engine, _toml(tmp_path, MATCHED), none, clock)
    with session(engine) as s:  # edited, unservable: model c lists no roles ("whose roles are []")
        s.add(RoleRow(key="old", model="c", description="", updated_at=clock(), edited=True))
        s.commit()
    r = reg.save_model(engine, "c", roles=["judge"])  # c's list changes, so the old problem's wording does too
    assert "old" in " ".join(r.problems)
