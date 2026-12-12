"""Shared pytest configuration. Hermetic tests (own home and data folder, no network, no stray override variables), the `http_server` / `live_app` fixtures, the outside-world doubles (`fake_urlopen`, `fake_popen`, `fake_run`, `no_sleep`) and the `integration` marker on tests/integration come from the strata-python plugin, configured in pyproject.toml."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "utils"))


class Clock:
    """A clock the test moves by hand: `clock.t += 5`."""

    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def registry():
    """A registry of fake models: role `echo` (model `small`, 2 GB; also `big`, 6 GB), role `other` (model `other`, 2 GB), and a known-but-unserved `planned`."""
    from stratamodels.registry import Registry

    return Registry.from_dict(
        dict(
            roles=dict(
                echo=dict(model="small", description="echo params"),
                other=dict(model="other"),
                later=dict(model="planned"),
            ),
            models=dict(
                small=dict(runtime="fake", roles=["echo"], vram_gb=2),
                big=dict(runtime="fake", roles=["echo"], vram_gb=6),
                other=dict(runtime="fake", roles=["other"], vram_gb=2),
                planned=dict(runtime="ultralytics", roles=["later"], used_by=["strata-360"]),
            ),
        )
    )


class FakeGpu:
    """A 12 GB card whose memory follows the fake models loaded by this process (their registry vram_gb), plus `other_mb` held by other processes."""

    def __init__(self, registry, total_mb=12288.0, other_mb=500.0, pid=4242):
        self.registry, self.total_mb, self.other_mb, self.pid, self.present, self.extra = (
            registry,
            total_mb,
            other_mb,
            pid,
            True,
            [],
        )  # extra: [(pid, MB)] of lease holders

    def __call__(self):
        if not self.present:
            return None
        from stratamodels.runtimes import fake

        own = sum(self.registry.models[h["model"]].vram_gb * 1024 for h in fake.LOADED)
        procs = [dict(pid=self.pid, used_mb=own, command="python -m stratamodels serve", ours=True)] if own else []
        procs.append(dict(pid=1, used_mb=self.other_mb, command="build_arena.py", ours=False))
        procs += [dict(pid=p, used_mb=mb, command="lease holder", ours=False) for p, mb in self.extra]
        used = own + self.other_mb + sum(mb for _, mb in self.extra)
        return dict(
            name="Fake RTX",
            total_mb=self.total_mb,
            used_mb=used,
            free_mb=self.total_mb - used,
            util_pct=10.0,
            temp_c=50.0,
            power_w=40.0,
            power_limit_w=170.0,
            processes=procs,
        )


@pytest.fixture
def scheduler(registry, clock, tmp_path):
    """A Scheduler over an in-memory store, the fake registry and a fake 12 GB GPU (`scheduler.probe`), with a hand-moved clock. Call `.step()` to work."""
    from stratamodels.runtimes import fake
    from stratamodels.scheduler import Scheduler
    from stratamodels.store import memory_store

    fake.LOADED.clear()
    s = Scheduler(
        memory_store(clock), registry, str(tmp_path / "models"), probe=FakeGpu(registry), reserve_gb=1.0, clock=clock
    )
    yield s
    fake.LOADED.clear()


TEXT = "the quick brown fox jumps over the lazy dog again and again"


@pytest.fixture
def setup(scheduler, tmp_path, monkeypatch):
    """A dataset of 40 items, and a spec with a baseline that drops every 4th word, a better candidate (every 12th), and the same model again."""
    from stratamodels.evals import core as C

    monkeypatch.setattr(C, "REPO_SPECS", str(tmp_path / "none"))
    items = [
        dict(
            id=f"u{i}",
            input=dict(say=TEXT + f" item{i}"),
            reference=dict(text=TEXT + f" item{i}"),
            tags=dict(speaker=str(i % 4)),
        )
        for i in range(40)
    ]
    ds = C.write_dataset("speech", items, description="forty fake utterances\nfor tests")
    specs = os.path.join(os.environ["STRATAMODELS_DATA"], "evals", "specs")
    os.makedirs(specs, exist_ok=True)
    open(os.path.join(specs, "fake-asr.toml"), "w").write("""name = "fake-asr"
question = "Which fake transcriber should serve echo?"
role = "echo"
dataset = "speech"
metrics = ["wer", "cer", "latency_s", "failed"]
judge = true
[decision]
primary = "wer"
baseline = "base"
min_effect = 0.02
guards = {}   # the fake runs in microseconds: a baseline timed at 0 s breaks any latency guard however large its limit (a zero baseline allows nothing, as it must for failures), ~1 run in 15; this test is about the wer decision, guards have tests of their own
[[candidates]]
name = "base"
model = "small"
params = { drop = 4 }
[[candidates]]
name = "better"
model = "big"
params = { drop = 12 }
[[candidates]]
name = "same"
model = "small"
params = { drop = 4 }
options = { tweak = 1 }
""")
    return ds


@pytest.fixture(autouse=True)
def unbound_settings():
    """Settings start on the file in every test, and a test that binds them to a database (the CLI, build()) does not leak that to the next."""
    from stratamodels import settings

    settings.bind(None)
    yield
    settings.bind(None)


@pytest.fixture(autouse=True)
def no_provider_keys_in_the_environment(monkeypatch):
    """A key in the developer's shell (CLOUDFLARE_API_TOKEN, ANTHROPIC_API_KEY, ...) is not seen by a test: keys come from a test's own secrets file."""
    from stratamodels import keys

    for name in keys.NAMES.values():
        monkeypatch.delenv(name, raising=False)
