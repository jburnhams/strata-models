"""A search does not wait for a job that has the whole card: a small embedding model runs on the CPU meanwhile (stratamodels.scheduler)."""

import dataclasses
from types import SimpleNamespace

import pytest

from stratamodels.runtimes import llamaembed


@pytest.fixture
def embedding(scheduler, monkeypatch):
    """The fake scheduler with `embedder` (role embed, a 1 GB llama-embed model run by the fake runtime) and the card held by a lease."""
    real = scheduler.get_runtime
    stub = SimpleNamespace(load=lambda m, d: {}, run=lambda h, p: dict(ok=True), unload=lambda h: None)
    monkeypatch.setattr(scheduler, "get_runtime", lambda name: stub if name == "llama-embed" else real(name))
    reg = scheduler.registry
    reg.models["embedder"] = dataclasses.replace(
        reg.models["small"], key="embedder", runtime="llama-embed", roles=("echo",), vram_gb=1.0
    )
    lease = scheduler.lease("game")
    scheduler.step()
    return scheduler, lease


def test_a_waiting_search_runs_on_the_cpu(embedding):
    scheduler, _ = embedding
    j = scheduler.submit("echo", {}, "taxonomy", priority="high", model="embedder")
    done = scheduler.step()
    assert (done["id"], done["status"], done["model"]) == (j["id"], "done", "embedder")
    assert list(scheduler.resident) == ["embedder~cpu"]
    assert scheduler.resident["embedder~cpu"].model.options["cpu"]
    assert done["settings_hash"] == scheduler.registry.models["embedder"].settings_hash


def test_batch_work_and_other_models_still_wait(embedding):
    scheduler, lease = embedding
    scheduler.submit("echo", {}, "batch", model="embedder")
    scheduler.submit("echo", {}, "web", priority="high", model="small")
    assert scheduler.step() is None
    scheduler.release(lease["id"])
    assert scheduler.step()["model"] == "small"


def test_the_cpu_copy_is_started_without_a_gpu(monkeypatch):
    seen = {}

    def load(model, models_dir):
        seen["args"] = model.options["args"]
        return {}

    monkeypatch.setattr(llamaembed.llama, "load", load)

    @dataclasses.dataclass
    class Model:
        options: dict

    llamaembed.load(Model({"cpu": True}), "models")
    i = seen["args"].index("--device")
    assert seen["args"][i : i + 4] == ["--device", "none", "-ngl", "0"]
