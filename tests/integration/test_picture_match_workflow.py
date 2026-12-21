"""Synthetic kernel through the real scheduler, normal eval cache, and discriminant report.

The embeddings here are controls, not a model-quality measurement. The live CLI keeps separate
real-model evidence and never imports this test runtime.
"""

from __future__ import annotations

import json
from pathlib import Path

from stratamodels.evals import core
from stratamodels.evals import picture_match as pm
from stratamodels.registry import Registry
from stratamodels.scheduler import Scheduler
from stratamodels.store import memory_store

ROOT = Path(__file__).resolve().parents[2]


def test_scheduler_eval_cache_and_split_reports(monkeypatch):
    spec = core.load_spec("picture-match")
    spec.candidates = [c for c in spec.candidates if c.name in {"bge-match", "b32-combined-50"}]
    corpus = json.loads((ROOT / "evals/picture-match/corpus-v2.json").read_text())
    values = {}
    for n, concept in enumerate(corpus["concepts"]):
        vector = [float(i == n) for i in range(len(corpus["concepts"]))]
        for source in (
            concept["description"],
            concept["label"],
            *concept["aliases"],
            *(r["svg"] for r in concept["renders"]),
        ):
            values[source] = vector
    unknown = [0.5] * len(corpus["concepts"])
    calls = []

    def fake_materialize(svg, root):
        path = Path(root) / f"{pm.sha(svg)}.svg"
        path.write_text(svg)
        return str(path)

    def embed(payload, tower="text"):
        source = payload["texts"][0] if "texts" in payload else Path(payload["path"]).read_text()
        calls.append((source, tower))
        return {"vectors": [values.get(source, unknown)], "dim": len(values) + 1}

    def load(model, _models_dir):
        return {"key": model.key}

    def unload(_handle):
        pass

    def run(handle, params):
        kind = handle["key"]
        assert kind in {"clip-vit-b-32", "bge-m3"}  # synthetic shared backend; never the live service
        if "picture_match" not in params:
            return embed(params)
        result, reference = pm.dispatch(
            handle,
            params,
            embed,
            params["picture_match"]["mode"] and "text" if params["picture_match"]["mode"] == "text" else "image",
        )
        return dict(result, reference=reference)

    handler = type(
        "SyntheticClip", (), {"load": staticmethod(load), "run": staticmethod(run), "unload": staticmethod(unload)}
    )
    monkeypatch.setattr(pm, "materialize_raster", fake_materialize)
    store = memory_store()
    models = Registry.load().models
    catalog = Registry.load()
    scheduler = Scheduler(
        store,
        Registry(catalog.roles, {key: models[key] for key in ("bge-m3", "clip-vit-b-32")}, {}, lenient=True),
        "unused",
        reserve_gb=0,
        cpu_jobs=1,
        gpu_jobs=1,
        get_runtime=lambda _name: handler,
    )
    start = scheduler.start()
    try:
        ds = core._file_dataset("picture-match", ROOT / "evals/picture-match")
        core.import_dataset(store.engine, ds, str(ROOT / "evals/picture-match"))
        # The corpus is large (v2); a spread of items from both splits keeps this workflow check quick.
        ds.items = [i for n, i in enumerate(ds.items) if n % 25 == 0]
        result = core.run(spec, store.engine, core.SchedulerExecutor(scheduler), ds)
        ds, outputs, _ = core.outputs_for(spec, store.engine, ds)
        errors = [value[1] for rows in outputs.values() for value in rows if value and value[1]]
        assert result["ran"] == 2 * len(ds.items) and result["failed"] == 0, errors[:3]
        analysis = core.analyse(spec, store.engine, ds)
        known_metric = analysis["metrics"]["holdout_mrr"]
        assert known_metric["name"] == "holdout_mrr"
        text = outputs["bge-match"]
        combined = outputs["b32-combined-50"]
        assert all(value and not value[1] for rows in outputs.values() for value in rows)
        report = pm.discriminant_report(ds.items, combined, text)
        assert len(report["items"]) == len(ds.items)
        split_n = {k: sum(1 for i in ds.items if i["tags"]["split"] == k) for k in ("tune", "holdout")}
        assert {k: report["by_split"][k]["n"] for k in split_n} == split_n
        assert len(report["paired_vs_text_baseline"]) == 3
        total_calls = len(calls)
        assert core.run(spec, store.engine, core.SchedulerExecutor(scheduler), ds)["ran"] == 0
        assert len(calls) == total_calls
    finally:
        start.set()
