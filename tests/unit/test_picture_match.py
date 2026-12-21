"""Picture-match controls: every backend below is synthetic and never a model-quality result."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from stratamodels.evals import core, metrics
from stratamodels.evals import picture_match as pm
from stratamodels.runtimes import RunError, clip, llamaembed

ROOT = Path(__file__).resolve().parents[2]


def small_corpus():
    # Shape-only seed drawings: no vectors, image signatures, or model scores in source data.
    return pm.make_corpus(pm.CONCEPTS[:4], seed=19)


def fake_materialize(svg, root):
    path = Path(root) / (pm.sha(svg.encode()) + ".txt")
    path.write_text(svg)
    return str(path)


def fake_backend(corpus):
    # Alias and description controls identify the same synthetic concept. Unknowns are a
    # uniform invalid direction; these exact vectors exercise control flow, not geometry.
    texts = {
        c_value: i
        for i, c in enumerate(corpus["concepts"])
        for c_value in (c["description"], c["label"], *c["aliases"])
    }
    drawings = {r["svg"]: i for i, c in enumerate(corpus["concepts"]) for r in c["renders"]}

    def embed(params, kind):
        source = params["texts"][0] if "texts" in params else Path(params["path"]).read_text()
        mapping = texts if kind == "text" else drawings
        i = mapping.get(source)
        axis = [1.0, 1.0, 1.0, 1.0] if i is None else [float(j == i) for j in range(4)]
        axis = axis if any(axis) else [-1.0, -1.0, -1.0, -1.0]
        key = "texts" if kind == "text" else "images"
        return {key: [axis], "dim": len(axis), "model": "synthetic-control"}

    return embed


def tune_rows(corpus):
    return [
        {"query": row["input"]["query"], "target": row["reference"]["answer"], "split": row["tags"]["split"]}
        for row in pm.build_items(corpus)
        if row["tags"]["split"] == "tune"
    ]


def config(corpus, item=None, mode="text"):
    if item is None:
        item = next(
            i for i in pm.build_items(corpus) if i["tags"]["split"] == "holdout" and i["tags"]["kind"] != "unknown"
        )
    return {
        "protocol": "picture-match-v1",
        "corpus": corpus,
        "corpus_source_sha256": pm.sha(corpus),
        "mode": mode,
        "text_weight": 0.5,
        "text_model": "clip-vit-b-32",
        "text_index": "description",
        "max_unknown_far": 0.25,
        "min_coverage": 0.25,
        "tune": tune_rows(corpus),
        "query": dict(item["input"]["query"]),
        "reference": dict(item["reference"], split=item["tags"]["split"], kind=item["tags"]["kind"]),
        "item_id": item["id"],
    }


def test_seed_corpus_is_versioned_deterministic_and_partitioned():
    corpus = pm.make_corpus()
    assert corpus == pm.make_corpus()
    pm.validate_corpus(corpus)
    assert not pm.no_leaking_concepts(corpus["concepts"])
    rows = pm.build_items(corpus)
    assert len(rows) == 44
    assert len({r["id"] for r in rows}) == len(rows)
    tune, holdout = (
        [r for r in rows if r["tags"]["split"] == "tune"],
        [r for r in rows if r["tags"]["split"] == "holdout"],
    )
    assert {r["tags"]["family"] for r in tune}.isdisjoint({r["tags"]["family"] for r in holdout})
    for key in ("text", "svg"):
        assert {r["input"]["query"][key] for r in tune if r["input"]["query"].get(key) is not None}.isdisjoint(
            {r["input"]["query"][key] for r in holdout if r["input"]["query"].get(key) is not None}
        )
    # Shared ambiguous short labels remain catalogue-level hard negatives.
    assert {r["tags"]["hard_negative"] for r in rows if r["tags"]["family"].startswith("bat")} == {
        "ambiguous-sense:bat"
    }
    for cid in {**pm.SHAPES, **pm.UNKNOWN_SVGS}:
        assert pm.safe_svg(cid) == pm.safe_svg(cid)
        assert pm.safe_svg(cid, True) != pm.safe_svg(cid)
    with pytest.raises(pm.PictureMatchError, match="unknown synthetic"):
        pm.safe_svg("missing")
    assert pm.split_concepts([c["concept_id"] for c in pm.CONCEPTS], 3)


def test_corpus_and_item_integrity_errors():
    corpus = small_corpus()
    bad = copy.deepcopy(corpus)
    bad["concepts"][0]["renders"][0]["svg"] += "<!--changed-->"
    with pytest.raises(pm.PictureMatchError, match="hash mismatch"):
        pm.validate_corpus(bad)
    bad = copy.deepcopy(corpus)
    bad["concepts"][0]["source_sha256"] = "0" * 64
    with pytest.raises(pm.PictureMatchError, match="source hash"):
        pm.validate_corpus(bad)
    bad = copy.deepcopy(corpus)
    bad["unknowns"][0]["adjudication"]["known_concept"] = "bat.animal"
    # Source hashes protect the authoritative source, not copied catalogues.
    with pytest.raises(pm.PictureMatchError):
        pm.validate_corpus(bad)
    bad = copy.deepcopy(pm.build_items(corpus))
    bad[0]["input"]["split"] = "holdout"
    with pytest.raises(pm.PictureMatchError, match="contradictory"):
        pm.validate_item(bad[0])
    unknown = next(i for i in pm.build_items(corpus) if i["tags"]["kind"] == "unknown")
    assert pm.validate_item(unknown)["reference"]["answer"] is None
    with pytest.raises(pm.PictureMatchError, match="adjudicated"):
        pm.validate_item(dict(unknown, reference=dict(unknown["reference"], answer=0)))


def test_artifact_build_is_byte_stable_and_detects_tampering(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    first = pm.write_artifacts(one)
    second = pm.write_artifacts(two)
    assert first == second
    for name in ("corpus-v1.json", "picture-match.jsonl", "manifest.json"):
        assert (one / name).read_bytes() == (two / name).read_bytes()
    assert pm.read_manifest(one / "manifest.json") == first
    assert first["n_unknown"] == 8 and first["n_items"] == 44
    assert first["counts_by_split"] == {"tune": 16, "holdout": 28}
    assert first["source_snapshot"] == pm.sha(pm.canonical(pm.build_dataset(first["corpus"])))
    (one / "picture-match.jsonl").write_text((one / "picture-match.jsonl").read_text() + "\n")
    with pytest.raises(pm.PictureMatchError, match="configuration SHA"):
        pm.read_manifest(one / "manifest.json")


def _write_caller_source(path):
    corpus = small_corpus()
    rows = [{"record": "corpus", "version": None, "seed": corpus["seed"], "source": {"name": "caller-fixture"}}]
    rows += [dict(record="concept", **c) for c in corpus["concepts"]]
    rows += [dict(record="unknown", **u) for u in corpus["unknowns"]]
    source = path / "source.jsonl"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return corpus, source


def test_caller_jsonl_source_artifacts_and_split_metadata(tmp_path):
    _corpus, source = _write_caller_source(tmp_path)
    header = json.loads(source.read_text().splitlines()[0])
    with pytest.raises(pm.PictureMatchError, match="versioned corpus header"):
        pm.read_corpus_jsonl(source)
    header["version"] = "caller-v1"
    source.write_text(
        "\n".join(json.dumps(r) for r in [header, *map(json.loads, source.read_text().splitlines()[1:])]) + "\n"
    )
    c = pm.read_corpus_jsonl(source)
    assert c["source"]["version"] == "caller-v1"
    pm.validate_corpus(c)
    items = pm.build_items(c)
    item_lines = [dict(record="item", **item) for item in items]
    with source.open("a") as f:
        f.write("\n".join(json.dumps(i) for i in item_lines) + "\n")
    out = tmp_path / "evals" / "picture-match"
    manifest = pm.write_supplied_artifacts(source, out)
    assert pm.read_manifest(out / "manifest.json")["corpus"]["source"]["version"] == "caller-v1"
    # Split metadata belongs to the ordinary item tags, not a query object or public schema.
    item = dict(items[0], input={k: v for k, v in items[0]["input"].items() if k != "split"})
    assert pm.validate_item(item)["tags"]["split"] == items[0]["tags"]["split"]
    spec = tmp_path / "evals/specs/picture-match.toml"
    spec.parent.mkdir()
    spec.touch()
    params = pm.prepare_params(
        item,
        {
            "picture_match_corpus": "picture-match/corpus-caller-v1.json",
            "picture_match_sha256": manifest["corpus_sha256"],
            "picture_match_mode": "text",
        },
        str(spec),
    )
    assert params["picture_match"]["reference"]["split"] == item["tags"]["split"]
    assert params["picture_match"]["tune"]
    with pytest.raises(pm.PictureMatchError, match="corpus SHA mismatch"):
        pm.prepare_params(
            item,
            {
                "picture_match_corpus": "picture-match/corpus-caller-v1.json",
                "picture_match_sha256": "0" * 64,
                "picture_match_mode": "text",
            },
            str(spec),
        )


def test_corpus_and_dispatch_pin_errors_do_not_fit_from_holdout(monkeypatch, tmp_path):
    monkeypatch.setattr(pm, "materialize_raster", fake_materialize)
    corpus = small_corpus()
    cfg = config(corpus)
    bad = dict(cfg, corpus_source_sha256="0" * 64)
    called = []
    with pytest.raises(pm.PictureMatchError, match="unpinned"):
        pm.dispatch({"key": "bge-m3"}, {"picture_match": bad}, lambda *a: called.append(a), "text")
    assert not called
    with pytest.raises(pm.PictureMatchError, match="no tune"):
        pm.dispatch({"key": "bge-m3"}, {"picture_match": dict(cfg, tune=[])}, fake_backend(corpus), "text")
    leaked = copy.deepcopy(cfg["tune"])
    leaked[0]["split"] = "holdout"
    with pytest.raises(pm.PictureMatchError, match="leaked holdout"):
        pm.dispatch({"key": "bge-m3"}, {"picture_match": dict(cfg, tune=leaked)}, fake_backend(corpus), "text")
    for tower in (None, "image"):
        with pytest.raises(pm.PictureMatchError):
            pm.dispatch({"key": "bge-m3"}, {"picture_match": cfg}, fake_backend(corpus), tower)
    # CLIP's image-embed model exposes its own text tower; it is not BGE.
    got, _ = pm.dispatch({"key": "clip-vit-b-32"}, {"picture_match": cfg}, fake_backend(corpus), "image")
    assert got["provenance"]["text_model"] == "clip-vit-b-32"


def test_dispatch_all_modalities_and_fixed_fit(monkeypatch):
    monkeypatch.setattr(pm, "materialize_raster", fake_materialize)
    corpus = small_corpus()
    for mode, tower, key in (
        ("text", "text", "bge-m3"),
        ("image", "image", "clip-vit-b-32"),
        ("combined", "image", "clip-vit-b-32"),
    ):
        cfg = config(corpus, mode=mode)
        handle = {"key": key}
        result, reference = pm.dispatch(handle, {"picture_match": cfg}, fake_backend(corpus), tower)
        assert "reference" not in result  # the runtime wraps the separate reference once
        assert reference["split"] == "holdout"
        assert result["tune_fit"]["threshold"] == 1.0
        assert result["accepted"] and result["correct_accept"]
        assert result["provenance"]["mode"] == mode
        assert result["provenance"]["text_model"] == (key if mode in {"text", "combined"} else None)
        assert result["provenance"]["image_model"] == (key if mode in {"image", "combined"} else None)
        assert not result["provenance"]["synthetic_scores"]
        first = result["lattice"], result["rank"], result["tune_fit"]
        second, _ = pm.dispatch(handle, {"picture_match": cfg}, fake_backend(corpus), tower)
        assert (second["lattice"], second["rank"], second["tune_fit"]) == first
        assert len(handle["_picture_match_index_cache"]) == 1
        json.dumps(result, allow_nan=False)


def test_unknown_holdout_never_joins_known_ranking(monkeypatch):
    monkeypatch.setattr(pm, "materialize_raster", fake_materialize)
    corpus = small_corpus()
    item = next(i for i in pm.build_items(corpus) if i["tags"]["split"] == "holdout" and i["tags"]["kind"] == "unknown")
    cfg = config(corpus, item)
    result, ref = pm.dispatch({"key": "bge-m3"}, {"picture_match": cfg}, fake_backend(corpus), "text")
    assert result["rank"] is None and result["rr"] == 0
    assert ref["answer"] is None and not result["accepted"] and result["false_accept"] is False
    # Fit thresholds are frozen state; an unknown response cannot change them.
    before = copy.deepcopy(result["tune_fit"])
    pm.dispatch({"key": "bge-m3"}, {"picture_match": cfg}, fake_backend(corpus), "text")
    assert result["tune_fit"] == before


def test_actual_text_and_image_embeddings_with_exact_query_exclusion(monkeypatch):
    monkeypatch.setattr(pm, "materialize_raster", fake_materialize)
    corpus = small_corpus()

    def backend(params, kind):
        if kind == "text":
            return {"texts": [[1.0, 0.0]], "dim": 2}
        source = Path(params["path"]).read_text()
        return {"images": [[1.0, 0.0] if 'stroke-width="5"' in source else [0.0, 1.0]], "dim": 2}

    index = pm._CorpusIndex(corpus, "image", backend)
    query = corpus["concepts"][0]["renders"][0]["svg"]
    scores = index.lattice({"svg": query})
    # The exact outline is excluded; this test would score one against its own reference.
    # References other than the queried concept remain eligible and can be similar.
    expected = [0.0] + [0.5**0.5] * (len(scores) - 1)
    assert scores == pytest.approx(expected)
    assert scores[0] == 0.0
    with pytest.raises(pm.PictureMatchError, match="inline SVG"):
        index.image({})
    index = pm._CorpusIndex(corpus, "combined", backend)
    scores = index.lattice({"text": corpus["concepts"][0]["description"], "svg": query}, text_weight=0.25)
    assert len(scores) == 4 and all(math.isfinite(s) for s in scores)
    assert index.calls > 4
    first = [True]

    def changing(params, kind):
        result = backend(params, kind)
        if first[0]:
            return result
        return {"images": [[1.0, 0.0, 0.0]], "dim": 3}

    index = pm._CorpusIndex(corpus, "image", changing)
    first[0] = False
    with pytest.raises(pm.PictureMatchError, match="inconsistent dimensions"):
        index._one("svg", '<svg xmlns="http://www.w3.org/2000/svg"/>')
    with pytest.raises(pm.PictureMatchError):
        pm.vector([0.0, 0.0])


def record(scores, target=0, split="tune"):
    return {"scores": scores, "target": target, "split": split}


def test_thresholds_ties_abstention_and_holdout_guard():
    right = record([0.9, 0.2])
    wrong = record([0.8, 0.85])
    unknown = record([0.3, 0.2], None)
    assert pm._accepted(right, 0.9, 0.7)
    assert pm._accepted(right, 0.9, 0.5)
    assert not pm._accepted(wrong, 0.86)
    assert pm._top(wrong) == 1
    curve = pm.threshold_curve([right, wrong, unknown])
    assert [r["threshold"] for r in curve] == [-math.inf, 0.3, 0.85, 0.9, math.inf]
    fit = pm.fit_threshold([right, unknown])
    assert fit["unknown_false_accept"] == 0 and fit["feasible"]
    reject = pm.fit_threshold([record([0, 0]), record([1, 0], None)], max_unknown_far=0, min_coverage=1)
    assert math.isinf(reject["threshold"]) and not reject["feasible"]
    assert pm.wire_float(reject["threshold"]) == "+inf"
    with pytest.raises(pm.PictureMatchError, match="only be fitted"):
        pm.fit_threshold([record([1, 0.5], split="holdout"), unknown])
    with pytest.raises(pm.PictureMatchError, match="known and adjudicated"):
        pm.fit_threshold([right, wrong])
    with pytest.raises(pm.PictureMatchError, match="limits"):
        pm.fit_threshold([right, unknown], min_coverage=2)


def test_holdout_metrics_rank_only_known_and_unknown_abstain_independently():
    items = [
        {"id": "right", "tags": {"split": "holdout"}, "reference": {"answer": 0}},
        {"id": "third", "tags": {"split": "holdout"}, "reference": {"answer": 1}},
        {"id": "unknown", "tags": {"split": "holdout", "kind": "unknown"}, "reference": {"answer": None}},
        {"id": "train", "tags": {"split": "tune"}, "reference": {"answer": 0}},
    ]
    outputs = [
        ({"lattice": [1, 0], "threshold": 0.5}, None),
        ({"lattice": [1, 0.8], "threshold": 0.5}, None),
        ({"lattice": [0.1, 0.2], "threshold": 0.5}, None),
        ({"lattice": [0, 1], "threshold": 0.5}, None),
    ]
    for name, expected, count in (
        ("holdout_mrr", 0.75, 2),
        ("holdout_hit_at_1", 0.5, 2),
        ("holdout_hit_at_3", 1, 2),
        ("holdout_false_accept", 0, 1),
        ("holdout_abstention", 1 / 3, 3),
        ("holdout_coverage", 1, 2),
    ):
        result = metrics.summarise(name, items, outputs)
        assert result["value"] == pytest.approx(expected) and result["n"] == count
    assert metrics.METRICS["holdout_mrr"].better == "higher"
    assert metrics.METRICS["holdout_false_accept"].better == "lower"
    assert metrics.summarise("holdout_mrr", items, [({"error": True}, "failed"), *outputs[1:]])["n"] == 1


def test_generic_payload_and_spec_regressions(tmp_path):
    spec = core.load_spec("picture-match")
    assert spec.dataset == "picture-match"
    assert {c.model for c in spec.candidates} == {"bge-m3", "clip-vit-b-32", "clip-vit-bigg"}
    assert {c.params["picture_match_mode"] for c in spec.candidates} == {"text", "image", "combined"}
    combined = [c for c in spec.candidates if c.params["picture_match_mode"] == "combined"]
    assert all(c.params["picture_match_text_model"] == c.model for c in combined)
    assert spec.candidates[0].name in {c["name"] for c in spec.to_json()["candidates"]}
    raw = {
        "name": "normal",
        "question": "ordinary",
        "role": "text-embed",
        "dataset": "x",
        "metrics": ["latency_s"],
        "candidates": [{"name": "x", "model": "bge-m3", "params": {"texts": ["candidate"]}}],
    }
    ordinary = core.parse_spec(raw)
    assert core.candidate_role(ordinary, ordinary.candidates[0]) == "text-embed"
    assert core.job_params(ordinary, ordinary.candidates[0], {"input": {"texts": ["input"]}}) == {"texts": ["input"]}
    with pytest.raises(core.EvalError, match="image/combined"):
        core.parse_spec(
            {**raw, "candidates": [{"name": "bad", "model": "bge-m3", "params": {"picture_match_mode": "combined"}}]}
        )
    normal_source = core.expand_params({"texts": ["one"]})
    assert normal_source == {"texts": ["one"]}


def test_runtime_hooks_keep_embedding_contract_and_preserve_reference(monkeypatch):
    calls = []

    def dispatch(handle, params, embed, tower):
        calls.append((handle, params, embed, tower))
        return {"lattice": [1.0]}, {"answer": 0, "split": "holdout", "kind": "known"}

    monkeypatch.setattr(pm, "dispatch", dispatch)
    params = {"picture_match": {"protocol": "picture-match-v1", "mode": "text"}}
    result = llamaembed.run({"key": "bge-m3"}, params)
    assert result == {"lattice": [1.0], "reference": {"answer": 0, "split": "holdout", "kind": "known"}}
    assert calls[-1][3] == "text" and callable(calls[-1][2])
    with pytest.raises(RunError, match="unknown params"):
        llamaembed.run({}, {"texts": ["a"], "unknown": True})
    import sys
    import types

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    result = clip.run({"key": "clip-vit-b-32"}, {"picture_match": {"protocol": "picture-match-v1", "mode": "image"}})
    assert result["reference"]["answer"] == 0 and calls[-1][3] == "image"
    assert callable(calls[-1][2])


def test_delegated_text_model_is_explicit_and_provenance_returned(monkeypatch):
    import strata_models_client as client

    presented = []
    monkeypatch.setattr(
        client,
        "run_with_provenance",
        lambda role, params, app, priority, model: (
            presented.append((role, params, app, priority, model))
            or ({"vectors": [[1.0, 0.0]]}, {"model": model, "job_id": 123})
        ),
    )
    monkeypatch.setenv("STRATAMODELS_DATABASE_URL", "")
    from stratamodels.runtimes import delegate

    fn, release = delegate.caller("bge-m3", "", via="service", role="text-embed")
    result = fn({"texts": ["test"]})
    release()
    assert presented == [("text-embed", {"texts": ["test"]}, "evals", "low", "bge-m3")]
    assert result["picture_match_text_job"] == {"model": "bge-m3", "job_id": 123}


def test_optional_delegated_combined_and_release(monkeypatch):
    corpus = small_corpus()
    monkeypatch.setattr(pm, "materialize_raster", fake_materialize)
    released = []
    seen = []

    def caller(model, folder, via, role):
        seen.append((model, folder, via, role))
        return lambda p: {
            "vectors": [[1.0, 0.0, 0.0, 0.0]],
            "picture_match_text_job": {"model": model, "job_id": 42},
        }, lambda: released.append(model)

    from stratamodels.runtimes import delegate

    monkeypatch.setattr(delegate, "caller", caller)
    cfg = dict(config(corpus, mode="combined"), text_model="bge-m3")
    result, _ = pm.dispatch({"key": "clip-vit-b-32"}, {"picture_match": cfg}, fake_backend(corpus), "image")
    assert seen[0] == ("bge-m3", "", "service", "text-embed")
    assert result["provenance"]["text_jobs"] == [{"model": "bge-m3", "job_id": 42}]
    assert released == ["bge-m3"]


def test_script_builds_and_checks_artifacts(tmp_path):
    import importlib.util

    module_path = ROOT / "scripts/evals/picture_match.py"
    spec = importlib.util.spec_from_file_location("picture_match_command", module_path)
    script = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(script)
    assert script.main(["build", "--out", str(tmp_path)]) == 0
    assert script.main(["check", "--out", str(tmp_path)]) == 0
    digest = (tmp_path / "manifest.json").read_bytes()
    assert script.main(["build", "--out", str(tmp_path), "--check"]) == 0
    assert (tmp_path / "manifest.json").read_bytes() == digest
