"""Protocol and reporting controls for the synthetic picture-match testbed.

These tests never claim free-local model quality. Real-model smoke runs are separately
marked in the checked-in evidence and cannot turn these deterministic fixtures into
visual-quality evidence.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from stratamodels.evals import core
from stratamodels.evals import picture_match as pm

ROOT = Path(__file__).resolve().parents[2]


def small_corpus() -> dict:
    return pm.make_corpus([dict(c) for c in pm.CONCEPTS[:4]])


def base_cfg(corpus: dict) -> dict:
    return {
        "protocol": "picture-match-v1",
        "corpus": corpus,
        "corpus_source_sha256": pm.sha(corpus),
        "mode": "text",
        "query": {"text": "bird", "svg": corpus["concepts"][0]["renders"][0]["svg"]},
        "reference": {"answer": 0, "split": "tune", "kind": "known"},
        "tune": [],
        "text_model": "bge-m3",
        "text_weight": 0.5,
        "text_index": "description",
        "max_unknown_far": 0.25,
        "min_coverage": 0.25,
    }


def lattice_item(item_id: str, split: str, target: int | None) -> dict:
    unknown = target is None
    return {
        "id": item_id,
        "input": {"split": split, "query": {"text": item_id, "svg": pm.safe_svg("telescope"), "text_kind": "alias"}},
        "reference": {"answer": target, "concept_id": "bat.animal" if not unknown else None},
        "tags": {
            "split": split,
            "family": item_id,
            "kind": "unknown" if unknown else "known_label",
            "hard_negative": "ambiguous-sense:bat",
        },
    }


def lattice(scores: list[float], threshold: float = 0, target: int | None = 0, split: str = "holdout") -> dict:
    return {
        "scores": scores,
        "threshold": threshold,
        "margin": 0,
        "reference_index": ["bat.animal", "other.animal"] if target is not None else None,
        "target": target,
        "tune_fit": {"threshold": threshold, "margin": 0},
        "provenance": {"lattice_seconds": {"total": 1.0, "rasterization": 0.2}},
        "split": split,
        "rank": 1,
    }


def test_artifact_bundle_is_deterministic_and_pinned(tmp_path, capsys):
    trial = __import__("runpy").run_path(
        str(ROOT / "scripts/evals/picture_match.py"), run_name="picture_match_controls"
    )
    other = tmp_path / "lint"
    assert (
        trial["main"](["build", "--out", str(other)]) == 0
    )  # the synthetic seed: the repo's own artifacts are the v2 corpus
    capsys.readouterr()
    assert trial["main"](["check", "--out", str(other)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["counts_by_split"] == {"holdout": 28, "tune": 16}
    assert (other / "corpus-v1.json").read_bytes() == (pm.canonical(pm.make_corpus()) + "\n").encode()
    manifest = pm.read_manifest(other / "manifest.json")
    assert manifest["n_items"] == 44
    before = (other / "picture-match.jsonl").read_bytes()
    bad = json.loads(before.splitlines()[0])
    bad["reference"]["answer"] = 2
    (other / "picture-match.jsonl").write_text(json.dumps(bad) + "\n" + before.decode().split("\n", 1)[1])
    with pytest.raises(pm.PictureMatchError, match="dataset content"):
        pm.read_manifest(other / "manifest.json")
    broken = json.loads((other / "manifest.json").read_text())
    broken.pop("n_known")
    (other / "manifest.json").write_text(json.dumps(broken))
    with pytest.raises(pm.PictureMatchError):
        pm.read_manifest(other / "manifest.json")
    with pytest.raises(pm.PictureMatchError, match="manifest path"):
        pm.read_manifest(other / "anything")
    with pytest.raises(pm.PictureMatchError, match="unknown versioned"):
        pm.corpus_path("unavailable", str(other / "x"))


def test_supplied_jsonl_is_pinned_and_replay_safe(tmp_path):
    corpus = small_corpus()
    records = [{"record": "corpus", "version": "v1", "seed": corpus["seed"], "source": corpus["source"]}]
    records += [{"record": "concept", **row} for row in corpus["concepts"]]
    records += [{"record": "unknown", **row} for row in corpus["unknowns"]]
    for item in pm.build_items(corpus):
        records.append({"record": "item", "id": item["id"], **item})
    source = tmp_path / "source.jsonl"
    source.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    out = tmp_path / "fixed"
    first = pm.write_supplied_artifacts(source, out)
    original = (out / "picture-match.jsonl").read_bytes()
    assert first["n_items"] == 20
    assert pm.write_supplied_artifacts(source, out)["source_jsonl_sha256"] == pm.sha(source.read_bytes())
    assert (out / "picture-match.jsonl").read_bytes() == original
    with source.open("a") as f:
        f.write("\n")
    with pytest.raises(pm.PictureMatchError, match="source SHA256"):
        pm.write_supplied_artifacts(source, out)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c.pop("schema_version"), "schema"),
        (lambda c: c.update(seed=True), "integer"),
        (lambda c: c.update(concepts=c["concepts"][:2]), "four"),
        (lambda c: c["concepts"][0].update(concept_id=""), "unique"),
        (lambda c: [c["concepts"][i].update(split="holdout") for i in range(4)], "both cohorts"),
        (lambda c: c["concepts"][0].update(aliases="wrong"), "aliases"),
        (lambda c: c["concepts"][0]["renders"][0].update(sha256="wrong"), "hash"),
        (lambda c: c["unknowns"][0].pop("adjudication"), "adjudication"),
    ],
)
def test_corpus_validation_rejects_tampering(mutate, match):
    corpus = small_corpus()
    mutate(corpus)
    for group in (corpus.get("concepts", []), corpus.get("unknowns", [])):
        for row in group:
            if row.get("source_sha256") is not None:
                row["source_sha256"] = pm.sha({k: v for k, v in row.items() if k != "source_sha256"})
    with pytest.raises(pm.PictureMatchError, match=match):
        pm.validate_corpus(corpus)


def test_split_and_query_metadata_validation():
    corpus = small_corpus()
    with pytest.raises(pm.PictureMatchError):
        pm.split_concepts(["one"], 1)
    leaked = copy.deepcopy(corpus["concepts"])
    leaked[0]["split"], leaked[1]["split"] = "tune", "holdout"
    leaked[1]["aliases"] = [leaked[0]["concept_id"]]
    assert pm.no_leaking_concepts(leaked)
    items = pm.build_dataset(corpus)
    assert len(items) == 20
    with pytest.raises(pm.PictureMatchError, match="duplicate"):
        pm.validate_items([*items, copy.deepcopy(items[0])], corpus)
    for transform, message in (
        (lambda i: i["tags"].update(kind="unknown"), "unknown"),
        (lambda i: i["reference"].update(answer=True), "known"),
        (lambda i: i["tags"].update(family="not-a-concept"), "mismatch"),
        (lambda i: i.update(id="!invalid"), "safe"),
        (lambda i: i["input"].update(split="not-a-split"), "split"),
        (lambda i: i["input"].update(query={}), "needs text"),
    ):
        broken = copy.deepcopy(items)
        transform(broken[0])
        with pytest.raises(pm.PictureMatchError, match=message):
            pm.validate_items(broken, corpus)
    leaked = copy.deepcopy(items)
    held = next(row for row in leaked if row["tags"]["split"] == "holdout")
    held["input"]["query"]["text"] = leaked[0]["input"]["query"]["text"]
    with pytest.raises(pm.PictureMatchError, match="used in holdout"):
        pm.validate_items(leaked, corpus)
    with pytest.raises(pm.PictureMatchError, match="drawing"):
        pm.safe_svg("not-a-drawing")


def test_protocol_config_and_all_candidate_registry_bindings():
    manifest = pm.read_manifest(ROOT / "evals/picture-match/manifest.json")
    spec = core.load_spec("picture-match")
    item = json.loads((ROOT / "evals/picture-match/picture-match.jsonl").read_text().splitlines()[0])
    for candidate in spec.candidates:
        prepared = pm.prepare_params(item, candidate.params, str(ROOT / "evals/picture-match"))
        cfg = prepared["picture_match"]
        assert cfg["mode"] in pm.MODES
        assert cfg["text_model"] in {"bge-m3", "clip-vit-b-32", "clip-vit-bigg"}
        assert cfg["corpus_source_sha256"] == manifest["source_sha256"]
        assert all(row["split"] == "tune" for row in pm._resolve(cfg["corpus_ref"])[1])
        assert "tune" not in cfg and "corpus" not in cfg  # the job carries a reference, not megabytes
        assert pm._resolve(cfg["corpus_ref"])[1]
    with pytest.raises(pm.PictureMatchError, match="prepared"):
        pm.dispatch({}, {}, lambda *_: {"vectors": [[1]]}, "image")
    with pytest.raises(pm.PictureMatchError, match="corpus"):
        pm.prepare_params(item, {}, str(ROOT))
    bad = dict(next(c for c in spec.candidates if c.name == "bge-match").params)
    bad["picture_match_sha256"] = "wrong"
    with pytest.raises(pm.PictureMatchError, match="SHA"):
        pm.prepare_params(item, bad, str(ROOT / "evals/picture-match"))


def test_dispatch_preserves_image_text_modes_and_ordinary_embed_contract(monkeypatch):
    corpus = small_corpus()
    rows = pm.build_items(corpus)
    tune = [
        {"query": row["input"]["query"], "target": row["reference"]["answer"], "split": "tune"}
        for row in rows
        if row["tags"]["split"] == "tune"
    ]

    def backend(payload, kind="text"):
        source = payload["texts"][0] if "texts" in payload else payload["path"]
        total = len(corpus["concepts"])
        if source in corpus["unknowns"][0]["svg"] or source == corpus["unknowns"][0]["text"]:
            return {"vectors": [[0.1] * total]}
        index = next(
            (
                i
                for i, row in enumerate(corpus["concepts"])
                if source in row["description"] or source in [r["svg"] for r in row["renders"]]
            ),
            0,
        )
        return {"vectors": [[float(i == index) for i in range(total)]], "dim": total}

    for mode, tower in (("text", "text"), ("image", "image"), ("combined", "image")):
        monkeypatch.setattr(pm, "materialize_raster", lambda svg, root: svg)
        item = next(row for row in rows if row["tags"]["split"] == "tune" and row["tags"]["kind"] == "known_combined")
        cfg = base_cfg(corpus) | {
            "mode": mode,
            "query": item["input"]["query"],
            "reference": {**item["reference"], "split": "tune"},
            "tune": tune,
            "text_model": "bge-m3" if mode == "text" else "clip-vit-b-32",
        }
        got, ref = pm.dispatch(
            {"key": "bge-m3" if mode == "text" else "clip-vit-b-32"}, {"picture_match": cfg}, backend, tower
        )
        assert got["provenance"]["synthetic_scores"] is False
        assert ref["concept_id"] == item["reference"]["concept_id"]
        assert len(got["lattice"]) == 4
        json.dumps(got, allow_nan=False)


def test_embedding_shape_lattice_and_threshold_errors(tmp_path):
    with pytest.raises(pm.PictureMatchError, match="object"):
        pm.result_vector(None)
    with pytest.raises(pm.PictureMatchError, match="vectors"):
        pm.result_vector({"other": [1]})
    with pytest.raises(pm.PictureMatchError, match="malformed"):
        pm.result_vector({"vectors": [[0]]})
    with pytest.raises(pm.PictureMatchError, match="one vector"):
        pm.result_vector({"vectors": [[1], [2]]})
    with pytest.raises(pm.PictureMatchError, match="no reference"):
        pm.mean_vectors([], "test")
    corpus = small_corpus()
    with pytest.raises(pm.PictureMatchError, match="mode"):
        pm._CorpusIndex(corpus, "wrong", lambda *_: {"vectors": [[1]]})
    with pytest.raises(pm.PictureMatchError, match="explicit text"):
        pm._CorpusIndex(corpus, "text", lambda *_: {"vectors": [[1]]}, text_model="")
    with pytest.raises(pm.PictureMatchError, match="reference field"):
        pm._CorpusIndex(corpus, "text", lambda *_: {"vectors": [[1]]}, text_index="wrong")
    index = pm._CorpusIndex(corpus, "text", lambda payload, kind: {"vectors": [[1, 0]]}, text_model="bge-m3")
    assert index.text("a").shape == (2,)
    assert index.text("a").tolist() == [1, 0]
    with pytest.raises(pm.PictureMatchError, match="SVG"):
        index.image([])
    with pytest.raises(pm.PictureMatchError, match="weight"):
        index.lattice({"text": "a"}, text_weight=4)
    with pytest.raises(pm.PictureMatchError, match="fitted"):
        pm.evaluate(index, {"text": "a"}, 0, "holdout")
    with pytest.raises(pm.PictureMatchError, match="target"):
        pm.evaluate(index, {"text": "a"}, 0, "tune", "unknown")
    with pytest.raises(pm.PictureMatchError, match="outside"):
        pm.evaluate(index, {"text": "a"}, 8, "tune")
    with pytest.raises(pm.PictureMatchError, match="NaN"):
        pm.wire_float(math.nan)
    with pytest.raises(pm.PictureMatchError, match="NaN"):
        pm.threshold_number(float("nan"))
    with pytest.raises(pm.PictureMatchError, match="bounded"):
        pm.checked_svg("<!--")


def test_threshold_frozen_for_holdout_and_unknowns_separate():
    rows = [
        {"scores": [0.9, 0.1], "target": 0, "split": "tune"},
        {"scores": [0.8, 0.2], "target": 0, "split": "tune"},
        {"scores": [0.7, 0.0], "target": None, "split": "tune"},
    ]
    fit = pm.fit_threshold(rows)
    assert fit["feasible"]
    assert fit["threshold"] != 0.3
    assert fit["n_tune_unknown"] == 1
    with pytest.raises(pm.PictureMatchError):
        pm.fit_threshold(rows[:2])
    with pytest.raises(pm.PictureMatchError, match="only"):
        pm.fit_threshold([{**rows[0], "split": "holdout"}])
    with pytest.raises(pm.PictureMatchError, match="limits"):
        pm.fit_threshold(rows, max_unknown_far=2)
    assert pm.ordered_rank([1, 1], None) is None
    assert pm.ordered_rank([1, 1], 1) == 2
    assert not pm._accepted({"scores": [0, 0]}, 1)
    assert pm._accepted({"scores": []}, 1) is False
    good = pm._outcome(lattice_item("good", "holdout", 0), (lattice([0.9, 0.1], 0.7), None))
    miss = pm._outcome(lattice_item("miss", "holdout", 0), (lattice([0.1, 0.9], 0.7), None))
    reject = pm._outcome(lattice_item("reject", "holdout", 0), (lattice([0.6, 0.1], 0.7), None))
    unknown = pm._outcome(lattice_item("unknown", "holdout", None), (lattice([0.9, 0.1], 0.7, None), None))
    failed = pm._outcome(lattice_item("error", "holdout", 0), (None, "boom"))
    missing = pm._outcome(lattice_item("absent", "holdout", 0), None)
    assert (good["correct"], miss["wrong"], reject["accepted"], unknown["unknown_far"]) == (True, True, False, True)
    assert missing["error"] == "output absent"
    assert failed["error"] == "boom"


def test_structured_discriminant_report_counts_execution_and_comparisons():
    items = [
        lattice_item(name, "holdout", target)
        for name, target in (("good", 0), ("wrong", 0), ("reject", 0), ("unknown", None), ("failed", 0), ("absent", 0))
    ]
    outputs = [
        (lattice([0.9, 0.1], 0.7), None),
        (lattice([0.1, 0.9], 0.7), None),
        (lattice([0.6, 0.1], 0.7), None),
        (lattice([0.9, 0.1], 0.7, None), None),
        (None, "backend failed"),
        None,
    ]
    report = pm.discriminant_report(items, outputs)
    assert report["execution"] == {"complete": 4, "failed": 2, "total": 6}
    assert report["error_types"] == {"wrong_accept": 1, "abstained_miss": 1, "unknown_false_accept": 1}
    assert report["holdout"]["kind"]["unknown"]["n"] == 1
    assert report["holdout"]["variant"]["alias"]["n"] == 6
    assert "nllb-200-clip" not in json.dumps(report)
    baseline = [*outputs]
    baseline[0] = (lattice([0.1, 0.9], 0.7), None)
    compared = pm.discriminant_report(items, outputs, baseline)
    assert compared["paired_vs_text_baseline"]["correct_accept_wins"] == 1
    assert compared["paired_metrics_vs_baseline"]["holdout"]["all"]["n_paired"] == 4
    compared = pm.discriminant_report(items, [None, *baseline[1:]])
    assert compared["execution"]["failed"] == 3


def test_profile_metrics_known_and_denominator_semantics():
    metrics = {metric.name: metric for metric in pm.profile_metrics()}
    assert len(metrics) == 16
    item = lattice_item("known", "holdout", 0)
    unknown = lattice_item("unknown", "holdout", None)
    assert metrics["holdout_mrr"].score(item, {"lattice": [0.2, 0.8], "decision": {"threshold": 0.2}}) == 0.5
    assert metrics["holdout_mrr"].score(unknown, {"lattice": [0.8, 0.2]}) is None
    assert metrics["holdout_mrr"].score(item, None, "failure") is None
    assert metrics["holdout_false_accept"].score(unknown, {"lattice": [0.8, 0.2], "decision": {"threshold": 0.2}}) == 1
    assert metrics["holdout_false_accept"].score(item, {"lattice": [0.8, 0.2], "decision": {"threshold": 0.2}}) is None
