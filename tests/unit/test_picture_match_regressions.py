"""Caller-artifact and real runtime-adapter controls; synthetic backends are not quality evidence."""

from __future__ import annotations

import contextlib
import json
import types
from pathlib import Path

import numpy as np
import pytest
from test_picture_match import config, fake_backend, fake_materialize, small_corpus

from stratamodels.evals import core
from stratamodels.evals import picture_match as pm
from stratamodels.runtimes import clip, llamaembed

ROOT = Path(__file__).resolve().parents[2]


def test_caller_jsonl_default_cohorts_and_replay_guards(tmp_path):
    def concept(cid, split, label):
        return {
            "record": "concept",
            "concept_id": cid,
            "label": label,
            "description": f"An illustration of {label}",
            "aliases": [label],
            "renders": [
                {
                    "render_id": "one",
                    "svg": f'<svg width="256" height="256"><circle cx="{len(cid)}" cy="{len(label)}" r="9"/></svg>',
                }
            ],
            "split": split,
        }

    rows = [
        dict(pm.SOURCE, record="corpus", seed=23),
        concept("tune.one", "tune", "one"),
        concept("tune.two", "tune", "two"),
        concept("held.one", "holdout", "three"),
        concept("held.two", "holdout", "four"),
        {
            "record": "unknown",
            "unknown_id": "holdout.unrepresented",
            "renders": [{"render_id": "one", "svg": "<svg><path d='M 0 0'/></svg>"}],
            "adjudication": {"reviewer": "control"},
            "tags": {"split": "holdout"},
        },
    ]
    for known in (True, False):
        for concept_id, split in (("tune.one", "tune"), ("held.one", "holdout")):
            rows.append(
                {
                    "record": "item",
                    "item_id": f"{concept_id}.{'known' if known else 'unknown'}",
                    "concept_id": concept_id if known else None,
                    "unknown_id": None if known else "holdout.unrepresented",
                    "query": {
                        "text": f"{split} unique {known}",
                        "svg": f"<svg><path d='M {len(rows)} {len(rows)}'/></svg>",
                        "image_kind": "outline",
                    },
                    "tags": {"split": split},
                }
            )
    source = tmp_path / "sample.trial.jsonl"
    source.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
    out = tmp_path / "out"
    manifest = pm.write_supplied_artifacts(source, out)
    expected = {
        split: sum(row.get("tags", {}).get("split") == split for row in rows if row["record"] == "item")
        for split in ("tune", "holdout")
    }
    assert manifest["counts_by_split"] == expected
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert pm.write_supplied_artifacts(source, out) == manifest
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
    source.write_text(source.read_text() + "\n", encoding="utf-8")
    with pytest.raises(pm.PictureMatchError, match="source SHA256 mismatch"):
        pm.write_supplied_artifacts(source, out)
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}


def test_llama_picture_match_uses_two_argument_embed(monkeypatch):
    monkeypatch.setattr(pm, "materialize_raster", fake_materialize)
    corpus = small_corpus()
    calls = []

    def boundary(_handle, texts):
        calls.append(list(texts))
        result = fake_backend(corpus)({"texts": list(texts)}, "text")
        return np.asarray(result["texts"]), len(texts), 0

    monkeypatch.setattr(llamaembed, "embed", boundary)
    answer = llamaembed.run({"key": "bge-m3"}, {"picture_match": config(corpus)})
    assert answer["rank"] == 1 and answer["reference"]["split"] == "holdout"
    assert calls and all(isinstance(texts, list) and len(texts) > 0 for texts in calls)


def test_clip_picture_match_text_and_image_adapters(monkeypatch):
    monkeypatch.setattr(pm, "materialize_raster", fake_materialize)
    corpus = small_corpus()
    original = config(corpus, mode="combined")
    torch = types.ModuleType("torch")
    torch.no_grad = contextlib.nullcontext

    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values)

        def to(self, _device):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.values

        @property
        def shape(self):
            return self.values.shape

    torch.nn = types.SimpleNamespace(functional=types.SimpleNamespace(normalize=lambda tensor, dim: tensor))
    monkeypatch.setitem(__import__("sys").modules, "torch", torch)
    texts = lambda values: fake_backend(corpus)({"texts": values[0]}, "text")["texts"]
    monkeypatch.setattr(clip, "_read_rgb", lambda path: path)
    monkeypatch.setattr(
        clip,
        "_encode_images",
        lambda _h, images, _resize: np.asarray(
            [fake_backend(corpus)({"path": path}, "svg")["images"][0] for path in images]
        ),
    )
    handle = {
        "key": "clip-vit-b-32",
        "model": types.SimpleNamespace(encode_text=lambda tokens: Tensor(texts(tokens.values))),
        "tok": lambda values: Tensor(values),
        "dev": "cpu",
    }
    actual = clip.run(handle, {"picture_match": original})
    expected, reference = pm.dispatch(dict(handle), {"picture_match": original}, fake_backend(corpus), "image")
    assert actual == dict(expected, reference=reference)
    assert actual["correct_accept"] and actual["reference"]["split"] == "holdout"


def test_write_spec_names_every_candidate_and_the_minimum_effect(tmp_path):
    manifest = pm.read_manifest(ROOT / "evals/picture-match/manifest.json")
    target = tmp_path / "picture-match.toml"
    pm.write_spec(manifest, target)
    text = target.read_text()
    assert text.count("[[candidates]]") >= 5 and 'dataset = "picture-match"' in text
    assert "tune_mrr" in text and "holdout_hit_at_3" in text and "latency_s" in text


def test_materialize_raster_renders_once_and_is_content_addressed(tmp_path):
    pm.materialize_raster.cache_clear()
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8" fill="#000"/></svg>'
    first = Path(pm.materialize_raster(svg, str(tmp_path / "r")))
    assert first.is_file() and first.read_bytes().startswith(b"\x89PNG")
    assert Path(pm.materialize_raster(svg, str(tmp_path / "r"))) == first
    assert pm.renderer_provenance()["local_only"] is True


@pytest.mark.parametrize(
    ("svg", "message"),
    [
        (None, "bounded inline SVG"),
        ("<svg><!-- c --></svg>", "declarations, comments"),
        ("<svg><rect></svg>", "invalid inline SVG"),
        ("<svg><text>x</text></svg>", "only shape elements"),
        ('<svg><rect onclick="x()"/></svg>', "scripts and external"),
        ('<svg><rect href="http://x"/></svg>', "scripts and external"),
    ],
)
def test_checked_svg_rejects_unsafe_drawings(svg, message):
    with pytest.raises(pm.PictureMatchError, match=message):
        pm.checked_svg(svg)


def test_corpus_and_drawing_inputs_are_validated():
    with pytest.raises(pm.PictureMatchError, match="unknown synthetic drawing"):
        pm.safe_svg("not-a-shape")
    with pytest.raises(pm.PictureMatchError, match="label and description"):
        pm.make_corpus([{"concept_id": f"c{i}", "label": "", "description": ""} for i in range(4)])
    with pytest.raises(pm.PictureMatchError, match="at least four"):
        pm.split_concepts(["a", "b"], 1)


def test_manifest_reader_rejects_tampering(tmp_path):
    corpus = small_corpus()
    pm.write_supplied_artifacts  # noqa: B018 - the public builder is covered elsewhere; this exercises the reader
    out = tmp_path / "out"
    out.mkdir()
    for name in ("manifest.json", "corpus-v2.json", "picture-match.jsonl"):
        (out / name).write_bytes((ROOT / "evals/picture-match" / name).read_bytes())
    assert pm.read_manifest(out / "manifest.json")["dataset"] == "picture-match"
    with pytest.raises(pm.PictureMatchError, match="must name manifest.json"):
        pm.read_manifest(out / "corpus-v2.json")
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["schema_version"] = "other"
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(pm.PictureMatchError, match="unsupported manifest"):
        pm.read_manifest(out / "manifest.json")
    assert corpus  # the small corpus builder stays usable beside the pinned one


def test_prepare_params_validates_mode_weight_and_split():
    corpus = small_corpus()
    item = next(i for i in pm.build_items(corpus) if i["tags"]["split"] == "holdout" and i["tags"]["kind"] != "unknown")
    base = {"picture_match_corpus": None, "picture_match_text_weight": 0.5}
    with pytest.raises(Exception, match="mode is text, image, or combined|corpus|SHA"):
        pm.prepare_params(item, {**base, "picture_match_mode": "bogus"}, pm.sha(corpus))
    with pytest.raises(pm.PictureMatchError, match="config|mode is text, image or combined"):
        pm.config_for(corpus, "bogus", pm.sha(corpus), {}, [])
    assert pm.config_for(corpus, "text", pm.sha(corpus), {}, [])["protocol"] == "picture-match-v1"


def _caller_rows():
    def concept(cid, split, label):
        return {
            "record": "concept",
            "concept_id": cid,
            "label": label,
            "description": f"An illustration of {label}",
            "aliases": [label],
            "renders": [
                {
                    "render_id": "one",
                    "svg": f'<svg width="9"><circle cx="{sum(map(ord, cid)) % 97}" cy="1" r="9"/></svg>',
                }
            ],
            "split": split,
        }

    return [
        dict(pm.SOURCE, record="corpus", seed=23),
        concept("tune.one", "tune", "one"),
        concept("tune.two", "tune", "two"),
        concept("held.one", "holdout", "three"),
        concept("held.two", "holdout", "four"),
        {
            "record": "unknown",
            "unknown_id": "u1",
            "renders": [{"render_id": "one", "svg": "<svg><path d='M 0 0'/></svg>"}],
            "adjudication": {"reviewer": "control"},
            "tags": {"split": "holdout"},
        },
        {
            "record": "item",
            "item_id": "q1",
            "concept_id": "tune.one",
            "query": {"text": "t", "svg": "<svg><path d='M 1 1'/></svg>", "image_kind": "outline"},
            "tags": {"split": "tune"},
        },
    ]


def _write_rows(tmp_path, rows):
    source = tmp_path / "s.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return source


def _item(rows):
    return rows[-1]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r.insert(1, {"record": "bogus"}), "JSONL needs one corpus header"),
        (lambda r: r.__setitem__(0, {"record": "concept"}), "JSONL needs one corpus header|versioned corpus header"),
        (lambda r: r[1].update(label=""), "a caller concept requires"),
        (lambda r: _item(r).update(query={"text": "", "svg": ""}), "requires both text and inline SVG"),
        (lambda r: _item(r).update(concept_id="nope"), "not a pinned concept"),
        (lambda r: _item(r).update(concept_id=None, unknown_id="missing"), "adjudicated unrepresented id"),
        (lambda r: r.append(dict(_item(r))), "duplicate query id"),
    ],
)
def test_caller_jsonl_rejects_malformed_rows(tmp_path, mutate, message):
    rows = _caller_rows()
    mutate(rows)
    with pytest.raises(pm.PictureMatchError, match=message):
        pm.write_supplied_artifacts(_write_rows(tmp_path, rows), tmp_path / "out")


def test_caller_jsonl_without_items_needs_the_seed_variants(tmp_path):
    rows = [r for r in _caller_rows() if r["record"] != "item"]
    with pytest.raises(pm.PictureMatchError, match="no items supplied"):
        pm.write_supplied_artifacts(_write_rows(tmp_path, rows), tmp_path / "out")


def _known_item():
    return {
        "id": "q1",
        "input": {"query": {"text_kind": "alias"}},
        "reference": {"concept_id": "c1", "kind": "known", "split": "holdout"},
        "tags": {"split": "holdout", "kind": "known_combined", "family": "c1"},
    }


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (([{}], None, None), "must be"),
        ({"scores": []}, "nonempty numeric"),
        ({"scores": ["a", "b"]}, "nonempty numeric"),
        ({"scores": [1.0, float("inf")], "target": 0, "threshold": 0.5}, "finite"),
        ({"scores": [True, False], "target": 0, "threshold": 0.5}, "numbers, not strings"),
        ({"scores": [0.1, 0.2], "reference_index": ["a"], "target": 0, "threshold": 0.5}, "one concept ID per score"),
        ({"scores": [0.1, 0.2], "target": 5, "threshold": 0.5}, "within its score lattice"),
        ({"scores": [0.1, 0.2], "target": None, "threshold": 0.5}, "disagrees with unknown-name"),
        (
            {"scores": [0.1, 0.2], "reference_index": ["a", "b"], "target": 1, "threshold": 0.5},
            "does not match its labelled concept",
        ),
        ({"scores": [0.1, 0.2], "target": 0}, "frozen threshold"),
    ],
)
def test_a_discriminant_result_is_validated_before_it_is_scored(output, message):
    if isinstance(output, tuple):
        output = output[0]
    with pytest.raises(pm.PictureMatchError, match=message):
        pm._outcome(_known_item(), output)


def test_a_discriminant_cache_row_is_an_output_error_pair():
    with pytest.raises(pm.PictureMatchError, match="output, error"):
        pm._outcome(_known_item(), ({}, None, None))
    row = pm._outcome(_known_item(), ({"scores": [0.9, 0.1], "target": 0, "threshold": 0.5}, None))
    assert row["error"] is None and row["accepted"] is True and row["correct"] is True
    failed = pm._outcome(_known_item(), ({}, "boom"))
    assert failed["error"] == "boom"


def _corpus():
    return small_corpus()


def _refresh(corpus):
    for row in corpus["concepts"]:
        row["source_sha256"] = pm.sha({k: v for k, v in row.items() if k != "source_sha256"})
    return corpus


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.__setitem__("concepts", c["concepts"][:2]), "at least four"),
        (lambda c: c["concepts"][1].__setitem__("concept_id", c["concepts"][0]["concept_id"]), "unique|leaks"),
        (lambda c: c["concepts"][0].__setitem__("split", "other"), "invalid split"),
        (lambda c: c["concepts"][0].__setitem__("renders", []), "no SVG variants"),
        (lambda c: c["concepts"][0]["renders"][0].__setitem__("sha256", "0" * 64), "hash mismatch"),
        (lambda c: c["concepts"][0].__setitem__("description", "changed after hashing"), "source|hash|SHA"),
        (lambda c: c["concepts"][1]["aliases"].append(c["concepts"][0]["aliases"][0]), "source hash mismatch"),
    ],
)
def test_a_corpus_is_validated_before_it_is_used(mutate, message):
    corpus = _corpus()
    mutate(corpus)
    with pytest.raises(pm.PictureMatchError, match=message):
        pm.validate_corpus(corpus)


def test_unknown_controls_are_needed_in_both_cohorts():
    corpus = _corpus()
    items = [i for i in pm.build_items(corpus) if not (i["tags"]["kind"] == "unknown" and i["tags"]["split"] == "tune")]
    with pytest.raises(pm.PictureMatchError, match="unknown controls required"):
        pm.validate_items(items, corpus)


def test_threshold_numbers_accept_infinities_and_refuse_nan():
    assert pm.threshold_number("+inf") == float("inf")
    assert pm.threshold_number("-inf") == float("-inf")
    assert pm.threshold_number("0.25") == 0.25
    with pytest.raises(pm.PictureMatchError, match="NaN"):
        pm.threshold_number("nan")


def _scored_output(scores, threshold=0.5, **extra):
    return {
        "scores": scores,
        "threshold": threshold,
        "reference": {"split": "holdout", "kind": "known", "answer": 0},
    } | extra


@pytest.mark.parametrize(
    ("metric", "scores", "expected"),
    [
        ("correct_accept", [0.9, 0.1], 1.0),
        ("correct_accept", [0.1, 0.9], 0.0),
        ("wrong_accept", [0.1, 0.9], 1.0),
        ("wrong_accept", [0.9, 0.1], 0.0),
        ("mrr", [0.1, 0.9], 0.5),
        ("hit_at_1", [0.9, 0.1], 1.0),
        ("hit_at_3", [0.1, 0.2, 0.9], 1.0),
        ("coverage", [0.9, 0.1], 1.0),
        ("abstention", [0.1, 0.2], 1.0),
    ],
)
def test_the_profile_metrics_score_one_output(metric, scores, expected):
    profile = pm._profile("holdout", metric)
    assert profile({"reference": {}, "tags": {"split": "holdout"}}, _scored_output(scores)) == expected


def test_the_profile_refuses_an_unknown_metric_and_skips_other_splits_and_errors():
    item = {"reference": {}, "tags": {"split": "holdout"}}
    with pytest.raises(pm.PictureMatchError, match="unknown picture-match metric"):
        pm._profile("holdout", "bogus")(item, _scored_output([0.9, 0.1]))
    assert pm._profile("tune", "mrr")(item, _scored_output([0.9, 0.1])) is None
    assert pm._profile("holdout", "mrr")(item, None, error="boom") is None
    assert pm._profile("holdout", "mrr")(item, {"reference": {"split": "holdout"}, "scores": [1.0]}) is None
    unknown = _scored_output([0.9, 0.1]) | {"reference": {"split": "holdout", "kind": "unknown", "answer": None}}
    assert pm._profile("holdout", "false_accept")(item, unknown) == 1.0
    assert pm._profile("holdout", "coverage")(item, unknown) is None
    assert pm._profile("holdout", "mrr")(item, unknown) is None
    known = _scored_output([0.9, 0.1])
    assert pm._profile("holdout", "false_accept")(item, known) is None
    tuned = {"operating_point": {"threshold": 0.95}, "scores": [0.9, 0.1], "reference": {"split": "tune", "answer": 0}}
    assert pm._profile("tune", "coverage")({"tags": {"split": "tune"}}, tuned) == 0.0


def _pinned_prepare(**change):
    spec = core.load_spec("picture-match")
    params = dict(next(c for c in spec.candidates if c.name == "bge-match").params) | change
    item = json.loads((ROOT / "evals/picture-match/picture-match.jsonl").read_text().splitlines()[0])
    return item, params


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"picture_match_mode": "bogus"}, "mode is text, image, or combined"),
        ({"picture_match_text_weight": 1.5}, "fusion weight"),
        ({"picture_match_tune": [{"split": "holdout"}]}, "non-tune tune payload"),
    ],
)
def test_the_pinned_candidate_config_is_validated(change, message):
    item, params = _pinned_prepare(**change)
    with pytest.raises(pm.PictureMatchError, match=message):
        pm.prepare_params(item, params, str(ROOT / "evals/picture-match"))


def test_an_item_with_no_split_is_refused():
    item, params = _pinned_prepare()
    item["tags"] = {key: value for key, value in item["tags"].items() if key != "split"}
    with pytest.raises(pm.PictureMatchError, match="split"):
        pm.prepare_params(item, params, str(ROOT / "evals/picture-match"))


def test_the_private_prepare_wrapper_merges_extra_params():
    item, params = _pinned_prepare()
    merged = pm._prepare_params(item, params, str(ROOT / "evals/picture-match"), {"picture_match_text_weight": 0.25})
    assert merged["picture_match"]["text_weight"] == 0.25


def test_the_manifest_reader_rejects_a_changed_corpus_dataset_or_snapshot(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("manifest.json", "corpus-v2.json", "picture-match.jsonl"):
        (out / name).write_bytes((ROOT / "evals/picture-match" / name).read_bytes())
    manifest = json.loads((out / "manifest.json").read_text())

    def write(**change):
        changed = dict(manifest) | change
        changed.pop("configuration_sha256", None)
        changed["configuration_sha256"] = pm.sha({k: v for k, v in changed.items() if k != "configuration_sha256"})
        (out / "manifest.json").write_text(json.dumps(changed))

    write(source_sha256="0" * 64)
    with pytest.raises(pm.PictureMatchError, match="corpus source SHA mismatch"):
        pm.read_manifest(out / "manifest.json")
    write(dataset="other")
    with pytest.raises(pm.PictureMatchError, match="invalid pinned dataset"):
        pm.read_manifest(out / "manifest.json")
    write(source_snapshot="0" * 64)
    with pytest.raises(pm.PictureMatchError, match="snapshot does not match"):
        pm.read_manifest(out / "manifest.json")


def test_an_index_survives_its_handle_and_uses_the_new_handles_model(monkeypatch):
    """An eval's rungs reload the model between them: the index (a minute of work on a real corpus) must not be rebuilt."""
    pm._KEPT.clear()
    spec = core.load_spec("picture-match")
    candidate = next(c for c in spec.candidates if c.name == "b32-image")
    item = json.loads((ROOT / "evals/picture-match/picture-match.jsonl").read_text().splitlines()[0])
    prepared = pm.prepare_params(item, candidate.params, str(ROOT / "evals/picture-match"))
    calls = {"first": 0, "second": 0}

    def embedder(name):
        def embed(payload, tower="text"):
            calls[name] += 1
            seed = abs(hash(payload.get("path") or payload["texts"][0])) % 2**32
            return {"vectors": [list(np.random.default_rng(seed).normal(size=8))], "dim": 8}

        return embed

    monkeypatch.setattr(pm, "materialize_raster", lambda svg, root: f"{root}/{pm.sha(svg)}.svg")
    first = {"key": "clip-vit-b-32"}
    pm.dispatch(first, prepared, embedder("first"), "image")
    built = calls["first"]
    assert built > 10 and len(pm._KEPT) == 1
    second = {"key": "clip-vit-b-32"}  # the model was unloaded and loaded again: a new handle, empty cache
    pm.dispatch(second, prepared, embedder("second"), "image")
    assert calls["first"] == built  # nothing went through the old handle's model
    assert calls["second"] <= 2  # at most this item's own query, embedded by the new model
    kept = next(iter(pm._KEPT.values()))
    assert kept.embed is None and kept.text_embed is None  # a kept index never holds a model alive
    # a query that is not yet in the index goes through the new handle's model, not the old one's
    other = dict(prepared["picture_match"], query={"text": "a new query", "svg": item["input"]["query"]["svg"] + " "})
    before = (calls["first"], calls["second"])
    third = {"key": "clip-vit-b-32"}
    pm.dispatch(third, {"picture_match": other}, embedder("second"), "image")
    assert calls["first"] == before[0] and calls["second"] == before[1] + 1
    # and the next job on that same handle, with another new query, still has a model to embed it
    again = dict(prepared["picture_match"], query={"text": "another", "svg": item["input"]["query"]["svg"] + "  "})
    pm.dispatch(third, {"picture_match": again}, embedder("second"), "image")
    assert calls["second"] == before[1] + 2
    assert second["_picture_match_index_cache"] and len(pm._KEPT) == 1
    pm._KEPT.clear()
