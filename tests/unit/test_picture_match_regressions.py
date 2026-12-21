"""Caller-artifact and real runtime-adapter controls; synthetic backends are not quality evidence."""

from __future__ import annotations

import contextlib
import json
import types

import numpy as np
import pytest
from test_picture_match import config, fake_backend, fake_materialize, small_corpus

from stratamodels.evals import picture_match as pm
from stratamodels.runtimes import clip, delegate, llamaembed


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
        result = fake_backend(corpus)({"texts": texts[0]}, "text")
        return np.asarray(result["texts"]), len(texts), 0

    monkeypatch.setattr(llamaembed, "embed", boundary)

    def prepared(payload, _tower="text"):
        vectors, tokens, cut = llamaembed.embed({}, payload["texts"])
        return {"vectors": vectors.tolist(), "tokens": tokens, "cut": cut}

    result, reference = pm.dispatch({"key": "bge-m3"}, {"picture_match": config(corpus)}, prepared, "text")
    assert result["rank"] == reference["answer"] + 1 and reference["split"] == "holdout"
    assert calls and all(isinstance(texts, list) for texts in calls)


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


def test_delegate_text_binding_forwards_explicit_model(monkeypatch):
    monkeypatch.setattr(delegate, "_as_job", lambda _key: True)
    client = types.ModuleType("strata_models_client")
    client.run_with_provenance = lambda role, payload, app, priority, model=None: (
        {"vectors": [[1.0]]},
        {"role": role, "model": model, "payload": payload},
    )
    client.run = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("non-embed run must not be used"))
    monkeypatch.setitem(__import__("sys").modules, "strata_models_client", client)
    fn, release = delegate.caller("bge-m3", "unused", role="text-embed")
    result = fn({"texts": ["query"]})
    assert result["picture_match_text_job"]["model"] == "bge-m3"
    assert result["picture_match_text_job"]["role"] == "text-embed"
    release()
