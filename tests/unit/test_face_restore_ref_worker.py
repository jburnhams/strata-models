"""Unit tests for the `face-restore-ref` venv-worker (`src/stratamodels/workers/face_restore_ref.py`)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types

import pytest
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORKERS = os.path.join(ROOT, "src", "stratamodels", "workers")


def _load_worker():
    if WORKERS not in sys.path:
        sys.path.insert(0, WORKERS)
    spec = importlib.util.spec_from_file_location(
        "face_restore_ref_worker", os.path.join(WORKERS, "face_restore_ref.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["face_restore_ref_worker"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_c5_blend_evidence_mask_and_c2pa_provenance(tmp_path):
    w = _load_worker()
    w.load({"name": "face-restore-c5-blend", "options": {"engine": "c5-blend"}}, str(tmp_path))

    lq = tmp_path / "lq.png"
    ref1 = tmp_path / "ref1.png"
    ref2 = tmp_path / "ref2.png"
    Image.new("RGB", (512, 512), (90, 90, 90)).save(lq)
    Image.new("RGB", (512, 512), (160, 140, 120)).save(ref1)
    Image.new("RGB", (512, 512), (150, 130, 110)).save(ref2)

    out_png = tmp_path / "out.png"
    res = w.run(
        {
            "path": str(lq),
            "references": [
                {"path": str(ref1), "face_id": 10, "image_id": 100, "weight": 0.6},
                {"path": str(ref2), "face_id": 11, "image_id": 101, "weight": 0.4},
            ],
            "out": str(out_png),
            "max_refs": 1,
        }
    )
    assert res["path"] == str(out_png)
    assert res["evidence_class"] == "identity_supported"
    assert res["references_used"] == 1
    assert os.path.isfile(res["evidence_mask"])
    assert os.path.isfile(res["provenance_path"])

    prov = json.loads(open(res["provenance_path"], encoding="utf8").read())
    assert prov["c2pa"]["action"] == "c2pa.created"
    assert len(prov["c2pa"]["ingredients"]) == 2  # degraded input + 1 ref

    from protocol import ParamError

    for bad in [
        {},
        {"path": str(lq), "references": []},
        {"path": str(lq), "references": [str(tmp_path / "nope.png")]},
        {"path": str(lq), "references": [str(ref1)], "max_refs": 0},
        {"path": str(lq), "references": [str(ref1)], "bogus": 1},
    ]:
        with pytest.raises(ParamError):
            w.run(bad)


def test_ref_ldm_asset_resolution_and_subprocess_invocation(tmp_path, monkeypatch):
    w = _load_worker()
    models_dir = tmp_path / "models"
    repo = models_dir / "src" / "ref-ldm"
    repo.mkdir(parents=True)
    (repo / "inference.py").write_text("# stub\n")
    ckpt = models_dir / "face-restore" / "refldm.ckpt"
    vqgan = models_dir / "face-restore" / "vqgan.ckpt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"ckpt")
    vqgan.write_bytes(b"vqgan")

    w.load(
        {
            "name": "ReF-LDM",
            "options": {
                "engine": "ref-ldm",
                "repo": "src/ref-ldm",
                "checkpoint": "face-restore/refldm.ckpt",
                "vqgan": "face-restore/vqgan.ckpt",
            },
        },
        str(models_dir),
    )

    lq = tmp_path / "lq.png"
    ref = tmp_path / "ref.png"
    Image.new("RGB", (512, 512), (80, 80, 80)).save(lq)
    Image.new("RGB", (512, 512), (120, 120, 120)).save(ref)

    seen_cmds = []

    def fake_run(cmd, cwd=None, capture_output=True, text=True):
        seen_cmds.append((cmd, cwd))
        save_dir = cmd[cmd.index("--save_dir") + 1]
        Image.new("RGB", (512, 512), (110, 110, 110)).save(os.path.join(save_dir, "restored.png"))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(w.subprocess, "run", fake_run)
    res = w.run({"path": str(lq), "references": [str(ref)], "steps": 25, "seed": 7, "out_dir": str(tmp_path / "o")})
    assert res["engine"] == "ref-ldm"
    assert res["evidence_class"] == "identity_supported"
    assert os.path.isfile(res["path"])
    assert len(seen_cmds) == 1
    assert "--ddim_step" in seen_cmds[0][0] and "25" in seen_cmds[0][0]
    assert seen_cmds[0][1] == str(repo)
