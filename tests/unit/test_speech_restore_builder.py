"""Unit tests for the `speech-restore-real` dataset builder (`scripts/evals/speech_restore.py`)."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys

import pytest

from stratamodels.evals import core as C

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
_spec = importlib.util.spec_from_file_location(
    "speech_restore", os.path.join(ROOT, "scripts", "evals", "speech_restore.py")
)
assert _spec is not None and _spec.loader is not None
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def test_collect_reels_windows_vhs_priority_filtering_and_determinism(tmp_path, monkeypatch):
    p1 = tmp_path / "reels" / "b_modern"
    p2 = tmp_path / "reels" / "a_vhs"
    p1.mkdir(parents=True)
    p2.mkdir(parents=True)
    (p2 / "vhs-1.mp4").write_bytes(b"x")
    (p1 / "family.mp4").write_bytes(b"x")
    (p1 / "short.mp4").write_bytes(b"x")
    (p1 / "broken.mp4").write_bytes(b"x")
    (p1 / "clip with sfx.mp4").write_bytes(b"x")
    (p1 / "notes.txt").write_text("ignore")

    def fake_duration(path: str) -> float:
        name = os.path.basename(path)
        if name == "broken.mp4":
            raise SystemExit("bad probe")
        if name == "short.mp4":
            return 2.0
        if name == "vhs-1.mp4":
            return 45.0
        return 25.0

    monkeypatch.setattr(B.DA, "duration", fake_duration)

    picks1 = B.collect_reels_windows(str(tmp_path / "reels"), n=4, window_s=8.0, rng=random.Random(7))
    picks2 = B.collect_reels_windows(str(tmp_path / "reels"), n=4, window_s=8.0, rng=random.Random(7))
    assert picks1 == picks2
    assert len(picks1) == 4
    # VHS tape gets 3 windows and is prioritized ahead of modern family clips.
    assert [p["kind"] for p in picks1[:3]] == ["vhs", "vhs", "vhs"]
    assert picks1[3]["kind"] == "family"
    assert all("with sfx" not in p["clip"].lower() for p in picks1)
    assert B.collect_reels_windows(str(tmp_path / "empty"), n=4, window_s=8.0, rng=random.Random(7)) == []


def test_collect_strata360_windows_wearer_first_and_main(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATAMODELS_DATA", str(tmp_path / "data"))
    proj = tmp_path / "s360" / "Race1"
    for clip, segs in [
        ("0001", [(1.0, 6.0, "other"), (10.0, 15.0, "wearer")]),
        ("0002", [(2.0, 7.0, "wearer")]),
    ]:
        d = proj / "clips" / clip
        d.mkdir(parents=True)
        (d / "speakers.json").write_text(
            json.dumps(dict(segments=[dict(t0=a, t1=b, label=lbl, text="hi") for a, b, lbl in segs]))
        )
        (d / "audio_original.flac").write_bytes(b"x")

    picks = B.collect_strata360_windows(str(tmp_path / "s360"), n=2, rng=random.Random(3))
    assert len(picks) == 2
    assert all(p["origin"] == "strata-360" and p["kind"] == "race" for p in picks)
    # Both wearer windows should be chosen ahead of the 'other' window.
    assert sorted(p["t0"] for p in picks) == [2.0, 10.0]

    # End-to-end main() writes dataset using fake cut.
    reels = tmp_path / "reels"
    reels.mkdir()
    (reels / "vhs-2.mp4").write_bytes(b"x")
    monkeypatch.setattr(B.DA, "duration", lambda _p: 40.0)

    def fake_cut(_src, _t0, _t1, dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        open(dest, "wb").write(b"flac")

    monkeypatch.setattr(B.DA, "cut", fake_cut)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "speech_restore.py",
            "--reels-dir",
            str(reels),
            "--strata360-dir",
            str(tmp_path / "s360"),
            "--reels-n",
            "2",
            "--strata360-n",
            "2",
            "--name",
            "sr-test",
            "--seed",
            "42",
        ],
    )
    B.main()
    ds = C.load_dataset("sr-test")
    assert len(ds.items) == 4
    assert {i["tags"]["origin"] for i in ds.items} == {"strata-reels", "strata-360"}
    assert all(os.path.isfile(i["input"]["path"]) for i in ds.items)

    # Empty directories fail cleanly
    monkeypatch.setattr(
        sys,
        "argv",
        ["speech_restore.py", "--reels-dir", str(tmp_path / "no1"), "--strata360-dir", str(tmp_path / "no2")],
    )
    with pytest.raises(SystemExit, match="no audio clips found"):
        B.main()
