"""scripts/evals/diarize_mix.py (conversations with known turns, clean and through a simulated VHS track) and marked_speakers.py (a real
tape's windows from an Audacity label track). Audio here is generated tones written with soundfile; no ffmpeg."""

import importlib.util
import itertools
import os
import random

import numpy as np
import pytest
import soundfile as sf

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "evals")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MIX = _load("diarize_mix")
MARK = _load("marked_speakers")


def _tone(seconds, freq=220.0, rate=16000, lead=0.0):
    t = np.arange(int(seconds * rate)) / rate
    a = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.concatenate([np.zeros(int(lead * rate), np.float32), a, np.zeros(int(lead * rate), np.float32)])


def test_trim_takes_off_the_silent_ends_and_keeps_a_little_pad():
    a = _tone(1.0, lead=0.5)
    b = MIX.trim(a)
    assert 1.0 <= len(b) / 16000 <= 1.0 + 2 * 0.05 + 0.04


def test_the_plan_passes_turns_between_voices_and_sometimes_overlaps():
    rng = random.Random(3)
    lengths = {"a": [2.0, 3.0], "b": [1.5], "c": [4.0]}
    tl = MIX.plan(rng, lengths, ["a", "b", "c"], 300)
    starts = [s for s, _, _ in tl]
    assert starts == sorted(starts) and tl[-1][0] >= 300 - 5
    ends = [s + lengths[v][k] for s, v, k in tl]
    overlaps = sum(
        1 for (s, _, _), prev_end in zip(tl[1:], itertools.accumulate(ends, max), strict=False) if s < prev_end
    )
    assert 0 < overlaps < len(tl) / 3
    assert sum(1 for x, y in itertools.pairwise(tl) if x[1] != y[1]) > len(tl) * 0.8


def test_the_mix_places_each_utterance_at_its_turn():
    audio = {"a": [_tone(1.0, 200)], "b": [_tone(0.5, 400)]}
    track, turns = MIX.mix([(0.5, "a", 0), (1.2, "b", 0)], audio, {"a": 0.0, "b": -6.0})
    assert turns == [[0.5, 1.5, "a"], [1.2, 1.7, "b"]]
    assert len(track) / 16000 == pytest.approx(2.2, abs=0.01)
    assert np.abs(track[: int(0.5 * 16000)]).max() == 0 and np.abs(track[int(0.6 * 16000)]) >= 0
    assert MIX.overlap_share(turns) == pytest.approx(0.3 / 1.2)


def test_the_vhs_channel_keeps_the_length_adds_noise_and_cuts_the_lows():
    rng = random.Random(1)
    a = np.concatenate([_tone(1.0, 60), np.zeros(16000, np.float32)])
    out = MIX.vhs(a, rng)
    assert len(out) == len(a) and out.dtype == np.float32
    assert np.sqrt((out[16000 + 2000 :] ** 2).mean()) > 0  # hiss where there was silence
    assert np.sqrt((out[2000:14000] ** 2).mean()) < 0.5 * np.sqrt(
        (a[2000:14000] ** 2).mean()
    )  # 60 Hz is below the band
    hiss = np.full(100, 0.01, np.float32)
    assert len(MIX.vhs(a, random.Random(2), hiss)) == len(a)


def test_build_writes_each_conversation_clean_and_vhs_with_the_same_turns(tmp_path, monkeypatch):
    root = tmp_path / "test-clean"
    for r, spk in enumerate(["11", "22", "33", "44", "55", "66"]):
        d = root / spk / "1"
        d.mkdir(parents=True)
        for k in range(3):
            sf.write(d / f"{spk}-1-{k:04d}.flac", _tone(1.5 + k, 150 + 40 * r, lead=0.2), 16000)
    wrote = {}
    monkeypatch.setattr(
        MIX.C, "write_dataset", lambda name, items, description: wrote.update(name=name, items=items, d=description)
    )
    MIX.build(str(root), 2, "mix-test", out_dir=str(tmp_path / "out"))
    items = wrote["items"]
    assert [i["id"] for i in items] == ["conv-001-clean", "conv-001-vhs", "conv-002-clean", "conv-002-vhs"]
    assert items[0]["reference"] == items[1]["reference"] and items[1]["tags"]["channel"] == "vhs"
    assert 2 <= items[0]["tags"]["voices"] <= 5 and all(os.path.isfile(i["input"]["path"]) for i in items)
    a, rate = sf.read(items[1]["input"]["path"])
    assert rate == 16000 and len(a) / rate >= 60
    turns = items[0]["reference"]["turns"]
    assert len({v for _, _, v in turns}) == items[0]["tags"]["voices"] and turns[-1][1] <= len(a) / rate


def test_labels_are_read_from_an_audacity_track():
    text = "1.0\t2.5\tMum\n\\\t200.0\t3000.0\n3.0\t3.0\tpoint\n4.0\t6.0\t?shouting\n2.0\t3.5\tTom\n"
    assert MARK.read_labels(text) == ([(1.0, 2.5, "Mum"), (2.0, 3.5, "Tom")], [(4.0, 6.0)])
    with pytest.raises(SystemExit, match="line 1: a turn needs a name"):
        MARK.read_labels("1\t2\t\n")
    with pytest.raises(SystemExit, match="must be seconds"):
        MARK.read_labels("a\tb\tc\n")


def test_windows_end_where_nobody_speaks_when_they_can():
    turns = [(0.0, 50.0, "a"), (58.0, 63.0, "b"), (100.0, 200.0, "c")]
    w = MARK.windows(turns, 0.0, 200.0, 60.0)
    assert w[0] == (0.0, 63.0) and w[-1][1] == 200.0
    assert all(a[1] == b[0] for a, b in itertools.pairwise(w))
    assert not MARK.speaking(turns, w[0][1])
    long = [(0.0, 300.0, "a")]
    assert MARK.windows(long, 0.0, 300.0, 100.0) == [
        (0.0, 100.0),
        (100.0, 200.0),
        (200.0, 300.0),
    ]  # no silence: cut through


def test_build_clips_turns_to_each_window_and_keeps_the_names_inside(monkeypatch, tmp_path):
    wrote = {}
    monkeypatch.setattr(
        MARK.C, "write_dataset", lambda name, items, description: wrote.update(items=items, d=description)
    )
    turns = [(10.0, 70.0, "Mum"), (65.0, 80.0, "Tom"), (130.0, 140.0, "Mum")]
    MARK.build(
        str(tmp_path / "t.mp4"), turns, [(132.0, 133.0)], "diarize-vhs", window=60.0, drafted_by="diarizen-large-v2"
    )
    items = wrote["items"]
    assert items[0]["input"]["clip"][0] == 10.0 and items[-1]["input"]["clip"][1] == 140.0
    all_turns = [t for i in items for t in i["reference"]["turns"]]
    assert sum(b - a for a, b, _ in all_turns) == pytest.approx(85.0)
    last = items[-1]
    assert last["reference"]["ignore"] == [[132.0, 133.0]] and last["tags"]["voices"] >= 1
    assert "drafted by diarizen-large-v2" in wrote["d"]
    with pytest.raises(SystemExit, match="no turns"):
        MARK.build("t.mp4", [], [], "x")


def test_a_draft_is_a_label_track_from_an_answer_or_an_eval_output():
    ans = dict(turns=[dict(start=1, end=2.5, speaker="S1"), dict(start=3, end=4, speaker="S2")])
    assert MARK.draft(ans) == "1.000\t2.500\tS1\n3.000\t4.000\tS2\n"
    assert MARK.draft(dict(output=ans)) == MARK.draft(ans)
    with pytest.raises(SystemExit, match="no turns"):
        MARK.draft({})
