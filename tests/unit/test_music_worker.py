"""The music-analysis worker (stratamodels/workers/music.py) on synthetic tracks: a kick on every beat (louder on the bar's first), hats between,
a held A minor chord, silence before and after. ffmpeg is a fake that serves the signals; the real thing is tests/gpu."""

import os
import subprocess
import sys

import numpy as np
import pytest

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import music as M  # noqa: E402
from protocol import ParamError  # noqa: E402

SR = M.SR


def track(bpm=126.0, seconds=40.0, lead=1.0, tail=1.5, chord=(220.0, 261.63, 329.63), seed=1):
    """(signal, the real beat times, the real bar-line times)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    x = np.zeros(n, np.float32)
    period = 60.0 / bpm
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 90 * np.exp(-t * 40)) * t) * np.exp(-t * 12)
    hat = rng.standard_normal(int(0.04 * SR)) * np.exp(-np.arange(int(0.04 * SR)) / (0.008 * SR))
    beats, bars = [], []
    k, tt = 0, lead
    while tt < seconds - tail - 0.3:
        i = int(tt * SR)
        amp = 1.0 if k % 4 == 0 else 0.6
        x[i : i + len(kick)] += (amp * kick)[: n - i]
        h = int((tt + period / 2) * SR)
        x[h : h + len(hat)] += (0.15 * hat)[: max(n - h, 0)]
        beats.append(tt)
        if k % 4 == 0:
            bars.append(tt)
        k, tt = k + 1, tt + period
    tc = np.arange(n) / SR
    pad = sum(np.sin(2 * np.pi * f * tc) for f in chord) * 0.08
    on, off = int(lead * SR), int((seconds - tail) * SR)
    x[:on] = 0
    x[on:off] += pad[on:off].astype(np.float32)
    x[off:] = 0
    return np.clip(x, -1, 1).astype(np.float32), beats, bars


class FakeFFmpeg:
    def __init__(self, sounds):
        self.sounds, self.calls = sounds, []

    def __call__(self, cmd, capture_output=True):
        path = cmd[cmd.index("-i") + 1]
        self.calls.append(cmd)
        if path not in self.sounds:
            return subprocess.CompletedProcess(cmd, 1, b"", b"Invalid data found when processing input")
        if "-af" in cmd:
            if not self.sounds[path].any():  # ebur128 prints no integrated value for digital silence
                return subprocess.CompletedProcess(cmd, 0, b"", b"Summary:\n  Integrated loudness:\n")
            err = "[Parsed_ebur128_0] Summary:\n\n  Integrated loudness:\n    I:         -9.4 LUFS\n    Threshold: -19.4 LUFS\n"
            return subprocess.CompletedProcess(cmd, 0, b"", err.encode())
        return subprocess.CompletedProcess(cmd, 0, self.sounds[path].tobytes(), b"")


@pytest.fixture
def ffmpeg(monkeypatch):
    f = FakeFFmpeg({})
    monkeypatch.setattr(M, "RUN", [f])
    return f


@pytest.mark.parametrize("bpm", [100.0, 126.0, 140.0])
def test_tempo_beats_and_bars_land_where_they_were_put(ffmpeg, bpm):
    x, beats, bars = track(bpm=bpm)
    ffmpeg.sounds["a.wav"] = x
    r = M.run({"path": "a.wav"})
    assert r["bpm"] == pytest.approx(bpm, abs=0.5)
    assert r["steady"] is True
    # Every real beat has a grid beat within 30 ms.
    grid = np.array(r["beats"])
    err = [np.min(np.abs(grid - b)) for b in beats]
    assert max(err) < 0.03
    # The bar lines are the kicks' loud ones.
    bar_err = [np.min(np.abs(np.array(r["downbeats"]) - b)) for b in bars]
    assert max(bar_err) < 0.03
    assert len(r["downbeats"]) * 4 == pytest.approx(len(r["beats"]), abs=4)


def test_key_loudness_energy_and_where_the_sound_is(ffmpeg):
    x, _, _ = track()
    ffmpeg.sounds["a.wav"] = x
    r = M.run({"path": "a.wav"})
    assert r["key"] == "8A"  # A minor
    assert r["lufs"] == -9.4
    assert 0.0 < r["energy"] < 1.0
    assert len(r["energy_curve"]) == 40
    assert r["start_s"] == pytest.approx(1.0, abs=0.1)
    assert r["end_s"] == pytest.approx(38.5, abs=0.2)
    assert r["duration"] == 40.0 and r["sample_rate"] == SR


def test_c_major_chord_is_8b():
    x, _, _ = track(chord=(261.63, 329.63, 392.0))
    assert M.analyse(x)["key"] == "8B"


def test_noise_has_no_key_and_silence_has_no_tempo(ffmpeg):
    rng = np.random.default_rng(3)
    ffmpeg.sounds["n.wav"] = (rng.standard_normal(SR * 20) * 0.1).astype(np.float32)
    ffmpeg.sounds["s.wav"] = np.zeros(SR * 20, np.float32)
    r = M.run({"path": "n.wav"})
    assert r["key"] is None
    s = M.run({"path": "s.wav"})
    assert s["bpm"] is None and s["beats"] == [] and s["downbeats"] == []
    assert s["lufs"] < -100  # no EBU summary value here: the RMS fallback


def test_params_are_checked(ffmpeg):
    with pytest.raises(ParamError, match="path is required"):
        M.run({})
    with pytest.raises(ParamError, match="could not decode"):
        M.run({"path": "missing.wav"})


def test_camelot_codes():
    assert M.camelot("A", "minor") == "8A"
    assert M.camelot("C", "major") == "8B"
    assert M.camelot("E", "minor") == "9A"
    assert M.camelot("F#", "minor") == "11A"


def test_degenerate_input_gives_what_it_can():
    short = np.zeros(SR, np.float32)
    short[::5000] = 1.0
    r = M.analyse(short)  # a second long: too short for a tempo
    assert r["bpm"] is None and r["key"] is None
    assert M.estimate_tempo(np.zeros(2000), 86.0) is None
    assert M.estimate_key(np.zeros(SR * 3, np.float32)) == (None, 0.0)
    assert M.sound_bounds(np.zeros(10, np.float32)) == (0.0, 10 / SR)
    assert M.sound_bounds(np.zeros(SR, np.float32)) == (0.0, 1.0)  # all silence: all of it
    assert M.track_beats(np.zeros(500), 86.0, 120.0).size == 0
    assert M.load({}, "/models") == {"device": "cpu"}


def test_a_learned_tracker_replaces_beats_and_bars_but_not_key_or_loudness(ffmpeg):
    x, beats, bars = track(bpm=126.0)
    ffmpeg.sounds["a.wav"] = x
    noisy = [b + 0.004 * (-1) ** i for i, b in enumerate(beats)]  # a tracker's few-ms scatter
    M.T["tracker"] = lambda path: (noisy, [bars[1] + 0.003])  # it calls the second bar line the first it saw
    try:
        r = M.run({"path": "a.wav"})
    finally:
        M.T.clear()
    assert r["steady"] is True and r["bpm"] == pytest.approx(126.0, abs=0.1)
    assert max(np.min(np.abs(np.array(r["downbeats"]) - b)) for b in bars) < 0.02
    assert r["key"] == "8A" and r["lufs"] == -9.4


def test_a_live_track_keeps_the_trackers_own_times():
    beats = [i * 0.5 + 0.05 * np.sin(i) for i in range(40)]
    _bpm, got, bars, steady = M.from_tracker(beats, [beats[2]], 25.0)
    assert steady is False and got[0] == round(beats[0], 3) and bars == [round(beats[2], 3)]
    assert M.from_tracker([1.0, 2.0], [], 5.0) == (None, [], [], False)


def test_loading_beat_this_builds_the_tracker_on_the_available_device(monkeypatch):
    import types

    seen = {}

    class File2Beats:
        def __init__(self, checkpoint_path, device, dbn):
            seen.update(checkpoint=checkpoint_path, device=device, dbn=dbn)

        def __call__(self, path):
            return np.array([1.0, 1.5]), np.array([1.0])

    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    pkg = types.ModuleType("beat_this")
    inf = types.ModuleType("beat_this.inference")
    inf.File2Beats = File2Beats
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "beat_this", pkg)
    monkeypatch.setitem(sys.modules, "beat_this.inference", inf)
    try:
        assert M.load({"options": {"engine": "beat-this"}}, "/m") == {"device": "cuda"}
        assert seen == {"checkpoint": "final0", "device": "cuda", "dbn": False}
        assert M.T["tracker"]("x.wav") == ([1.0, 1.5], [1.0])
    finally:
        M.T.clear()


def test_sound_bounds_count_a_final_partial_window_and_do_not_drift():
    import numpy as np

    music = M
    sr = music.SR
    w = int(0.05 * sr)
    silent = np.zeros(sr, dtype=np.float32)
    tail = np.full(w // 2, 0.5, dtype=np.float32)  # half a window of sound after a second of silence
    start, end = music.sound_bounds(np.concatenate([silent, tail]))
    assert abs(start - (len(silent) // w) * w / sr) < 1e-6 and end > start
    long = np.zeros(sr * 600, dtype=np.float32)
    long[12000 * w : 12001 * w] = 0.5
    start, _ = music.sound_bounds(long)
    assert abs(start - 12000 * w / sr) < 1e-6  # 599.73 s, not the 600.0 that 12000 * 0.05 gives
