"""Unit tests for scripts/evals/separate_audio_mix.py (pure numpy/scipy, no ffmpeg)."""

import importlib.util
import os
import random

import numpy as np

SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "evals")
_SPEC = importlib.util.spec_from_file_location("separate_audio_mix", os.path.join(SCRIPTS, "separate_audio_mix.py"))
assert _SPEC and _SPEC.loader
MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MOD)


def _tone(seconds, freq=300.0, rate=48000):
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    return (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_scale_rms_and_trim_silence():
    x = _tone(1.0)
    y = MOD.scale_rms(x, -20.0)
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(y**2))))
    assert abs(rms_db - (-20.0)) < 0.05

    padded = np.concatenate([np.zeros(24000, np.float32), x, np.zeros(24000, np.float32)])
    trimmed = MOD.trim_silence(padded)
    assert len(x) <= len(trimmed) <= len(x) + 10000


def test_vhs_channel_preserves_length_and_adds_tape_character():
    x = _tone(2.0, 440.0)
    y = MOD.vhs_channel(x, np.random.default_rng(7))
    assert len(y) == len(x) and y.dtype == np.float32
    assert not np.allclose(x, y)


def test_stem_builders_with_mocked_decode(monkeypatch):
    monkeypatch.setattr(MOD, "decode_mono", lambda _p, rate=MOD.RATE: _tone(3.0, 350.0, rate))
    rng = random.Random(2)
    n = 5 * MOD.RATE
    sp = MOD.build_speech_stem(rng, ["a.flac"], n)
    mu = MOD.build_music_stem(rng, ["m.flac"], n, -26.0)
    fx = MOD.build_sfx_stem(rng, ["s.flac"], n, -28.0)
    assert len(sp) == n and len(mu) == n and len(fx) == n
    assert float(np.sqrt(np.mean(sp**2))) > 1e-3
    assert float(np.sqrt(np.mean(mu**2))) > 1e-3
    assert float(np.sqrt(np.mean(fx**2))) > 1e-3
