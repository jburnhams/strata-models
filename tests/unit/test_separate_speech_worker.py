"""Unit tests for workers/separate_speech.py (no torch, ClearVoice, SpeechBrain, TIGER or ffmpeg needed)."""

import os
import subprocess
import sys
import types

import numpy as np
import pytest
import soundfile as sf

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import protocol  # noqa: E402
import separate_speech as SS  # noqa: E402


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float32)

    def __getitem__(self, idx):
        return _FakeTensor(self.arr[idx])

    def to(self, _dev):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


class _FakeCtx:
    def __enter__(self):
        return None

    def __exit__(self, *_a):
        return False


def _fake_torch(cuda=False):
    mod = types.ModuleType("torch")
    mod.__version__ = "2.8.0"
    mod.Tensor = _FakeTensor
    mod.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    mod.device = lambda name: types.SimpleNamespace(type=name)
    mod.from_numpy = lambda a: _FakeTensor(a)
    mod.inference_mode = _FakeCtx
    return mod


@pytest.fixture
def media(tmp_path):
    p = tmp_path / "overlap.wav"
    p.write_bytes(b"fake")
    return str(p)


def test_check_validates_params(media):
    path, clip = SS.check({"path": media})
    assert path == media and clip is None
    assert SS.check({"path": media, "clip": [1, 3.5]}) == (media, (1.0, 3.5))
    with pytest.raises(protocol.ParamError, match="unknown params"):
        SS.check({"path": media, "extra": 1})
    with pytest.raises(protocol.ParamError, match="no such file"):
        SS.check({"path": "/nope/missing.wav"})
    with pytest.raises(protocol.ParamError, match="clip must be"):
        SS.check({"path": media, "clip": "bad"})
    with pytest.raises(protocol.ParamError, match="clip must be"):
        SS.check({"path": media, "clip": [3, 1]})


def test_rms_db_resample_and_decode_mono(media):
    assert SS.rms_db(np.zeros(10, np.float32)) == -120.0
    assert SS.rms_db(np.array([], np.float32)) == -120.0
    assert abs(SS.rms_db(np.full(1600, 0.5, np.float32)) - (-6.02)) < 0.05

    x = np.linspace(-0.3, 0.3, 800, dtype=np.float32)
    y = SS.resample_to(x, 8000, 16000, target_len=1600)
    assert len(y) == 1600 and len(SS.resample_to(x[:50], 16000, 16000, target_len=100)) == 100

    samples = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    out = SS.decode_mono(
        media,
        clip=(1.0, 2.0),
        rate=16000,
        run=lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=samples.tobytes(), stderr=b""),
    )
    assert np.allclose(out, samples)
    with pytest.raises(protocol.ParamError, match="broken"):
        SS.decode_mono(media, run=lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"broken"))


def test_write_sources_and_run_passthrough(media, tmp_path, monkeypatch):
    mix = np.full(1600, 0.3, np.float32)
    info = SS.load(
        {"key": "speech-passthrough", "name": "speech-passthrough", "options": {"engine": "passthrough"}}, str(tmp_path)
    )
    assert info["device"] == "cpu"
    monkeypatch.setattr(SS, "decode_mono", lambda path, clip, rate: mix)
    res = SS.run({"path": media, "out_dir": str(tmp_path)})
    assert len(res["sources"]) == 2 and res["sample_rate"] == 16000 and res["duration"] == 0.1
    y0, sr = sf.read(res["sources"][0], dtype="float32")
    assert sr == 16000 and np.allclose(y0, 0.3, atol=1e-4)


def test_load_rejects_unknown_engine(tmp_path):
    with pytest.raises(ValueError, match="options.engine"):
        SS.load({"key": "x", "name": "x", "options": {"engine": "nope"}}, str(tmp_path))


def test_load_and_run_mossformer2(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    seen_cwd = []

    class FakeCV:
        def __init__(self, **_kw):
            seen_cwd.append(os.getcwd())

        def __call__(self, input_path, online_write=False):
            y, _ = sf.read(input_path, dtype="float32")
            return [np.stack([y * 0.6, y * 0.4], axis=0)]

    cv_mod = types.ModuleType("clearvoice")
    cv_mod.ClearVoice = FakeCV
    monkeypatch.setitem(sys.modules, "clearvoice", cv_mod)

    info = SS.load({"key": "m", "name": "m", "options": {"engine": "mossformer2"}}, str(tmp_path))
    assert "clearvoice" in info["engine"]
    assert seen_cwd == [os.path.join(str(tmp_path), "audio", "clearvoice")]
    mix = np.full(1600, 0.5, np.float32)
    s0, s1 = SS.run_mossformer2(mix)
    assert np.allclose(s0, 0.3, atol=1e-3) and np.allclose(s1, 0.2, atol=1e-3)

    # Also cover dict output, fallback cv.write path, and peak normalization in write_sources
    class FallbackCV:
        def __call__(self, input_path, online_write=False):
            y, _ = sf.read(input_path, dtype="float32")
            return {"k": y}

        def write(self, out, output_path):
            base = output_path[:-4]
            sf.write(f"{base}_s1.wav", out * 0.5, 16000, subtype="PCM_16")
            sf.write(f"{base}_s2.wav", out * 0.25, 16000, subtype="PCM_16")

    SS.M["cv"] = FallbackCV()
    f0, f1 = SS.run_mossformer2(mix)
    assert np.allclose(f0, 0.25, atol=1e-3) and np.allclose(f1, 0.125, atol=1e-3)

    paths = SS.write_sources(str(tmp_path / "x.wav"), None, [np.full(160, 2.0, np.float32), mix[:160]], str(tmp_path))
    y0, _ = sf.read(paths[0], dtype="float32")
    assert float(np.max(np.abs(y0))) <= 1.0 + 1e-6


def test_load_and_run_sepformer(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())

    class FakeSep:
        @classmethod
        def from_hparams(cls, **_kw):
            return cls()

        def separate_batch(self, t):
            a = t.numpy()[0]
            return _FakeTensor(np.stack([a * 20.0, a * 0.5], axis=-1)[None])

    sb_mod = types.ModuleType("speechbrain.inference.separation")
    sb_mod.SepformerSeparation = FakeSep
    monkeypatch.setitem(sys.modules, "speechbrain.inference.separation", sb_mod)

    info = SS.load(
        {
            "key": "sep",
            "name": "speechbrain/sepformer-whamr16k",
            "options": {"engine": "sepformer", "native_rate": 16000},
        },
        str(tmp_path),
    )
    assert "speechbrain" in info["engine"]
    mix = np.full(1600, 0.2, np.float32)
    s0, s1 = SS.run_sepformer(mix)
    assert len(s0) == 1600 and len(s1) == 1600


def test_load_and_run_tiger_and_shims(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    monkeypatch.delitem(sys.modules, "distutils", raising=False)
    SS._install_tiger_shims(str(tmp_path))
    assert "look2hear.models" in sys.modules

    class FakeTiger:
        @classmethod
        def from_pretrained(cls, _name):
            return cls()

        def eval(self):
            return self

        def to(self, _dev):
            return self

        def __call__(self, t):
            a = t.numpy()[0, 0]
            return _FakeTensor(np.stack([a * 0.7, a * 0.3], axis=0)[None])

    tm = types.ModuleType("look2hear.models.tiger")
    tm.TIGER = FakeTiger
    monkeypatch.setitem(sys.modules, "look2hear.models.tiger", tm)
    monkeypatch.setattr(SS, "_install_tiger_shims", lambda _src: None)

    info = SS.load({"key": "t", "name": "JusperLee/TIGER-speech", "options": {"engine": "tiger"}}, str(tmp_path))
    assert "tiger-speech" in info["engine"]
    mix = np.full(1600, 0.4, np.float32)
    s0, s1 = SS.run_tiger(mix)
    assert np.allclose(s0, 0.28, atol=1e-5) and np.allclose(s1, 0.12, atol=1e-5)
