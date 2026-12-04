"""Unit tests for workers/separate_audio.py (no torch, Demucs, BandIt, TIGER or ffmpeg needed)."""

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
import separate_audio as SA  # noqa: E402


class _FakeTensor:
    """Minimal tensor stand-in supporting slicing, .to(), .cpu(), .numpy(), .reshape(), .mean(), .sum()."""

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

    def reshape(self, *shape):
        return _FakeTensor(self.arr.reshape(*shape))

    def sum(self, dim=0):
        return _FakeTensor(self.arr.sum(axis=dim))

    def mean(self, dim=0):
        return _FakeTensor(self.arr.mean(axis=dim))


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
    p = tmp_path / "tape.mp4"
    p.write_bytes(b"fake")
    return str(p)


def test_check_validates_params(media):
    path, clip, stems = SA.check({"path": media})
    assert path == media and clip is None and stems == list(SA.ALL_STEMS)

    _, clip, stems = SA.check({"path": media, "clip": [1, 5.5], "stems": ["speech", "sfx", "speech"]})
    assert clip == (1.0, 5.5) and stems == ["speech", "sfx"]

    with pytest.raises(protocol.ParamError, match="unknown params"):
        SA.check({"path": media, "bogus": 1})
    with pytest.raises(protocol.ParamError, match="no such file"):
        SA.check({"path": "/nonexistent/audio.wav"})
    with pytest.raises(protocol.ParamError, match="clip must be"):
        SA.check({"path": media, "clip": "bad"})
    with pytest.raises(protocol.ParamError, match="clip must be"):
        SA.check({"path": media, "clip": [5, 2]})
    with pytest.raises(protocol.ParamError, match="stems must be"):
        SA.check({"path": media, "stems": ["vocals"]})


def test_rms_db_and_resample_to():
    assert SA.rms_db(np.zeros(100, np.float32)) == -120.0
    assert SA.rms_db(np.array([], np.float32)) == -120.0
    dc = np.full(4800, 0.5, np.float32)
    assert abs(SA.rms_db(dc) - (-6.02)) < 0.05

    x = np.linspace(-0.5, 0.5, 4410, dtype=np.float32)
    y = SA.resample_to(x, 44100, 48000, target_len=4800)
    assert len(y) == 4800 and y.dtype == np.float32
    assert len(SA.resample_to(x[:100], 48000, 48000, target_len=150)) == 150


def test_decode_mono_passes_first_audio_stream_and_clip(media):
    seen = []
    samples = np.array([0.1, -0.2, 0.3], dtype=np.float32)

    def fake_run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=samples.tobytes(), stderr=b"")

    out = SA.decode_mono(media, clip=(2.0, 4.5), rate=48000, run=fake_run)
    assert np.allclose(out, samples)
    cmd = seen[0]
    assert "-map" in cmd and "0:a:0" in cmd and "-ss" in cmd and "2.000" in cmd and "4.500" in cmd

    def fail_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"bad stream")

    with pytest.raises(protocol.ParamError, match="bad stream"):
        SA.decode_mono(media, run=fail_run)


def test_write_stems_writes_24bit_flacs_in_per_job_folder(media, tmp_path):
    n = 480
    tracks = {k: np.full(n, 0.1 * (i + 1), np.float32) for i, k in enumerate(SA.ALL_STEMS)}
    out = SA.write_stems(media, (1.0, 2.0), tracks, ["speech", "residual"], str(tmp_path))
    assert set(out) == {"speech", "residual"}
    y, sr = sf.read(out["speech"], dtype="float32")
    assert sr == 48000 and len(y) == n and np.allclose(y, 0.1, atol=1e-4)
    assert os.path.basename(out["speech"]) == "tape-1s-speech.flac"


def test_run_computes_exact_residual_and_writes_requested_stems(media, tmp_path, monkeypatch):
    n = 4800
    t = np.arange(n, dtype=np.float32) / 48000.0
    speech = 0.2 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    music = 0.1 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    sfx = 0.05 * np.sin(2 * np.pi * 880 * t).astype(np.float32)
    extra = 0.02 * np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    mix = (speech + music + sfx + extra).astype(np.float32)

    written = {}

    def fake_write(path, clip, tracks, wanted, out_dir):
        written["tracks"] = {k: v.copy() for k, v in tracks.items()}
        written["wanted"] = list(wanted)
        return {k: os.path.join(out_dir, f"{k}.flac") for k in wanted}

    SA.M.clear()
    SA.M.update(key="tiger-dnr", engine="tiger", opts={}, device="cpu", version="tiger-dnr 1.0")
    monkeypatch.setattr(SA, "decode_mono", lambda path, clip, rate: mix)
    monkeypatch.setitem(SA.RUN, "tiger", lambda m: dict(speech=speech, music=music, sfx=sfx))
    monkeypatch.setattr(SA, "write_stems", fake_write)

    res = SA.run({"path": media, "stems": ["speech", "sfx", "residual"], "out_dir": str(tmp_path)})
    assert set(res["stems"]) == {"speech", "sfx", "residual"}
    assert written["wanted"] == ["speech", "sfx", "residual"]
    assert np.allclose(written["tracks"]["residual"], extra, atol=1e-6)
    assert res["duration"] == 0.1 and res["sample_rate"] == 48000 and res["model"] == "tiger-dnr"
    assert set(res["levels_db"]) == {"mix", "speech", "music", "sfx", "residual"}


def test_load_rejects_unknown_engine(tmp_path):
    with pytest.raises(ValueError, match="options.engine"):
        SA.load({"key": "x", "name": "x", "options": {"engine": "nope"}}, str(tmp_path))


def test_bound_stems_preserves_lossless_reconstruction_when_stems_or_residual_overflow():
    # Covers clipped stems, residual overflow, AND unclipped float32 mix overshoot (>1.0)
    mix = np.array([0.8, 0.9, -0.8, 1.2, 1.2], dtype=np.float32)
    speech = np.array([1.2, -1.0, 1.0, 1.2, -1.0], dtype=np.float32)
    music = np.array([-0.4, -1.0, 1.0, 0.0, -1.0], dtype=np.float32)
    sfx = np.array([0.0, -0.5, 0.5, 0.0, 0.0], dtype=np.float32)
    out = SA.bound_stems(mix, speech, music, sfx)
    for k in ("speech", "music", "sfx", "residual"):
        assert float(np.max(np.abs(out[k]))) <= 1.0 + 1e-6
    rebuilt = out["speech"] + out["music"] + out["sfx"] + out["residual"]
    assert np.allclose(rebuilt, mix, atol=1e-6)


def test_load_and_run_tiger(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())

    class FakeTIGERDNR:
        dialog = "d"
        effect = "e"
        music = "m"

        @classmethod
        def from_pretrained(cls, _name):
            return cls()

        def eval(self):
            return self

        def to(self, _dev):
            return self

        def wav_chunk_inference(self, sub, t, **_kw):
            arr = t.numpy().reshape(-1)
            scale = {"d": 0.5, "e": 0.2, "m": 0.3}[sub]
            return [_FakeTensor(arr * scale), _FakeTensor(arr * scale), _FakeTensor(arr * scale)]

    mod = types.ModuleType("look2hear.models.tiger_dnr")
    mod.TIGERDNR = FakeTIGERDNR
    monkeypatch.setitem(sys.modules, "look2hear.models.tiger_dnr", mod)
    monkeypatch.setattr(SA, "_install_tiger_shims", lambda _src: None)

    info = SA.load({"key": "tiger-dnr", "name": "JusperLee/TIGER-DnR", "options": {"engine": "tiger"}}, str(tmp_path))
    assert info["device"] == "cpu" and "tiger-dnr" in info["engine"]
    mix = np.full(4800, 0.4, np.float32)
    out = SA.run_tiger(mix)
    assert set(out) == {"speech", "music", "sfx"} and all(len(v) == 4800 for v in out.values())


def test_install_tiger_shims(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "distutils", raising=False)
    for sub in ("utils", "layers", "models"):
        monkeypatch.delitem(sys.modules, f"look2hear.{sub}", raising=False)
    SA._install_tiger_shims(str(tmp_path))
    assert "look2hear.utils" in sys.modules and "look2hear.layers" in sys.modules


def test_load_and_run_bandit(tmp_path, monkeypatch):
    torch_mod = _fake_torch()
    torch_mod.load = lambda *_a, **_kw: {"state_dict": {"model.w": 1, "other": 2}}
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    src = tmp_path / "src" / "bandit-v2" / "configs" / "models"
    src.mkdir(parents=True)
    (src / "bandit-mus64.yaml").write_text("kwargs:\n  in_channels: 1\n")
    ckpt = tmp_path / "bandit-v2" / "checkpoint-multi.ckpt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"ckpt")

    with pytest.raises(FileNotFoundError, match="BandIt v2 checkpoint missing"):
        SA.load(
            {"key": "b", "name": "b", "options": {"engine": "bandit", "checkpoint": "missing.ckpt"}},
            str(tmp_path),
        )

    class FakeBandit:
        def __init__(self, **_kw):
            self.loaded = {}

        def load_state_dict(self, sd, strict=False):
            self.loaded = sd

        def to(self, _dev):
            return self

        def eval(self):
            return self

    class FakeHandler:
        def __init__(self, **_kw):
            pass

        def to(self, _dev):
            return self

        def __call__(self, t, _net):
            a = t.numpy()
            return {
                "estimates": {
                    "speech": {"audio": _FakeTensor(a * 0.5)},
                    "music": {"audio": _FakeTensor(a * 0.3)},
                    "sfx": {"audio": _FakeTensor(a * 0.2)},
                }
            }

    b_mod = types.ModuleType("src.models.bandit.bandit")
    b_mod.Bandit = FakeBandit
    h_mod = types.ModuleType("src.system.inference_handler")
    h_mod.StandardTensorChunkedInferenceHandler = FakeHandler
    monkeypatch.setitem(sys.modules, "src.models.bandit.bandit", b_mod)
    monkeypatch.setitem(sys.modules, "src.system.inference_handler", h_mod)

    info = SA.load(
        {"key": "b", "name": "b", "options": {"engine": "bandit", "checkpoint": "bandit-v2/checkpoint-multi.ckpt"}},
        str(tmp_path),
    )
    assert "bandit-v2" in info["engine"] and SA.M["net"].loaded == {"w": 1}
    mix = np.full(480, 0.5, np.float32)
    out = SA.run_bandit(mix)
    assert np.allclose(out["speech"], 0.25) and np.allclose(out["music"], 0.15) and np.allclose(out["sfx"], 0.10)


def test_load_and_run_demucs_dfn3(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())

    class FakeDemucs:
        samplerate = 44100
        sources = ["drums", "bass", "other", "vocals"]

        def eval(self):
            return self

        def to(self, _dev):
            return self

    dp_mod = types.ModuleType("demucs.pretrained")
    dp_mod.get_model = lambda _name: FakeDemucs()
    da_mod = types.ModuleType("demucs.apply")
    da_mod.apply_model = lambda _m, stereo, **_kw: _FakeTensor(
        np.stack([stereo.numpy()[0] * 0.1, stereo.numpy()[0] * 0.1, stereo.numpy()[0] * 0.1, stereo.numpy()[0] * 0.7])[
            None
        ]
    )
    df_mod = types.ModuleType("df.enhance")
    df_mod.init_df = lambda **_kw: ("dfm", "dfs", None)
    df_mod.enhance = lambda _m, _s, t: _FakeTensor(t.numpy() * 0.6)

    for name, m in [("demucs.pretrained", dp_mod), ("demucs.apply", da_mod), ("df.enhance", df_mod)]:
        monkeypatch.setitem(sys.modules, name, m)

    info = SA.load({"key": "d", "name": "d", "options": {"engine": "demucs-dfn3"}}, str(tmp_path))
    assert "demucs" in info["engine"]
    mix = np.full(4800, 0.5, np.float32)
    out = SA.run_demucs_dfn3(mix)
    assert np.allclose(out["speech"] + out["music"] + out["sfx"], mix, atol=1e-5)


def test_load_and_run_mossformer2(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    seen_cwd = []

    class FakeCV:
        def __init__(self, **_kw):
            seen_cwd.append(os.getcwd())

        def __call__(self, input_path, online_write=False):
            y, sr = sf.read(input_path, dtype="float32")
            return (y * 0.7, sr)

        def write(self, out, output_path):
            sf.write(output_path, out[0], out[1], subtype="PCM_16")

    cv_mod = types.ModuleType("clearvoice")
    cv_mod.ClearVoice = FakeCV
    monkeypatch.setitem(sys.modules, "clearvoice", cv_mod)

    info = SA.load({"key": "m", "name": "m", "options": {"engine": "mossformer2"}}, str(tmp_path))
    assert "clearvoice" in info["engine"]
    assert seen_cwd == [os.path.join(str(tmp_path), "audio", "clearvoice")]
    mix = np.full(4800, 0.4, np.float32)
    out = SA.run_mossformer2(mix)
    assert np.allclose(out["music"], 0.0)
    assert np.allclose(out["speech"] + out["sfx"], mix, atol=1e-4)


def test_run_bandit_windows_overlap_add_and_stay_bounded(monkeypatch):
    """Long inputs run in windows (VRAM bounded by one window) and overlap-add back to the full length, exactly for a constant."""
    monkeypatch.setattr(SA, "BANDIT_WINDOW_S", 1.0)  # 48000 samples per window
    monkeypatch.setattr(SA, "BANDIT_OVERLAP_S", 0.1)  # 4800 samples of crossfade
    seen = []

    def once(mix):
        seen.append(len(mix))
        assert len(mix) <= 48000
        return {"speech": mix * 0.5, "music": mix * 0.3, "sfx": mix * 0.2}

    monkeypatch.setattr(SA, "_bandit_once", once)
    monkeypatch.setattr(SA, "_free_cached_vram", lambda: None)
    n = 48000 * 3 + 777
    mix = np.full(n, 0.5, np.float32)
    out = SA.run_bandit(mix)
    assert len(seen) > 1 and sum(seen) > n
    for k, g in (("speech", 0.25), ("music", 0.15), ("sfx", 0.10)):
        assert out[k].shape == (n,) and np.allclose(out[k], g, atol=1e-6)
