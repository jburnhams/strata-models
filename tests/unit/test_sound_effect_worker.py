"""Unit tests for workers/sound_effect.py (no torch or models needed)."""

import os
import sys
import types

import numpy as np
import pytest
import soundfile as sf

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import protocol  # noqa: E402
import sound_effect as SE  # noqa: E402


class _Audio:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float32)

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


@pytest.fixture
def torch(monkeypatch):
    mod = types.ModuleType("torch")
    mod.bfloat16 = "bf16"
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        reset_peak_memory_stats=lambda: None,
        empty_cache=lambda: None,
        max_memory_reserved=lambda: 2 * 2**30,
    )
    monkeypatch.setitem(sys.modules, "torch", mod)
    monkeypatch.setattr(SE, "M", {})
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "x")
    return mod


class _Weight:
    def __init__(self, floating):
        self.floating, self.dtype = floating, None

    def is_floating_point(self):
        return self.floating

    def to(self, dtype):
        self.dtype = dtype
        return self


def _moss(monkeypatch, audio, seen):
    moves = seen.setdefault("encoder", [])
    weights = seen.setdefault("weights", [_Weight(True), _Weight(False)])

    seen["moved"] = []

    class Pipe:
        sample_rate = 48000
        transformer = types.SimpleNamespace(
            _apply=lambda fn: [fn(w) for w in weights], to=lambda d: seen["moved"].append(("dit", d))
        )
        vae = types.SimpleNamespace(to=lambda d: seen["moved"].append(("vae", d)))
        text_encoder = types.SimpleNamespace(to=moves.append)

        def __init__(self):
            self.engine = seen["engine"] = types.SimpleNamespace(device="cpu")
            self.prompter = types.SimpleNamespace(encode_prompt=lambda p: moves.append(p))

        @classmethod
        def from_pretrained(cls, name, **kw):
            seen.update(name=name, device=kw["device"])
            return cls()

        def __call__(self, **kw):
            seen.update(kw)
            self.prompter.encode_prompt("read")
            return _Audio(audio)

    mod = types.ModuleType("moss_soundeffect_v2")
    mod.MossSoundEffectPipeline = Pipe
    monkeypatch.setitem(sys.modules, "moss_soundeffect_v2", mod)


def test_moss_writes_a_mono_float_wav_and_reports_its_level(torch, monkeypatch, tmp_path):
    seen = {}
    _moss(monkeypatch, np.full((1, 1, 4800), 1.5), seen)
    assert SE.load(dict(name="org/moss", options=dict(engine="moss")), str(tmp_path)) == dict(
        engine="moss", sample_rate=48000
    )
    out = SE.run(dict(prompt=" a cow ", seconds=1, seed=7, out_dir=str(tmp_path / "out")))
    assert [w.dtype for w in seen.pop("weights")] == ["bf16", None]  # the complex weights are left as they are
    assert seen.pop("encoder") == ["cuda", "read", "cpu"]  # on the card only to read the prompt
    assert (
        seen.pop("moved") == [("dit", "cuda"), ("vae", "cuda")]
        and seen.pop("engine").device == "cuda"
        and seen.pop("device") == "cpu"
    )
    assert seen == dict(name="org/moss", prompt="a cow", seconds=1.0, num_inference_steps=100, cfg_scale=4.0, seed=7)
    y, rate = sf.read(out["path"], dtype="float32")
    assert rate == 48000 and y.shape == (4800,) and y.max() == 1.5  # over full scale is kept, so that it can be seen
    assert out["peak"] == 1.5 and out["rms_db"] == 3.5 and out["seconds"] == 0.1 and out["vram_peak_gb"] == 2.0


def test_stable_audio_averages_its_two_channels(torch, monkeypatch, tmp_path):
    seen = {}

    class Model:
        model = types.SimpleNamespace(sample_rate=44100)

        @classmethod
        def from_pretrained(cls, name, **kw):
            seen.update(name=name)
            return cls()

        def generate(self, **kw):
            seen.update(kw)
            return _Audio([[[0.2] * 441, [0.4] * 441]])

    mod = types.ModuleType("stable_audio_3")
    mod.StableAudioModel = Model
    monkeypatch.setitem(sys.modules, "stable_audio_3", mod)
    SE.load(dict(name="org/sa", options=dict(engine="stable-audio", steps=12)), str(tmp_path))
    out = SE.run(dict(prompt="a knock", out_dir=str(tmp_path)))
    assert seen["name"] == "small-sfx" and seen["duration"] == 3.0 and seen["steps"] == 12 and seen["cfg_scale"] == 1.0
    assert np.allclose(sf.read(out["path"], dtype="float32")[0], 0.3)


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"prompt": " "},
        {"prompt": "x"},
        {"prompt": "x", "out_dir": "o", "seconds": 31},
        {"prompt": "x", "out_dir": "o", "seed": "a"},
        {"prompt": "x", "out_dir": "o", "steps": 0},
        {"prompt": "x", "out_dir": "o", "seconds": float("nan")},
    ],
)
def test_bad_params_are_the_jobs_fault(params):
    with pytest.raises(protocol.ParamError):
        SE.request(params, SE.ENGINES["moss"])


@pytest.mark.parametrize("audio", [np.zeros((1, 0)), np.full((1, 4), np.nan)])
def test_no_sound_is_a_failure(torch, monkeypatch, tmp_path, audio):
    _moss(monkeypatch, audio, {})
    SE.load(dict(name="m", options={}), str(tmp_path))
    with pytest.raises(RuntimeError):
        SE.run(dict(prompt="x", out_dir=str(tmp_path)))


def test_load_refuses_an_unknown_engine_and_a_missing_card(torch, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="engine"):
        SE.load(dict(name="m", options=dict(engine="other")), str(tmp_path))
    torch.cuda.is_available = lambda: False
    with pytest.raises(RuntimeError):
        SE.load(dict(name="m", options={}), str(tmp_path))


def test_hf_token_from_the_environment_then_the_login_file(tmp_path):
    assert SE.hf_token({"HF_TOKEN": "a"}, str(tmp_path)) == "a"
    assert SE.hf_token({}, str(tmp_path)) is None
    d = tmp_path / ".cache" / "huggingface"
    d.mkdir(parents=True)
    (d / "token").write_text("b\n")
    assert SE.hf_token({}, str(tmp_path)) == "b"
