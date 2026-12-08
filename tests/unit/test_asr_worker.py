"""The asr venv-worker (stratamodels/workers/asr.py) without transformers or ffmpeg: a stand-in processor and model show what the worker
asks of them and the answer's shape. The real models: tests/gpu (and the transcribe-asr-* evals)."""

import contextlib
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers"))
)
import asr as A
import protocol


class Inputs(dict):
    cast = None

    def to(self, device, dtype=None):
        Inputs.cast = dtype
        return self


class Processor:
    def __init__(self):
        self.asked = None

    def apply_transcription_request(self, audio, language, transcript_mode, sampling_rate):
        self.asked = (len(audio), language, transcript_mode, sampling_rate)
        return Inputs(audio_chunk_index=None, attention_mask=None)

    def decode(self, seqs, skip_special_tokens, audio_chunk_index=None):
        return [" a cat sat "]

    def align_word_timestamps(self, texts, logits, mask, language, audio_chunk_index):
        return [dict(chunks=[dict(text="a", timestamp=(0.1, 0.2)), dict(text="cat", timestamp=(0.2, 0.5))])]


class Model:
    dtype = "bfloat16"

    def generate(self, **kw):
        return (
            types.SimpleNamespace(sequences="tokens", alignment_logits="logits")
            if kw.get("return_alignment_logits")
            else "tokens"
        )


@pytest.fixture
def worker(monkeypatch, tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(inference_mode=contextlib.nullcontext)
    )  # torch is not in the service's venv
    Inputs.cast = None  # class-level: a cast recorded by an earlier test must not satisfy this one
    A.M.clear()
    A.M.update(processor=Processor(), model=Model(), device="cpu")
    monkeypatch.setattr(
        A, "decode", lambda path, clip, rate: (np.zeros(32000, np.float32), float(clip[0]) if clip else 0.0)
    )
    return str(f)


def test_answers_in_the_shape_whisper_does_with_the_clip_offset(worker):
    r = A.run(dict(path=worker, language="en", clip=[3, 5]))
    words = [dict(start=3.1, end=3.2, word=" a"), dict(start=3.2, end=3.5, word=" cat")]
    assert r == dict(language="en", duration=2.0, segments=[dict(start=3.1, end=3.5, text="a cat", words=words)])
    assert A.M["processor"].asked == (32000, "en", "clean", 16000)


def test_float_features_are_cast_to_the_models_type(worker):
    A.run(dict(path=worker))
    assert Inputs.cast == "bfloat16"


def test_no_language_asks_for_detection(worker):
    A.run(dict(path=worker))
    assert A.M["processor"].asked[1] is None


@pytest.mark.parametrize(
    "params",
    [
        dict(path="/nope"),
        dict(path=None),
        dict(clip=[1]),
        dict(transcript_mode="loud"),
        dict(task="translate"),
        dict(detect_language_only=True),
        dict(shouting=True),
    ],
)
def test_bad_params_fail_the_job_not_the_worker(worker, params):
    with pytest.raises(protocol.ParamError):
        A.run({"path": worker, **params} if "path" not in params else params)


def test_whispers_tuning_knobs_are_taken_and_words_can_be_left_out(worker):
    r = A.run(
        dict(path=worker, beam_size=5, condition_on_previous_text=False, initial_prompt="x", word_timestamps=False)
    )
    assert r["segments"] == [dict(start=0.1, end=0.5, text="a cat")]


def test_vad_filter_hears_only_the_speech_and_keeps_the_files_times(worker, monkeypatch):
    monkeypatch.setattr(A, "speech_chunks", lambda audio: [(0, 8000), (16000, 32000)])
    segs = A.run(dict(path=worker, vad_filter=True))["segments"]
    assert [(s["start"], s["end"]) for s in segs] == [(0.1, 0.5), (1.1, 1.5)]


def test_text_that_cannot_be_aligned_keeps_the_stretchs_times(worker, monkeypatch):
    monkeypatch.setattr(Processor, "align_word_timestamps", lambda *a, **k: [dict(chunks=[])])
    assert A.run(dict(path=worker))["segments"][0]["text"] == "a cat sat"


def test_speech_spans_close_together_are_joined_up_to_the_longest():
    assert A.join_spans([(0, 5), (6, 9), (20, 25), (26, 40)], 5, 15) == [(0, 9), (20, 25), (26, 40)]


def test_silence_has_no_segments(worker, monkeypatch):
    monkeypatch.setattr(A, "decode", lambda path, clip, rate: (np.zeros(0, np.float32), 0.0))
    assert A.run(dict(path=worker)) == dict(language=None, duration=0.0, segments=[])


def test_load_puts_the_model_on_the_gpu_in_bf16_and_refuses_an_unknown_engine(monkeypatch, tmp_path):
    seen = {}

    class P:
        def numel(self):
            return 2_000_000

    class Loaded:
        def to(self, device):
            seen["device"] = device
            return self

        def eval(self):
            return self

        def parameters(self):
            return [P()]

    def from_pretrained(name, **kw):
        seen.setdefault("kw", []).append(kw)
        return Loaded()

    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True), bfloat16="bf16", float32="f32")
    tf = types.SimpleNamespace(
        AutoProcessor=types.SimpleNamespace(from_pretrained=lambda name, **kw: Processor()),
        AutoModelForSpeechSeq2Seq=types.SimpleNamespace(from_pretrained=from_pretrained),
        AutoModelForTDT=types.SimpleNamespace(from_pretrained=from_pretrained),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    A.M.clear()
    info = A.load(dict(name="x/y", options=dict(engine="cohere")), str(tmp_path))
    assert info == dict(device="cuda", params_m=2) and seen["device"] == "cuda" and seen["kw"][0]["dtype"] == "bf16"
    with pytest.raises(protocol.ParamError):
        A.load(dict(name="x/y", options=dict(engine="nemo")), str(tmp_path))


def test_tokens_become_words_with_their_leading_space():
    toks = [
        dict(token=t, start=a, end=b)
        for t, a, b in [(" Ste", 0.0, 0.2), ("phen", 0.2, 0.4), (",", 0.4, 0.4), (" sat", 0.6, 0.9)]
    ]
    assert A.words_of(toks) == [dict(word=" Stephen,", start=0.0, end=0.4), dict(word=" sat", start=0.6, end=0.9)]


def test_sentences_cut_at_full_stops_and_pauses():
    w = [dict(word=t, start=a, end=a + 0.2) for t, a in [(" a.", 0.0), (" b", 0.3), (" c", 2.0)]]
    assert [[x["word"] for x in g] for g in A.sentences(w)] == [[" a."], [" b"], [" c"]]


def test_windows_cover_the_audio_once():
    got = A.windows(250, 100, 20)
    assert [(a, b) for a, b, _, _ in got] == [(0, 100), (80, 180), (160, 250)]
    assert [(lo, hi) for _, _, lo, hi in got] == [(0, 90), (90, 170), (170, 250)]
