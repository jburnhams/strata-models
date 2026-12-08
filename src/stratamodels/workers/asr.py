"""Speech recognition models that are not Whisper (role `transcribe`), run as a venv-worker (see stratamodels/runtimes/worker.py) in a venv of
their own (`scripts/setup_worker_venv.sh asr-cohere`). Answers in the same shape as workers/whisper.py, so the transcribe evals and the apps
that call the role read either.

Engines (the model's `options.engine`):
  cohere   Cohere Transcribe (03-2026, 2.0 and 2.0 Nano; Apache-2.0) through transformers' CohereAsr models (needs transformers from main until the
           release that carries cohere_asr_v2). The processor cuts long audio into chunks and joins them again, so a long file needs no help here.
           It does not make up silence's words the way Whisper can, but it has no initial_prompt, vocabulary biasing or beam size.

  parakeet NVIDIA Parakeet TDT (0.6B v3; CC-BY-4.0) through transformers' ParakeetForTDT (also from main). It always times its words, so segments
           are sentences with real times; it detects the language itself (`language` is only echoed back) and has no `transcript_mode`. Long
           audio is read in windows of WINDOW_S with OVERLAP_S shared, each word taken from the window it sits deepest in.

params: path (an audio or video file ffmpeg can read); language (ISO code; omitted: the model detects it); transcript_mode (verbatim | clean;
default verbatim, which keeps fillers and restarts); word_timestamps (default false: it needs torchaudio and a second
pass over the encoder; true adds `words`); clip [start, end] (seconds, as for Whisper: times stay those of the whole file).
Answer: {language, duration, segments: [{start, end, text, words?: [{start, end, word}]}]}: from Cohere one segment for the whole stretch, since
it gives no sentence times; from Parakeet one segment a sentence (or up to a pause)."""

import os

from protocol import ParamError, serve
from whisper import decode  # ffmpeg to 16 kHz mono float32 (the same dir is on sys.path as for protocol)

RATE = 16000
M = {}
MODES = ("verbatim", "clean")
KEYS = {"language", "transcript_mode", "word_timestamps"}
ENGINES = ("cohere", "parakeet")
WINDOW_S, OVERLAP_S = 120.0, 10.0
PAUSE_S = 1.0  # a silence this long ends a segment even without a full stop


def load(model, models_dir):
    import torch
    import transformers

    opts = model.get("options") or {}
    engine = opts.get("engine", "cohere")
    if engine not in ENGINES:
        raise ParamError(f"unknown engine {engine!r}")
    AutoProcessor = transformers.AutoProcessor
    auto = transformers.AutoModelForTDT if engine == "parakeet" else transformers.AutoModelForSpeechSeq2Seq
    cuda = torch.cuda.is_available()
    kw = dict(cache_dir=os.path.join(models_dir, "hf"))
    M["processor"] = AutoProcessor.from_pretrained(model["name"], **kw)
    M["model"] = (
        auto.from_pretrained(model["name"], dtype=torch.bfloat16 if cuda else torch.float32, **kw)
        .to("cuda" if cuda else "cpu")
        .eval()
    )
    M["device"] = "cuda" if cuda else "cpu"
    M["engine"] = engine
    return dict(device=M["device"], params_m=round(sum(p.numel() for p in M["model"].parameters()) / 1e6))


def _r(v):
    return round(float(v), 3)


def words_of(tokens):
    """Words from the processor's timed tokens: a token that starts with a space starts a word; one without (a word's later piece, punctuation)
    joins the word before it. Words keep their leading space, as Whisper's do."""
    words = []
    for t in tokens:
        text = t["token"]
        if not words or text.startswith(" "):
            words.append(dict(word=" " + text.lstrip(), start=float(t["start"]), end=float(t["end"])))
        else:
            words[-1]["word"] += text
            words[-1]["end"] = max(words[-1]["end"], float(t["end"]))
    return [w for w in words if w["word"].strip()]


def sentences(words):
    """Words grouped into segments, cut after a full stop, question or exclamation mark, and at pauses."""
    out = []
    for w in words:
        if not out or out[-1][-1]["word"].endswith((".", "?", "!")) or w["start"] - out[-1][-1]["end"] >= PAUSE_S:
            out.append([])
        out[-1].append(w)
    return out


def windows(n, size, overlap):
    """(start, end, keep_from, keep_to) in samples: windows of `size` sharing `overlap`, and the part of each whose words are taken."""
    starts = [0]
    while starts[-1] + size < n:
        starts.append(starts[-1] + size - overlap)
    out = []
    for i, a in enumerate(starts):
        lo = 0 if i == 0 else a + overlap // 2
        hi = n if i == len(starts) - 1 else a + size - overlap // 2
        out.append((a, min(a + size, n), lo, hi))
    return out


def run_parakeet(audio, off, lang, want_words):
    import torch

    proc, model = M["processor"], M["model"]
    words = []
    for a, b, lo, hi in windows(len(audio), int(WINDOW_S * RATE), int(OVERLAP_S * RATE)):
        inputs = proc(audio[a:b], sampling_rate=RATE).to(M["device"], dtype=model.dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, return_dict_in_generate=True)
        _, stamps = proc.decode(out.sequences, durations=out.durations, skip_special_tokens=True)
        for w in words_of(stamps[0]):
            start, end = w["start"] + a / RATE, w["end"] + a / RATE
            if lo <= (start + end) / 2 * RATE < hi or (hi == len(audio) and start * RATE >= lo):
                words.append(dict(word=w["word"], start=start, end=end))
    segments = []
    for group in sentences(words):
        seg = dict(
            start=_r(off + group[0]["start"]),
            end=_r(off + group[-1]["end"]),
            text="".join(w["word"] for w in group).strip(),
        )
        if want_words:
            seg["words"] = [dict(start=_r(off + w["start"]), end=_r(off + w["end"]), word=w["word"]) for w in group]
        segments.append(seg)
    return dict(language=lang, duration=_r(len(audio) / RATE), segments=segments)


def run(params):
    params = {k: v for k, v in params.items() if k != "out_dir"}
    path = params.get("path")
    if not isinstance(path, str) or not os.path.isfile(path):
        raise ParamError(f"no such audio file: {path!r}")
    unknown = set(params) - KEYS - {"path", "clip"}
    if unknown:
        raise ParamError(f"unknown params {sorted(unknown)}")
    clip = params.get("clip")
    if clip is not None and (not isinstance(clip, list) or len(clip) != 2):
        raise ParamError("clip is [start, end] in seconds")
    mode = params.get("transcript_mode", "verbatim")
    if mode not in MODES:
        raise ParamError(f"transcript_mode is one of {MODES}")
    lang = params.get("language")
    audio, off = decode(path, clip, RATE)
    duration = len(audio) / RATE
    if not len(audio):
        return dict(language=lang, duration=0.0, segments=[])
    if M.get("engine") == "parakeet":
        if "transcript_mode" in params:
            raise ParamError("parakeet has no transcript_mode")
        return run_parakeet(audio, off, lang, bool(params.get("word_timestamps")))
    import torch

    proc, model = M["processor"], M["model"]
    inputs = proc.apply_transcription_request(audio, language=lang, transcript_mode=mode, sampling_rate=RATE)
    chunks = inputs.get("audio_chunk_index")
    inputs = inputs.to(
        M["device"], dtype=model.dtype
    )  # casts the float features to the model's bfloat16; integer tensors keep their type
    words = bool(params.get("word_timestamps"))
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=1024, **(dict(return_alignment_logits=True) if words else {}))
    seqs = out.sequences if words else out
    text = proc.decode(seqs, skip_special_tokens=True, audio_chunk_index=chunks)[0].strip()
    seg = dict(start=_r(off), end=_r(off + duration), text=text)
    if words:
        al = proc.align_word_timestamps(
            proc.decode(seqs, skip_special_tokens=True),
            out.alignment_logits,
            inputs["attention_mask"],
            language=lang,
            audio_chunk_index=chunks,
        )
        al = al[0] if isinstance(al, list) else al
        seg["words"] = [
            dict(start=_r(off + c["timestamp"][0]), end=_r(off + c["timestamp"][1]), word=c["text"])
            for c in al["chunks"]
        ]
    return dict(language=lang, duration=_r(duration), segments=[seg] if text else [])


if __name__ == "__main__":
    serve(load, run)
