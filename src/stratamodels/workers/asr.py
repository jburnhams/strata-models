"""Speech recognition models that are not Whisper (role `transcribe`), run as a venv-worker (see stratamodels/runtimes/worker.py) in a venv of
their own (`scripts/setup_worker_venv.sh asr-cohere`). Takes the requests workers/whisper.py takes and answers in the same shape, so an app
moves between them without changing its request: `model = "medium"` is Cohere Transcribe 2.0, `"small"` Parakeet; no size is the role's
default, Whisper turbo.

Engines (the model's `options.engine`):
  cohere   Cohere Transcribe (03-2026, 2.0 and 2.0 Nano; Apache-2.0) through transformers' CohereAsr models (needs transformers from main until the
           release that carries cohere_asr_v2). The processor cuts long audio into chunks and joins them again. Word times come from a second,
           alignment pass (torchaudio).
  parakeet NVIDIA Parakeet TDT (0.6B v3; CC-BY-4.0) through transformers' ParakeetForTDT (also from main). It always times its words; it
           detects the language itself (`language` is only echoed back). Long audio is read in windows of WINDOW_S with OVERLAP_S shared, each
           word taken from the window it sits deepest in.

params: path (an audio or video file ffmpeg can read); language (ISO code; omitted: the model detects it); word_timestamps (default true);
vad_filter (default false: Silero finds the speech, and only that is heard, in chunks of at most CHUNK_S); clip [start, end] (seconds, as for
Whisper: times stay those of the whole file); transcript_mode (cohere only: clean, the default, leaves fillers and restarts out as Whisper
does; verbatim keeps them). Whisper's tuning knobs (beam_size, condition_on_previous_text, initial_prompt, temperature) are accepted and do
nothing: these models have no equivalent. task=translate and detect_language_only are refused (Whisper only).
Answer: {language, duration, segments: [{start, end, text, words?: [{start, end, word}]}]}: one segment a sentence (or up to a pause). No
language_probability, avg_logprob, no_speech_prob or word probability: these models give none."""

import os

from protocol import ParamError, serve
from whisper import decode  # ffmpeg to 16 kHz mono float32 (the same dir is on sys.path as for protocol)

RATE = 16000
M = {}
MODES = ("verbatim", "clean")
KEYS = {"language", "transcript_mode", "word_timestamps", "vad_filter", "task"}
IGNORED = {"beam_size", "condition_on_previous_text", "initial_prompt", "temperature"}
ENGINES = ("cohere", "parakeet")
WINDOW_S, OVERLAP_S = 120.0, 10.0
CHUNK_S, JOIN_S = (
    20.0,
    1.0,
)  # vad_filter: speech spans closer than JOIN_S go together, up to CHUNK_S (as the evals cut it)
PAUSE_S = 1.0  # a silence this long ends a segment even without a full stop


def load(model, models_dir):
    import torch
    import transformers

    opts = model.get("options") or {}
    engine = opts.get("engine", "cohere")
    if engine not in ENGINES:
        raise ParamError(f"unknown engine {engine!r}")
    auto = transformers.AutoModelForTDT if engine == "parakeet" else transformers.AutoModelForSpeechSeq2Seq
    cuda = torch.cuda.is_available()
    kw = dict(cache_dir=os.path.join(models_dir, "hf"))
    M["processor"] = transformers.AutoProcessor.from_pretrained(model["name"], **kw)
    M["model"] = (
        auto.from_pretrained(model["name"], dtype=torch.bfloat16 if cuda else torch.float32, **kw)
        .to("cuda" if cuda else "cpu")
        .eval()
    )
    M["device"] = "cuda" if cuda else "cpu"
    M["engine"] = engine
    M.pop("vad", None)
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


def join_spans(spans, join, longest):
    """Speech spans [(start, end)] in samples, neighbours closer than `join` put together while the whole stays within `longest`."""
    out = []
    for a, b in spans:
        if out and a - out[-1][1] < join and b - out[-1][0] <= longest:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def speech_chunks(audio):
    """Where the speech is (Silero VAD, from the silero-vad package), as chunks for the model."""
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    if "vad" not in M:
        M["vad"] = load_silero_vad()
    spans = get_speech_timestamps(
        torch.from_numpy(audio.copy()),
        M["vad"],
        sampling_rate=RATE,
        min_silence_duration_ms=500,
        speech_pad_ms=200,
        max_speech_duration_s=CHUNK_S,
    )
    return join_spans([(s["start"], s["end"]) for s in spans], JOIN_S * RATE, CHUNK_S * RATE)


def parakeet_words(audio, lang, mode):
    """[{word, start, end}] of the audio, in its own seconds."""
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
    return words


def cohere_words(audio, lang, mode):
    """[{word, start, end}] of the audio, in its own seconds."""
    import torch

    proc, model = M["processor"], M["model"]
    inputs = proc.apply_transcription_request(audio, language=lang, transcript_mode=mode, sampling_rate=RATE)
    chunks = inputs.get("audio_chunk_index")
    # to the model's type too: the audio features come as float32 and the model is bfloat16 on the GPU (integer tensors keep theirs)
    inputs = inputs.to(M["device"], dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=1024, return_alignment_logits=True)
    text = proc.decode(out.sequences, skip_special_tokens=True, audio_chunk_index=chunks)[0].strip()
    if not text:
        return []
    al = proc.align_word_timestamps(
        proc.decode(out.sequences, skip_special_tokens=True),
        out.alignment_logits,
        inputs["attention_mask"],
        language=lang,
        audio_chunk_index=chunks,
    )
    al = al[0] if isinstance(al, list) else al
    words = [
        dict(word=" " + c["text"].strip(), start=float(c["timestamp"][0]), end=float(c["timestamp"][1]))
        for c in al["chunks"]
        if c["text"].strip()
    ]
    return words or [
        dict(word=" " + text, start=0.0, end=len(audio) / RATE)
    ]  # text it could not align keeps the stretch's times


def run(params):
    params = {k: v for k, v in params.items() if k != "out_dir"}
    path = params.get("path")
    if not isinstance(path, str) or not os.path.isfile(path):
        raise ParamError(f"no such audio file: {path!r}")
    if params.get("detect_language_only"):
        raise ParamError("detect_language_only is Whisper's: leave the size out or name a Whisper model")
    unknown = set(params) - KEYS - IGNORED - {"path", "clip", "detect_language_only"}
    if unknown:
        raise ParamError(f"unknown params {sorted(unknown)}")
    if params.get("task", "transcribe") != "transcribe":
        raise ParamError("only task=transcribe: translation is Whisper's")
    clip = params.get("clip")
    if clip is not None and (not isinstance(clip, list) or len(clip) != 2):
        raise ParamError("clip is [start, end] in seconds")
    engine = M.get("engine", "cohere")
    if engine == "parakeet" and "transcript_mode" in params:
        raise ParamError("parakeet has no transcript_mode")
    mode = params.get("transcript_mode", "clean")
    if mode not in MODES:
        raise ParamError(f"transcript_mode is one of {MODES}")
    lang = params.get("language")
    audio, off = decode(path, clip, RATE)
    if not len(audio):
        return dict(language=lang, duration=0.0, segments=[])
    hear = parakeet_words if engine == "parakeet" else cohere_words
    chunks = speech_chunks(audio) if params.get("vad_filter") else [(0, len(audio))]
    segments = []
    for a, b in chunks:
        at = off + a / RATE
        for group in sentences(hear(audio[a:b], lang, mode)):
            seg = dict(
                start=_r(at + group[0]["start"]),
                end=_r(at + group[-1]["end"]),
                text="".join(w["word"] for w in group).strip(),
            )
            if params.get("word_timestamps", True):
                seg["words"] = [dict(start=_r(at + w["start"]), end=_r(at + w["end"]), word=w["word"]) for w in group]
            segments.append(seg)
    return dict(language=lang, duration=_r(len(audio) / RATE), segments=segments)


if __name__ == "__main__":
    serve(load, run)
