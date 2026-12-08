"""Speech recognition models that are not Whisper (role `transcribe`), run as a venv-worker (see stratamodels/runtimes/worker.py) in a venv of
their own (`scripts/setup_worker_venv.sh asr-cohere`). Answers in the same shape as workers/whisper.py, so the transcribe evals and the apps
that call the role read either.

Engines (the model's `options.engine`):
  cohere   Cohere Transcribe (03-2026, 2.0 and 2.0 Nano; Apache-2.0) through transformers' CohereAsr models (needs transformers from main until the
           release that carries cohere_asr_v2). The processor cuts long audio into chunks and joins them again, so a long file needs no help here.
           It does not make up silence's words the way Whisper can, but it has no initial_prompt, vocabulary biasing or beam size.

params: path (an audio or video file ffmpeg can read); language (ISO code; omitted: the model detects it); transcript_mode (verbatim | clean;
default verbatim, which keeps fillers like the references of the evals do); word_timestamps (default false: it needs torchaudio and a second
pass over the encoder; true adds `words`); clip [start, end] (seconds, as for Whisper: times stay those of the whole file).
Answer: {language, duration, segments: [{start, end, text, words?: [{start, end, word}]}]}: one segment for the whole stretch, since the model
gives no sentence times."""

import os

from protocol import ParamError, serve
from whisper import decode  # ffmpeg to 16 kHz mono float32 (the same dir is on sys.path as for protocol)

RATE = 16000
M = {}
MODES = ("verbatim", "clean")
KEYS = {"language", "transcript_mode", "word_timestamps"}


def load(model, models_dir):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    opts = model.get("options") or {}
    if opts.get("engine", "cohere") != "cohere":
        raise ParamError(f"unknown engine {opts.get('engine')!r}")
    cuda = torch.cuda.is_available()
    kw = dict(cache_dir=os.path.join(models_dir, "hf"))
    M["processor"] = AutoProcessor.from_pretrained(model["name"], **kw)
    M["model"] = (
        AutoModelForSpeechSeq2Seq.from_pretrained(model["name"], dtype=torch.bfloat16 if cuda else torch.float32, **kw)
        .to("cuda" if cuda else "cpu")
        .eval()
    )
    M["device"] = "cuda" if cuda else "cpu"
    return dict(device=M["device"], params_m=round(sum(p.numel() for p in M["model"].parameters()) / 1e6))


def _r(v):
    return round(float(v), 3)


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
