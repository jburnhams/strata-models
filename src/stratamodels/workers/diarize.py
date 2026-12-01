"""Who spoke when (role `diarize`): the stretches of a recording each voice speaks in, the voices anonymous (S1, S2, ... in order of first
speech), overlap kept, and on request one audio track per voice. Asked for 2026-11-30 for strata-reels (a tape's soundtrack split by
speaker, whatever else is done with it) and for naming people by voice later (voice-research `voice-design/speaker-recognition.md`).

Three engines, each in a venv of its own (scripts/setup_worker_venv.sh diarize-pyannote | diarize-diarizen | diarize-nemo), because they pin
different torches (DiariZen 2.1, NeMo a recent one) and different pyannotes (DiariZen vendors its own 3.x):
  pyannote   pyannote.audio 4 with `pyannote/speaker-diarization-community-1` (CC BY 4.0, gated: accept its conditions on Hugging Face and
             give the service HF_TOKEN). Segmentation, embeddings, clustering. Telemetry is turned off here (PYANNOTE_METRICS_ENABLED=0).
  diarizen   DiariZen (BUT): pyannote's pipeline with WavLM-Large pruned by 80 % as the local model; the best open model on most public sets
             (VoxConverse 9.1, MSDWild 15.8 % DER). Code MIT, weights CC BY-NC 4.0 (a private archive is non-commercial). About 5.8 GB on
             the card for half an hour of audio, and slower than real time on a CPU.
  nemotron   NVIDIA Nemotron 3 Diarization (NeMo's SortformerEncLabelModel, about 100M parameters, up to 8 voices, OpenMDW-1.1): one end to end
             model, no clustering; options.latency picks the streaming settings its card gives (`offline` 30.4 s, `low` 1.04 s, ...).
The evals `diarize-vhs-mix` and `diarize-vhs` choose between them.

Every engine is given the same 16 kHz mono WAV of the clip (ffmpeg's downmix), so only the model differs; times in the answer are the file's.

params:
  path          any file ffmpeg reads (a video's first audio stream)
  clip          [start, end] seconds to diarize (default the whole file)
  num_speakers  how many voices there are, when known; or min_speakers / max_speakers (pyannote and diarizen; nemotron ignores them and says so)
  min_turn_s    turns shorter than this are dropped (default 0: keep what the model says)
  tracks        true: also write one FLAC per voice, the source's own sound (its rate and channels) silenced outside that voice's turns,
                each turn widened by pad_s (0.15) with fade_s (0.02) ramps, so a word's edges are not cut; the clip's length, so the tracks
                line up with the video. It is a mask, not a separation: where two people talk at once both tracks hold both.
  out_dir       set by the runtime (<data>/generated/<date>/, whatever a caller sends); tracks go in a folder of the job's own inside it
Answer: {turns: [{start, end, speaker}], speakers: [{id, seconds, turns, first}], speech_s, overlap_s, duration, clip, tracks?: [{speaker,
path}], ignored?: [param, ...], engine, device, seconds, model}."""

import os
import re
import subprocess
import tempfile
import time

from protocol import ParamError, serve

RATE = 16000  # what all three models take
# the first audio stream, as probe() reads it: left alone ffmpeg picks the stream with the most channels (a tape digitised with a
# commentary track, or a 5.1 mix after a stereo one), so the WAV, the probe and the tracks could each hear a different soundtrack
FIRST_AUDIO = ("-map", "0:a:0", "-vn")
TRACK_BLOCK_S = 10.0  # tracks are written a block at a time, so an hour of tape never sits in memory
ENGINES = ("pyannote", "diarizen", "nemotron")
# Nemotron 3 Diarization's streaming settings, from its model card (2026-09-23), in 80 ms frames:
# (spkcache_len, fifo_len, chunk_len, chunk_right_context, spkcache_update_period)
NEMOTRON_LATENCY = {
    "offline": (264, 40, 340, 40, 300),  # 30.4 s: the most accurate, and what a whole file wants
    "low": (264, 264, 9, 4, 222),  # 1.04 s
    "very_low": (264, 264, 6, 2, 222),  # 0.64 s
    "ultra_low": (264, 264, 3, 1, 222),  # 0.32 s
}
M = {}


def hf_token(environ=os.environ, home=os.path.expanduser("~")):
    """HF_TOKEN, else the token `hf auth login` saved: the runtime moves HF_HOME to <models>/hf, so the hub no longer looks in the
    default place by itself, and a machine logged in once should not need the token written into the service's environment too."""
    if environ.get("HF_TOKEN"):
        return environ["HF_TOKEN"]
    for path in (
        environ.get("HF_TOKEN_PATH"),
        os.path.join(environ.get("HF_HOME") or "", "token"),
        os.path.join(home, ".cache", "huggingface", "token"),
    ):
        if path and os.path.isfile(path):
            with open(path) as f:
                if t := f.read().strip():
                    return t
    return None


def load(model, models_dir):
    opts = model.get("options") or {}
    engine = opts.get("engine")
    if engine not in ENGINES:
        raise ValueError(f"options.engine must be one of {', '.join(ENGINES)}: {engine!r}")
    os.environ["PYANNOTE_METRICS_ENABLED"] = (
        "0"  # pyannote.audio's usage telemetry: nothing about the archive leaves the machine
    )
    from importlib.metadata import version

    import torch

    cuda = torch.cuda.is_available() and opts.get("device") != "cpu"
    device = torch.device("cuda" if cuda else "cpu")
    token = hf_token()
    if token:
        os.environ["HF_TOKEN"] = token  # for every hub download below, the engines' own included
    M.clear()
    M.update(key=model["key"], engine=engine, opts=opts, device=device.type)
    if engine == "pyannote":
        from pyannote.audio import Pipeline

        pipe = Pipeline.from_pretrained(model["name"], token=token)
        if pipe is None:  # pyannote answers None, not an error, for a gated model it may not fetch
            raise RuntimeError(
                f"could not fetch {model['name']}: accept its conditions on Hugging Face and give the service HF_TOKEN"
            )
        pipe.to(device)
        M["pipe"], M["version"] = pipe, f"pyannote.audio {version('pyannote.audio')}"
    elif engine == "diarizen":
        from diarizen.pipelines.inference import DiariZenPipeline

        pipe = DiariZenPipeline.from_pretrained(model["name"])
        # its config scores 32 sixteen-second windows at once, which took more than 10 GB on a 93 s clip (omarchy, 2026-11-30); at 8 an
        # hour's tape peaks near 3 GB and the answer is the same, only the batching changes
        batch = int(opts.get("batch_size", 8))
        pipe._segmentation.batch_size = batch
        pipe.embedding_batch_size = batch
        pipe.to(device)
        M["pipe"], M["version"] = pipe, f"diarizen {version('diarizen')}, torch {torch.__version__}"
    else:
        from nemo.collections.asr.models import SortformerEncLabelModel

        net = SortformerEncLabelModel.from_pretrained(model["name"])
        net.eval()
        net.to(device)
        latency = opts.get("latency", "offline")
        if latency not in NEMOTRON_LATENCY:
            raise ValueError(f"options.latency must be one of {', '.join(NEMOTRON_LATENCY)}: {latency!r}")
        m = net.sortformer_modules
        m.spkcache_len, m.fifo_len, m.chunk_len, m.chunk_right_context, m.spkcache_update_period = NEMOTRON_LATENCY[
            latency
        ]
        net._check_streaming_parameters()
        M["net"], M["version"] = net, f"nemo-toolkit {version('nemo-toolkit')} ({latency})"
    return dict(engine=M["version"], device=M["device"])


# ---- the engines: each takes the 16 kHz WAV and the speaker hints, and answers [(start, end, label)] in the WAV's seconds -------------


def run_pyannote(wav, hints):
    out = M["pipe"](wav, **hints)
    ann = getattr(
        out, "speaker_diarization", out
    )  # pyannote.audio 4 answers an object holding the Annotation; 3.x the Annotation itself
    return [(t.start, t.end, str(label)) for t, _, label in ann.itertracks(yield_label=True)]


def run_diarizen(wav, hints):
    pipe = M["pipe"]
    # DiariZen's pipeline takes the bounds from its config, not from the call: set them for this job, then put them back
    keep = pipe.min_speakers, pipe.max_speakers
    n = hints.get("num_speakers")
    pipe.min_speakers = n or hints.get("min_speakers") or keep[0]
    pipe.max_speakers = n or hints.get("max_speakers") or keep[1]
    try:
        ann = pipe(wav)
    finally:
        pipe.min_speakers, pipe.max_speakers = keep
    return [(t.start, t.end, str(label)) for t, _, label in ann.itertracks(yield_label=True)]


def parse_nemo(segments):
    """NeMo's answer for one file: a segment is 'begin end speaker_N' (commas or spaces) or a list of the same three."""
    out = []
    for s in segments:
        parts = re.split(r"[,\s]+", s.strip()) if isinstance(s, str) else list(s)
        if len(parts) != 3:
            raise RuntimeError(f"unexpected segment from NeMo: {s!r}")
        out.append((float(parts[0]), float(parts[1]), str(parts[2])))
    return out


def run_nemotron(wav, hints):
    return parse_nemo(M["net"].diarize(audio=[wav], batch_size=1)[0])


RUN = dict(pyannote=run_pyannote, diarizen=run_diarizen, nemotron=run_nemotron)


# ---- shared: the clip in, the answer out ------------------------------------------------------------------------------------------------


def tidy(segments, offset, min_turn_s=0.0):
    """Turns in the file's seconds, sorted, each label renamed S1, S2, ... in the order the voices first speak (so two runs and two engines
    name the same voice alike when they agree), and those under min_turn_s dropped."""
    segs = sorted((float(a), float(b), lab) for a, b, lab in segments if float(b) - float(a) > max(min_turn_s, 0.0))
    names = {}
    for _, _, lab in segs:
        names.setdefault(lab, f"S{len(names) + 1}")
    return [dict(start=round(a + offset, 3), end=round(b + offset, 3), speaker=names[lab]) for a, b, lab in segs]


def merged(spans, join=0.0):
    """Spans [(a, b)] sorted and joined where they overlap or lie within `join` of each other."""
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + join:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def summary(turns):
    """Per voice: seconds spoken, turns and first word; and the seconds anyone speaks and two or more speak at once."""
    speakers = {}
    for t in turns:
        s = speakers.setdefault(t["speaker"], dict(id=t["speaker"], seconds=0.0, turns=0, first=t["start"]))
        s["turns"] += 1
        s["first"] = min(s["first"], t["start"])
    for sid, s in speakers.items():
        s["seconds"] = round(
            sum(b - a for a, b in merged([(t["start"], t["end"]) for t in turns if t["speaker"] == sid])), 3
        )
    edges = sorted([(t["start"], 1) for t in turns] + [(t["end"], -1) for t in turns])
    speech = overlap = 0.0
    live, last = 0, None
    for at, step in edges:
        if last is not None:
            speech += (at - last) if live >= 1 else 0.0
            overlap += (at - last) if live >= 2 else 0.0
        live, last = live + step, at
    return list(speakers.values()), round(speech, 3), round(overlap, 3)


def gain_points(turns, pad_s, fade_s):
    """Each voice's gain as breakpoints (times, values) for np.interp: 1 through its turns widened by pad_s, ramps of fade_s, 0 elsewhere."""
    out = {}
    for sid in dict.fromkeys(t["speaker"] for t in turns):
        spans = merged([(t["start"] - pad_s, t["end"] + pad_s) for t in turns if t["speaker"] == sid], join=2 * fade_s)
        xs, ys = [], []
        for a, b in spans:
            xs += [a - fade_s, a, b, b + fade_s]
            ys += [0.0, 1.0, 1.0, 0.0]
        out[sid] = (xs, ys)
    return out


def probe(path, run=subprocess.run):
    """(sample rate, channels) of the first audio stream."""
    p = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels",
            "-of",
            "csv=p=0",
            path,
        ],
        capture_output=True,
        text=True,
    )
    try:
        rate, channels = (int(x) for x in p.stdout.strip().split(",")[:2])
    except ValueError:
        raise ParamError(f"{path}: no audio stream ({p.stderr.strip()[-200:]})") from None
    return rate, channels


def clip_args(clip):
    return ["-ss", f"{clip[0]:.3f}", "-to", f"{clip[1]:.3f}"] if clip else []


def write_tracks(path, clip, turns, out_dir, pad_s, fade_s, popen=subprocess.Popen, run=subprocess.run):
    """One FLAC per voice from the source's own sound, written block by block through one ffmpeg reader and one encoder per voice."""
    import numpy as np

    rate, channels = probe(path, run)
    offset = clip[0] if clip else 0.0
    points = gain_points(turns, pad_s, fade_s)
    os.makedirs(out_dir, exist_ok=True)
    stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(os.path.basename(path))[0])[:60]
    span = f"-{offset:.0f}s" if clip else ""
    # a folder of this job's own: two jobs on the same file on one day (another model, clip or pad) share out_dir and a stem,
    # and the encoder's -y would otherwise overwrite the tracks an earlier answer points to
    out_dir = tempfile.mkdtemp(prefix=f"{stem}{span}-", dir=out_dir)
    raw = ["-f", "s16le", "-ar", str(rate), "-ac", str(channels)]
    reader = popen(
        ["ffmpeg", "-nostdin", "-v", "error", *clip_args(clip), "-i", path, *FIRST_AUDIO, *raw, "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    writers, paths = {}, {}
    try:
        for sid in points:
            paths[sid] = os.path.join(out_dir, f"{stem}{span}-{sid}.flac")
            writers[sid] = popen(
                ["ffmpeg", "-nostdin", "-v", "error", "-y", *raw, "-i", "-", "-c:a", "flac", paths[sid]],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        frame = 2 * channels
        block = int(TRACK_BLOCK_S * rate) * frame
        done = 0  # samples (per channel) written so far
        while True:
            data = reader.stdout.read(block)
            if not data:
                break
            data = data[: len(data) // frame * frame]
            pcm = np.frombuffer(data, np.int16).reshape(-1, channels).astype(np.float32)
            t = offset + (done + np.arange(len(pcm))) / rate
            for sid, (xs, ys) in points.items():
                g = np.interp(t, xs, ys, left=0.0, right=0.0)[:, None]
                writers[sid].stdin.write((pcm * g).round().astype(np.int16).tobytes())
            done += len(pcm)
        if reader.wait() != 0:
            raise ParamError(
                f"ffmpeg could not read the sound of {path}: {reader.stderr.read().decode(errors='replace')[-300:]}"
            )
    finally:
        for w in writers.values():
            w.stdin.close()
        bad = [sid for sid, w in writers.items() if w.wait() != 0]
        if reader.poll() is None:
            reader.kill()
            reader.wait()
    if bad:
        raise RuntimeError(f"ffmpeg could not write the tracks of {', '.join(bad)}")
    return [dict(speaker=sid, path=paths[sid]) for sid in points]


def to_wav(path, clip, dest, run=subprocess.run):
    """The clip as 16 kHz mono 16-bit WAV, what every engine is given."""
    p = run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            *clip_args(clip),
            "-i",
            path,
            *FIRST_AUDIO,
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-c:a",
            "pcm_s16le",
            dest,
        ],
        capture_output=True,
    )
    if p.returncode != 0 or not os.path.isfile(dest) or os.path.getsize(dest) <= 44:
        raise ParamError(
            f"ffmpeg could not read the sound of {path}: {p.stderr.decode(errors='replace').strip()[-300:] or 'no audio in the clip'}"
        )
    return (os.path.getsize(dest) - 44) / 2 / RATE


def check(params):
    """The job's settings, checked: (path, clip, hints, min_turn_s, tracks, pad_s, fade_s)."""
    known = {
        "path",
        "clip",
        "num_speakers",
        "min_speakers",
        "max_speakers",
        "min_turn_s",
        "tracks",
        "pad_s",
        "fade_s",
        "out_dir",
    }
    unknown = set(params) - known
    if unknown:
        raise ParamError(f"unknown params: {sorted(unknown)}")
    path = params.get("path")
    if not isinstance(path, str) or not os.path.isfile(path):
        raise ParamError(f"no such file: {path!r}")
    clip = params.get("clip")
    if clip is not None:
        if not isinstance(clip, (list, tuple)) or len(clip) != 2:
            raise ParamError(f"clip must be [start, end] in seconds: {clip!r}")
        clip = (float(clip[0]), float(clip[1]))
        if not 0 <= clip[0] < clip[1]:
            raise ParamError(f"clip must be [start, end] with 0 <= start < end: {clip!r}")
    hints = {}
    for k in ("num_speakers", "min_speakers", "max_speakers"):
        if params.get(k) is not None:
            v = params[k]
            if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 20:
                raise ParamError(f"{k} must be a whole number from 1 to 20: {v!r}")
            hints[k] = v
    if "num_speakers" in hints and ({"min_speakers", "max_speakers"} & set(hints)):
        raise ParamError("give num_speakers or min_speakers/max_speakers, not both")
    if hints.get("min_speakers", 1) > hints.get("max_speakers", 20):
        raise ParamError(f"min_speakers is more than max_speakers: {hints}")
    tracks = params.get("tracks", False)
    if not isinstance(tracks, bool):
        raise ParamError(f"tracks must be true or false: {tracks!r}")
    nums = {}
    for k, default, high in (("min_turn_s", 0.0, 10.0), ("pad_s", 0.15, 2.0), ("fade_s", 0.02, 0.5)):
        v = params.get(k, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= high:
            raise ParamError(f"{k} must be a number from 0 to {high}: {v!r}")
        nums[k] = float(v)
    return path, clip, hints, nums["min_turn_s"], tracks, nums["pad_s"], nums["fade_s"]


def run(params):
    path, clip, hints, min_turn_s, tracks, pad_s, fade_s = check(params)
    engine = M["engine"]
    ignored = sorted(hints) if engine == "nemotron" else []  # Sortformer counts the voices itself (at most 8)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="stratamodels-diarize-") as tmp:
        wav = os.path.join(tmp, "clip.wav")
        duration = to_wav(path, clip, wav)
        segments = RUN[engine](wav, {} if ignored else hints)
    turns = tidy(segments, clip[0] if clip else 0.0, min_turn_s)
    speakers, speech, overlap = summary(turns)
    result = dict(
        turns=turns,
        speakers=speakers,
        speech_s=speech,
        overlap_s=overlap,
        duration=round(duration, 3),
        clip=list(clip) if clip else None,
    )
    if tracks:
        out_dir = params.get("out_dir") or os.path.join(os.path.dirname(os.path.abspath(path)), "speakers")
        result["tracks"] = write_tracks(path, clip, turns, out_dir, pad_s, fade_s) if turns else []
    if ignored:
        result["ignored"] = ignored
    result.update(engine=M["version"], device=M["device"], seconds=round(time.monotonic() - t0, 3), model=M["key"])
    return result


if __name__ == "__main__":
    serve(load, run)
