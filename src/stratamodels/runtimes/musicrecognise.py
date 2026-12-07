"""Which song is playing in a track, role `music-recognise`: the whole track in, the identified stretches out. Asked for by strata-reels,
which keeps the music stem of each tape's soundtrack (role `separate-audio`) and wants its music named where it plays.

Recognising a song takes a query per window of audio, and a tape is hours long, most of it speech or silence. So the work is split in two:

  1. find the music. The track is decoded to mono 16 kHz and cut into blocks of BLOCK_S (0.1 s). A block is music-like when it is loud
     enough (rms above MUSIC_DB) and tonal: the spectral flatness of 100-4000 Hz (geometric over arithmetic mean of its power; 0 = one
     pure tone, 1 = white noise) is under MUSIC_FLATNESS. Heuristic: speech is tonal too and hiss is not, so speech costs queries that
     find nothing, never a missed song. A window's coverage is the share of its blocks that are music-like.
  2. ask about the windows that cover the most music first. Windows of WINDOW_S (12 s: what the Shazam side of the matching needs; a
     segment of 15 s or more finds nothing there, per ShazamIO's docs) every HOP_S (6 s) are sorted by coverage (ties: earlier first) and
     taken in that order, skipping any that overlaps a stretch already named (a hit names its stretch, so a long song is asked about about
     once a window, not once a hop). A window that misses names nothing, so its neighbours are still asked. The job stops at max_queries queries, or when no window covers at least
     min_coverage of music, whichever comes first.

The recognition itself is a backend, the model's `backend` option, so the eval can compare them and the role can change without touching
the planner:
  audd     AudD's standard endpoint (api.audd.io): an HTTPS POST of the clip, api_token from the environment (AUDD_API_TOKEN, see keys.py).
           In-process with the standard library; the request is metered by AudD per call, so max_queries bounds the spend.
  shazamio the ShazamIO library (an unofficial client of Shazam's own endpoints, no key), run per clip by workers/shazam_probe.py in the
           `recognise` venv (scripts/setup_worker_venv.sh recognise), so the service does not depend on it.

Both are the same function in the end: clip (a WAV file) -> the song's {title, artist, url} or None when nothing matched. A backend that
fails (no key, the network, a quota error) raises RunError: the job fails and says why, instead of answering "no music found" as if it had
listened.

options (models.toml): backend ("audd" or "shazamio"), endpoint (AudD's URL, for tests and enterprise), venv (shazamio's, default
"recognise"), window_s, hop_s, min_coverage, max_queries, timeout_s (per clip), pause_s (seconds between clips), binary (the ffmpeg command, else `ffmpeg` on PATH).

params:
  path        the track: any file ffmpeg reads (a video's sound too)
  music       optional: the track's music stem (separate-audio's `music`). Used for both the finding and the recognising, so speech laid over
              the song does not hide it from the matcher. Without it the whole track is used.
  window_s, hop_s, min_coverage, max_queries   override the model's options for this job
Answer: {duration, backend, window_s, hop_s, windows, queried, music_s (seconds of music-like audio found), hits: [{start, end, title, artist,
url, backend}], named_music_s (the music-like seconds inside a hit), skipped (windows left out as already named), seconds, model}.
Times are seconds in the file (`music`'s when given: they are the same timeline)."""

import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import wave
from collections.abc import Callable
from typing import Any

import numpy as np
from strata_python import oslib

from stratamodels import keys
from stratamodels.runtimes import RunError

SAMPLE_RATE = 16000
BLOCK_S = 0.1
MUSIC_DB = -40.0  # rms of a block (dBFS) under which there is nothing to name
MUSIC_FLATNESS = 0.25  # spectral flatness of 100-4000 Hz under which a block is tonal enough to be music
BAND_HZ = (100.0, 4000.0)
FFT = 2048
CHUNK_BLOCKS = 600  # 60 s of audio at a time: bounded memory whatever the track's length
DECODE_TIMEOUT_S = 4 * 3600
DEFAULT_WINDOW_S = 12.0
DEFAULT_HOP_S = 6.0
DEFAULT_MIN_COVERAGE = 0.5
DEFAULT_MAX_QUERIES = 30
MAX_QUERIES = 30  # the most a job may ask for: AudD bills each query and the plan is 30 a job
DEFAULT_TIMEOUT_S = 60.0
AUDD_ENDPOINT = "https://api.audd.io/"
PROBE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "workers", "shazam_probe.py")
BACKENDS = ("audd", "shazamio")


def binary(option: str | None = None) -> str | None:
    if option:
        return option if os.path.isfile(option) else shutil.which(option)
    return shutil.which("ffmpeg")


def load(model: Any, models_dir: str) -> dict[str, Any]:
    opts: dict[str, Any] = dict(model.options)
    backend = str(opts.get("backend", ""))
    if backend not in BACKENDS:
        raise RunError(f"model {model.key}: backend must be one of {', '.join(BACKENDS)}, not {backend!r}")
    pause_s = float(opts.get("pause_s", 0.0))
    if (
        not 0.0 <= pause_s < float("inf")
    ):  # a negative or non-finite wait would only fail at the second query, after the first one's hits
        raise RunError(
            f"model {model.key}: pause_s must be a finite number of seconds, 0 or more, not {opts.get('pause_s')!r}"
        )
    exe = binary(opts.get("binary"))
    if not exe:
        raise RunError(
            "ffmpeg is not installed (pacman -S ffmpeg; apt install ffmpeg; brew install ffmpeg; choco install ffmpeg)"
        )
    handle: dict[str, Any] = dict(
        key=model.key,
        backend=backend,
        exe=exe,
        endpoint=str(opts.get("endpoint", AUDD_ENDPOINT)),
        window_s=float(opts.get("window_s", DEFAULT_WINDOW_S)),
        hop_s=float(opts.get("hop_s", DEFAULT_HOP_S)),
        min_coverage=float(opts.get("min_coverage", DEFAULT_MIN_COVERAGE)),
        max_queries=int(opts.get("max_queries", DEFAULT_MAX_QUERIES)),
        timeout_s=float(opts.get("timeout_s", DEFAULT_TIMEOUT_S)),
        pause_s=pause_s,
        python=None,
    )
    if backend == "shazamio":
        # the audd key is read when a job runs instead: a missing key fails that job by name, and the model still loads
        # the recognise venv is the default, as scripts/setup_worker_venv.sh says; an explicit venv option overrides it
        # the same rule as runtimes/worker.python_of: venv, else worker, else the default folder
        name = str(opts.get("venv") or opts.get("worker") or "recognise")
        root = name if os.path.isabs(name) else os.path.join(models_dir, "venvs", name)
        python = oslib.venv_python(root)
        if not os.path.isfile(python):
            # setup_worker_venv.sh builds only its listed names: `recognise` is one; a worker or venv folder with another name is not
            raise RunError(
                f"the shazamio venv is not set up at {root} (the folder load checked). scripts/setup_worker_venv.sh builds only its "
                "listed names, so create this one by hand with uv (or name `recognise` to use the default)"
            )
        handle["python"] = python
    return handle


def decode(exe: str, path: str) -> np.ndarray:
    """The track as mono 16 kHz samples in [-1, 1) (ffmpeg's s16le, read as float). Its video, if any, is dropped."""
    cmd = [
        exe,
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        os.path.abspath(path),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",
        "-",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=DECODE_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired as e:
        raise RunError(f"ffmpeg took over {DECODE_TIMEOUT_S} s decoding {path}") from e
    if out.returncode != 0 or not out.stdout:
        raise RunError(
            f"ffmpeg could not read the sound of {path}: {out.stderr.decode(errors='replace').strip()[-500:]}"
        )
    return np.frombuffer(out.stdout[: len(out.stdout) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0


def music_blocks(samples: np.ndarray) -> np.ndarray:
    """One bool per BLOCK_S block: music-like (loud enough and tonal). A block's flatness is taken over its 100-4000 Hz power spectrum,
    zero-padded to FFT points and Hann-windowed, so blocks of 1600 samples share one resolution. Done CHUNK_BLOCKS at a time: a two-hour
    track at once held its spectra as a 1.5 GB matrix (CodeRabbit, PR #260)."""
    per = int(round(BLOCK_S * SAMPLE_RATE))
    n = len(samples) // per
    out = np.zeros(n, dtype=bool)
    freqs = np.fft.rfftfreq(FFT, d=1.0 / SAMPLE_RATE)
    band_bins = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
    window = np.hanning(per)
    for start in range(0, n, CHUNK_BLOCKS):
        stop = min(n, start + CHUNK_BLOCKS)
        blocks = samples[start * per : stop * per].reshape(stop - start, per).astype(np.float64)
        rms = np.sqrt(np.mean(blocks**2, axis=1))
        loud = 20 * np.log10(rms + 1e-12) > MUSIC_DB
        spec = np.abs(np.fft.rfft(blocks * window, n=FFT, axis=1)) ** 2
        band = spec[:, band_bins] + 1e-12
        flatness = np.exp(np.mean(np.log(band), axis=1)) / np.mean(band, axis=1)
        out[start:stop] = loud & (flatness < MUSIC_FLATNESS)
    return out


def windows(duration: float, window_s: float, hop_s: float) -> list[tuple[float, float]]:
    """Every window of `window_s` starting each `hop_s` that fits in the track; a track shorter than one window is one window."""
    if duration <= window_s:
        return [(0.0, duration)] if duration > 0 else []
    starts = np.arange(0.0, duration - window_s + 1e-9, hop_s)
    return [(float(s), float(s + window_s)) for s in starts]


def coverage(flags: np.ndarray, spans: list[tuple[float, float]]) -> list[float]:
    """The share of each window's blocks that are music-like."""
    out: list[float] = []
    for a, b in spans:
        i, j = int(a / BLOCK_S), max(int(a / BLOCK_S) + 1, int(round(b / BLOCK_S)))
        part = flags[i : min(j, len(flags))]
        out.append(float(np.mean(part)) if len(part) else 0.0)
    return out


def prioritise(cover: list[float], spans: list[tuple[float, float]], min_coverage: float) -> list[int]:
    """Indices of the windows worth a query, the most music first (ties: earlier first); a window with less than `min_coverage` is left out."""
    order = sorted(range(len(cover)), key=lambda i: (-cover[i], spans[i][0]))
    return [i for i in order if cover[i] >= min_coverage]


def overlaps_named(span: tuple[float, float], named: list[tuple[float, float]]) -> bool:
    """Whether a window overlaps a named stretch at all. Any overlap, not half a window: with hops of half a window a neighbour of a long song
    overlaps its named stretch by exactly half, and half-overlap skipping would still ask about every hop of the song. A song that starts
    inside a named window is picked up by the first window past its end, at most one window late."""
    return any(min(span[1], b) - max(span[0], a) > 0 for a, b in named)


def wav_bytes(samples: np.ndarray) -> bytes:
    """A mono 16-bit WAV of samples at SAMPLE_RATE, the clip sent to a backend."""
    pcm = np.clip(samples * 32768.0, -32768, 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def multipart(fields: dict[str, str], name: str, filename: str, data: bytes) -> tuple[bytes, str]:
    """A multipart/form-data body (the standard library has no encoder): text fields, then one file. Returns (body, content type)."""
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode()
        + data
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def parse_audd(answer: dict[str, Any]) -> dict[str, Any] | None:
    """AudD's answer: {status: success, result: null} is no match; {status: error, error: {error_code, error_message}} is a failure (a
    quota, a bad token) and raises, so it is never taken for silence."""
    if answer.get("status") == "success":
        r = answer.get("result")
        if not r:
            return None
        return dict(title=str(r.get("title") or ""), artist=str(r.get("artist") or ""), url=r.get("song_link"))
    err = answer.get("error") or {}
    raise RunError(f"AudD refused the clip: {err.get('error_message') or answer}")


def identify_audd(clip: bytes, handle: dict[str, Any]) -> dict[str, Any] | None:
    token = keys.get("audd")  # MissingKey names where to put it; a job says so and stops
    body, ctype = multipart({"api_token": token}, "file", "clip.wav", clip)
    req = urllib.request.Request(handle["endpoint"], data=body, headers={"Content-Type": ctype}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=handle["timeout_s"]) as resp:
            answer = json.loads(resp.read().decode("utf8"))
    except urllib.error.HTTPError as e:
        raise RunError(f"AudD answered HTTP {e.code}") from e
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise RunError(f"AudD could not be reached or answered badly: {e}") from e
    return parse_audd(answer)


def identify_shazamio(clip: bytes, handle: dict[str, Any], tmp: str) -> dict[str, Any] | None:
    path = os.path.join(tmp, f"clip-{uuid.uuid4().hex}.wav")
    with open(path, "wb") as f:
        f.write(clip)
    try:
        out = subprocess.run(
            [handle["python"], "-I", PROBE, path],
            capture_output=True,
            text=True,
            timeout=handle["timeout_s"],
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise RunError(f"shazamio took over {handle['timeout_s']} s on one clip") from e
    if out.returncode != 0:
        raise RunError(f"shazamio failed: {(out.stderr or '').strip()[-500:]}")
    answer = json.loads(out.stdout or "null")
    return answer or None


def identify(clip: bytes, handle: dict[str, Any], tmp: str) -> dict[str, Any] | None:
    if handle["backend"] == "audd":
        return identify_audd(clip, handle)
    return identify_shazamio(clip, handle, tmp)


def _number(params: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    value = params.get(key, default)
    try:
        n = float(value)
    except (TypeError, ValueError) as e:
        raise RunError(f"{key} must be a number: {value!r}") from e
    if not low <= n <= high:
        raise RunError(f"{key} must be from {low} to {high}: {n}")
    return n


def settings(handle: dict[str, Any], params: dict[str, Any]) -> dict[str, float]:
    """The job's planning settings: the model's options, overridden by the params, each checked (a bad one fails before ffmpeg runs)."""
    return dict(
        window_s=_number(
            params, "window_s", handle["window_s"], 1.0, 12.0
        ),  # ShazamIO signs 12 s (15 s and over finds nothing); AudD's standard endpoint is for short clips
        hop_s=_number(params, "hop_s", handle["hop_s"], 0.1, 3600.0),
        min_coverage=_number(params, "min_coverage", handle["min_coverage"], 0.0, 1.0),
        max_queries=_number(params, "max_queries", handle["max_queries"], 1, MAX_QUERIES),
    )


def listen(
    samples: np.ndarray,
    handle: dict[str, Any],
    params: dict[str, Any],
    recognise: Callable[[bytes, dict[str, Any], str], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """The planner over decoded samples: which windows are asked, in what order, and what they name. The part of the job that is not
    ffmpeg, so the unit suite runs it on synthetic audio."""
    cfg = settings(handle, params)
    window_s, hop_s, min_coverage, max_queries = (
        cfg["window_s"],
        cfg["hop_s"],
        cfg["min_coverage"],
        int(cfg["max_queries"]),
    )
    t0 = time.monotonic()
    duration = len(samples) / SAMPLE_RATE
    flags = music_blocks(samples)
    spans = windows(duration, window_s, hop_s)
    cover = coverage(flags, spans)
    order = prioritise(cover, spans, min_coverage)
    hits: list[dict[str, Any]] = []
    named: list[tuple[float, float]] = []
    queried = skipped = 0
    with tempfile.TemporaryDirectory(prefix="stratamodels-recognise-") as tmp:
        for i in order:
            if queried >= max_queries:
                break
            span = spans[i]
            if overlaps_named(span, named):
                skipped += 1
                continue
            a, b = int(span[0] * SAMPLE_RATE), int(span[1] * SAMPLE_RATE)
            clip = wav_bytes(samples[a:b])
            if queried:
                time.sleep(
                    handle.get("pause_s") or 0.0
                )  # a service that throttles bursts (Shazam) gets a gap between clips
            queried += 1
            found = (identify if recognise is None else recognise)(
                clip, handle, tmp
            )  # a test passes a stand-in for the service
            if found:
                named.append(span)
                hits.append(dict(start=round(span[0], 3), end=round(span[1], 3), backend=handle["backend"], **found))
    named_blocks = np.zeros(len(flags), dtype=bool)  # a block shared by two named spans counts once
    for a, b in named:
        i, j = int(a / BLOCK_S), int(round(b / BLOCK_S))
        named_blocks[i : min(j, len(flags))] = True
    named_s = float(np.sum(flags & named_blocks)) * BLOCK_S
    return dict(
        duration=round(duration, 3),
        backend=handle["backend"],
        window_s=window_s,
        hop_s=hop_s,
        windows=len(spans),
        queried=queried,
        skipped=skipped,
        music_s=round(float(np.sum(flags)) * BLOCK_S, 3),
        named_music_s=round(named_s, 3),
        hits=hits,
        seconds=round(time.monotonic() - t0, 2),
        model=handle["key"],
    )


def unload(handle: dict[str, Any]) -> None:
    """Nothing to free: the handle holds no GPU memory and no open backend (each clip's process ends with it)."""


def run(handle: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    path = params.get("path")
    if not isinstance(path, str) or not os.path.isfile(path):
        raise RunError(f"no such track: {path!r}")
    music = params.get("music")
    if music is not None and (not isinstance(music, str) or not os.path.isfile(music)):
        raise RunError(f"no such music stem: {music!r}")
    settings(handle, params)  # checked before ffmpeg runs, so a bad bound is named at once
    return listen(decode(handle["exe"], music or path), handle, params)
