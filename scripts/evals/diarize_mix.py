"""Build the dataset of eval `diarize-vhs-mix`: conversations made from read speech whose turns are known exactly, heard clean and through a
simulated VHS soundtrack, so the diarize candidates can be scored before anyone has marked a real tape (that is `marked_speakers.py`).

    curl -L https://www.openslr.org/resources/12/test-clean.tar.gz | tar xz -C ~/models/eval-data
    .venv/bin/python scripts/evals/diarize_mix.py [--clean-root ~/models/eval-data/LibriSpeech/test-clean] [--n 30] [--noise-files GLOB]
        [--channels clean,vhs] [--name diarize-vhs-mix] [--seed 1]

Each conversation has 2 to 5 voices from LibriSpeech test-clean (40 readers, CC BY 4.0), 60 to 100 s long: utterances (their silent ends
trimmed) take turns with gaps of 0.15-1.2 s, and about one turn in six starts over the end of the last one (0.3-1.5 s of overlap), as people
interrupt at home. Each voice is set to its own level (a person near the camera, one across the room). The reference is each utterance's span.

The `vhs` channel is what a camcorder's linear track and its tape add: 120 Hz to 6 kHz, wow and flutter (a slow and a fast wobble of speed),
a soft clip, mains hum and tape hiss at 8 to 20 dB below the speech. The hiss is cut from --noise-files when given (a tape's quiet
stretches, cut by hand as for denoise-mix: private, so they stay in the data folder), else pink noise. It is a simulation: read speech has
no children, laughter or people talking from the next room, which is why the real tape's eval (`diarize-vhs`) decides.

Items: input {path: <data>/evals/audio/<name>/<id>.flac (16 kHz mono)}; reference {turns: [[start, end, reader id]]}; tags {channel, voices,
overlap (share of the speech that overlaps, rounded to a tenth)}. Shuffled with a fixed --seed, so a rebuild makes the same dataset."""

import argparse
import glob
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from stratamodels import settings
from stratamodels.evals import core as C

RATE = 16000
VOICES = (2, 2, 3, 3, 4, 5)  # how many people a scene has, drawn uniformly: twos and threes most often
MAX_UTT_S = 15.0
P_OVERLAP = 0.15


def trim(a, rate=RATE, floor_db=35.0, pad_s=0.05):
    """The samples from the first to the last 20 ms frame within floor_db of the loudest, padded by pad_s: a reading's silent ends off."""
    n = int(0.02 * rate)
    frames = len(a) // n
    if frames == 0:
        return a
    rms = np.sqrt((a[: frames * n].reshape(frames, n) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms)
    loud = np.flatnonzero(db >= db.max() - floor_db)
    i, j = max(0, loud[0] * n - int(pad_s * rate)), min(len(a), (loud[-1] + 1) * n + int(pad_s * rate))
    return a[i:j]


def plan(rng, lengths, voices, target_s):
    """The timeline: [(start, voice, utterance index)] with each utterance's length from `lengths` {voice: [seconds, ...]}. Turns pass to
    another voice most of the time; about P_OVERLAP of them start before the last one ends."""
    out, cur, prev, prev_start = [], 0.5, None, 0.0
    while cur < target_s:
        choices = [v for v in voices if v != prev] if prev is not None and rng.random() < 0.9 else list(voices)
        v = rng.choice(choices)
        k = rng.randrange(len(lengths[v]))
        if prev is not None and prev != v and rng.random() < P_OVERLAP:
            start = max(prev_start + 0.5, cur - rng.uniform(0.3, 1.5))
        else:
            start = cur + rng.uniform(0.15, 1.2)
        out.append((round(start, 3), v, k))
        cur, prev, prev_start = max(cur, start + lengths[v][k]), v, start
    return out


def mix(timeline, audio, gains_db, rate=RATE):
    """The conversation as one track, and its turns [[start, end, voice]]."""
    end = max(s + len(audio[v][k]) / rate for s, v, k in timeline) + 0.5
    out = np.zeros(int(end * rate) + 1, np.float32)
    turns = []
    for s, v, k in timeline:
        a = audio[v][k]
        rms = np.sqrt((a**2).mean() + 1e-12)
        i = int(round(s * rate))
        out[i : i + len(a)] += a * (10 ** ((gains_db[v] - 23.0) / 20) / rms)
        turns.append([round(s, 3), round(s + len(a) / rate, 3), v])
    return out, turns


def overlap_share(turns):
    """The share of the speech during which two or more voices speak."""
    edges = sorted([(a, 1) for a, _, _ in turns] + [(b, -1) for _, b, _ in turns])
    speech = both = 0.0
    live, last = 0, None
    for at, step in edges:
        if last is not None:
            speech += (at - last) if live >= 1 else 0.0
            both += (at - last) if live >= 2 else 0.0
        live, last = live + step, at
    return both / speech if speech else 0.0


def pink(n, rng):
    """Pink-ish noise (1/f power) by shaping white noise in the frequency domain."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    return np.fft.irfft(spec / np.sqrt(f), n).astype(np.float32)


def vhs(a, rng, hiss=None, rate=RATE):
    """The track through a simulated VHS linear soundtrack (see the module's docstring); `hiss` is a noise recording to loop, else pink."""
    from scipy import signal

    n = len(a)
    t = np.arange(n) / rate
    # wow (0.5-1 Hz, about 0.3 %) and flutter (5-8 Hz, about 0.1 %): the speed wobbles, so read the track at a wobbling position
    speed = (
        1 + 0.003 * np.sin(2 * np.pi * rng.uniform(0.5, 1.0) * t) + 0.001 * np.sin(2 * np.pi * rng.uniform(5, 8) * t)
    )
    pos = np.clip(np.cumsum(speed) - speed[0], 0, n - 1)
    a = np.interp(pos, np.arange(n), a).astype(np.float32)
    sos = signal.butter(4, [120, 6000], btype="bandpass", fs=rate, output="sos")
    a = signal.sosfilt(sos, a).astype(np.float32)
    peak = np.abs(a).max() or 1.0
    a = (
        np.tanh(1.5 * a / peak) / np.tanh(1.5) * peak
    )  # the soft clip of a recording level the camcorder's AGC pushed too far
    level = np.sqrt((a**2).mean() + 1e-12)
    if hiss is not None and len(hiss):
        reps = int(np.ceil(n / len(hiss))) + 1
        start = rng.randrange(len(hiss))
        noise = np.tile(hiss, reps)[start : start + n].astype(np.float32)
    else:
        noise = pink(n, np.random.default_rng(rng.randrange(2**32)))
    noise *= level / (np.sqrt((noise**2).mean() + 1e-12) * 10 ** (rng.uniform(8, 20) / 20))
    hum = 10 ** (-45 / 20) * peak * np.sin(2 * np.pi * 50 * t)
    return (a + noise + hum).astype(np.float32)


def read(path):
    import soundfile as sf

    a, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != RATE:
        raise SystemExit(f"{path}: {rate} Hz, expected {RATE} (LibriSpeech is 16 kHz; resample noise files first)")
    return a.mean(1)


def index(root):
    """{reader: [flac path, ...]} from a LibriSpeech folder."""
    by = {}
    for p in sorted(glob.glob(os.path.join(root, "*", "*", "*.flac"))):
        by.setdefault(os.path.basename(p).split("-")[0], []).append(p)
    if len(by) < max(VOICES):
        raise SystemExit(f"fewer than {max(VOICES)} readers under {root}")
    return by


def build(root, n, name, channels=("clean", "vhs"), noise_files=(), seed=1, out_dir=None):
    import soundfile as sf

    rng = random.Random(seed)
    by = index(root)
    hiss = np.concatenate([read(p) for p in noise_files]) if noise_files else None
    out_dir = out_dir or os.path.join(settings.data_dir(), "evals", "audio", name)
    os.makedirs(out_dir, exist_ok=True)
    items = []
    for c in range(n):
        voices = rng.sample(sorted(by), rng.choice(VOICES))
        audio = {}
        for v in voices:
            picks = rng.sample(by[v], min(12, len(by[v])))
            audio[v] = [x for x in (trim(read(p)) for p in picks) if 1.0 <= len(x) / RATE <= MAX_UTT_S]
            if not audio[v]:
                audio[v] = [trim(read(picks[0]))[: int(MAX_UTT_S * RATE)]]
        lengths = {v: [len(x) / RATE for x in audio[v]] for v in voices}
        timeline = plan(rng, lengths, voices, rng.uniform(60, 100))
        track, turns = mix(timeline, audio, {v: rng.uniform(-4, 4) for v in voices})
        share = round(overlap_share(turns), 1)
        for ch in channels:
            sound = track if ch == "clean" else vhs(track, rng, hiss)
            sound = sound / max(1.0, float(np.abs(sound).max()) / 0.95)
            path = os.path.join(out_dir, f"conv-{c + 1:03d}-{ch}.flac")
            sf.write(path, sound, RATE, subtype="PCM_16")
            items.append(
                dict(
                    id=f"conv-{c + 1:03d}-{ch}",
                    input=dict(path=path),
                    reference=dict(turns=turns),
                    tags=dict(channel=ch, voices=len(voices), overlap=share),
                )
            )
    return C.write_dataset(
        name,
        items,
        description=f"{n} conversations of 2-5 LibriSpeech readers with known turns, as {' and '.join(channels)} (simulated VHS soundtrack)",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-root", default=os.path.expanduser("~/models/eval-data/LibriSpeech/test-clean"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--name", default="diarize-vhs-mix")
    ap.add_argument("--channels", default="clean,vhs")
    ap.add_argument(
        "--noise-files", default="", help="glob of 16 kHz recordings of tape hiss (a tape's quiet stretches)"
    )
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    channels = tuple(x for x in a.channels.split(",") if x)
    if not channels or set(channels) - {"clean", "vhs"}:
        sys.exit("--channels is a list of clean and vhs")
    noise = sorted(glob.glob(os.path.expanduser(a.noise_files))) if a.noise_files else []
    if a.noise_files and not noise:
        sys.exit(f"no files match {a.noise_files}")
    ds = build(a.clean_root, a.n, a.name, channels, noise, a.seed)
    print(f"{a.name}: {len(ds.items)} items, version {ds.version}")


if __name__ == "__main__":
    main()
