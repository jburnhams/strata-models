"""What a DJ needs to know about a track: the `music-analysis` role, run as a venv-worker (see stratamodels/runtimes/worker.py) in the
`audio` venv (numpy, scipy, soundfile; ffmpeg on the PATH). On the CPU: a track takes about a second a minute of music.

For strata-tunes (seamless mixes of uploaded tracks) and anything else that has to line music up. The engine `classic` is signal processing
with no trained weights, so it is deterministic and tests run on synthetic tracks (tests/unit/test_music_worker.py); a learned beat and
downbeat tracker (Beat This!, ISMIR 2024, model `music-beat-this`: options.engine = "beat-this", venv `music-beat-this`) replaces steps 3-6's beat and bar lines behind the
same result shape; the straight-grid rule of step 5 is applied to its beats too. An eval on real tracks decides which is the role's model.

  1. decode to mono 22.05 kHz (ffmpeg)
  2. onset strength: half-wave rectified change of log-compressed STFT magnitude (spectral flux) in five bands, bass weighted most
  3. tempo: autocorrelation of the onset strength, weighted by a log-normal preference for 120 BPM (what people tap), the peak refined by a
     parabola, then folded into 70-180 BPM (a 60 BPM track and a 120 one are the same groove; the mixer folds again where it needs to)
  4. beats: Ellis's dynamic programme (2007): the path through the onset strength whose steps stay close to the tempo's period
  5. a steady track (a drum machine, a DAW export: the beats' residual from one straight line under 25 ms) gets that line as its beat grid
     over the whole track, which is what a mixer wants (no drift); a live track keeps the tracked beats
  6. bar lines: of the four phases of the beat grid, the one whose beats carry the most low-frequency (kick) energy
  7. key: the track's mean chroma against Krumhansl-Schmuckler's major and minor profiles, as a Camelot code (null where no key wins clearly)
  8. loudness: ffmpeg's EBU R128 integrated LUFS; energy 0-1 from loudness and brightness; where sound starts and ends (RMS over 50 ms
     windows, 45 dB under the peak, at least -60 dBFS)

params: path (required: any file ffmpeg reads).
Result: {duration, bpm, beats, downbeats, steady, key, key_confidence, lufs, energy, energy_curve (one 0-1 value a second), start_s, end_s,
sample_rate, seconds}. Times are seconds in the original file."""

import math
import re
import subprocess
import time
from itertools import pairwise

from protocol import ParamError, serve

SR = 22050
N_FFT = 1024
HOP = 256
RUN = [subprocess.run]  # ffmpeg is called through this (a fake in the unit tests)
MIN_BPM, MAX_BPM = 70.0, 180.0
PREFERRED_BPM = 120.0
STEADY_S = 0.025
# Krumhansl-Kessler key profiles, tonic first.
MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
CAMELOT_MAJOR = {"C": 8, "G": 9, "D": 10, "A": 11, "E": 12, "B": 1, "F#": 2, "C#": 3, "G#": 4, "D#": 5, "A#": 6, "F": 7}


def camelot(tonic, mode):
    """The Camelot code of a key: ("A", "minor") is 8A and ("C", "major") 8B."""
    n = CAMELOT_MAJOR[tonic]
    return f"{n}B" if mode == "major" else f"{(n - 4) % 12 + 1}A"


# ---- ffmpeg ---------------------------------------------------------------------------------------------------------------------------------
def decode(path):
    """The file as mono float32 at SR."""
    import numpy as np

    p = RUN[0](
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True,
    )
    if p.returncode != 0 or not p.stdout:
        raise ParamError(
            f"ffmpeg could not decode {path}: {p.stderr.decode(errors='replace').strip()[-300:] or 'no audio'}"
        )
    return np.frombuffer(p.stdout, np.float32).copy()


def lufs_of(path):
    """Integrated loudness (EBU R128) from ffmpeg's ebur128 summary, or None when the file is too short or quiet to have one."""
    p = RUN[0](
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", path, "-vn", "-af", "ebur128", "-f", "null", "-"],
        capture_output=True,
    )
    text = p.stderr.decode(errors="replace")
    found = re.findall(r"\n\s*I:\s+(-?[\d.]+)\s+LUFS", text[text.rfind("Summary") :] if "Summary" in text else "")
    return float(found[-1]) if found else None


# ---- signal -----------------------------------------------------------------------------------------------------------------------------------
def stft(x, n_fft, hop):
    """Magnitude spectrogram (frames x bins), Hann window; the signal is padded so frame t is centred on t * hop."""
    import numpy as np

    pad = n_fft // 2
    x = np.pad(x, (pad, pad))
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft)[None, :], axis=1))


BANDS_HZ = (30, 150, 400, 1200, 3000, 8000)
BAND_WEIGHTS = (
    2.0,
    1.0,
    0.7,
    0.5,
    0.3,
)  # the kick leads: house puts hats on the off-beat, and a broadband sum would follow them


def onset_strength(S):
    """Spectral flux of the log-compressed magnitudes in five bands, each normalised by its own spread and then weighted towards the bass,
    so a kick counts as much as the hats that are louder in the sum; zero mean and unit variance overall."""
    import numpy as np

    L = np.log1p(100.0 * S)
    flux = np.maximum(L[1:] - L[:-1], 0)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    total = np.zeros(len(S))
    for (lo, hi), w in zip(pairwise(BANDS_HZ), BAND_WEIGHTS, strict=True):
        band = flux[:, (freqs >= lo) & (freqs < hi)].sum(axis=1)
        sd = band.std()
        if sd > 1e-9:
            total[1:] += w * band / sd
    total = np.convolve(total, np.ones(3) / 3, mode="same")
    sd = total.std()
    return (total - total.mean()) / sd if sd > 1e-9 else np.zeros_like(total)


def estimate_tempo(env, fps):
    """BPM from the onset strength's autocorrelation, with a log-normal preference for PREFERRED_BPM, folded into MIN_BPM..MAX_BPM. None for
    a signal with no pulse."""
    import numpy as np

    if len(env) < fps * 4 or not np.any(env):
        return None
    n = len(env)
    f = np.fft.rfft(env, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + 1e-12)
    lags = np.arange(1, n)
    bpm = 60.0 * fps / lags
    ok = (bpm >= MIN_BPM / 2) & (bpm <= MAX_BPM * 2)
    weight = np.exp(-0.5 * (np.log2(np.maximum(bpm, 1e-9) / PREFERRED_BPM) / 1.0) ** 2)
    score = np.where(ok, ac[1:] * weight, -np.inf)
    k = int(np.argmax(score))
    if not np.isfinite(score[k]) or ac[1 + k] <= 0.02:
        return None
    lag = float(lags[k])
    if (
        0 < k < len(score) - 1 and np.isfinite(score[k - 1]) and np.isfinite(score[k + 1])
    ):  # parabola through the peak and its neighbours
        a, b, c = ac[k], ac[k + 1], ac[k + 2]
        den = a - 2 * b + c
        if den < 0:
            lag += 0.5 * (a - c) / den
    t = 60.0 * fps / lag
    while t < MIN_BPM:
        t *= 2
    while t > MAX_BPM:
        t /= 2
    return t


def track_beats(env, fps, bpm, tightness=100.0):
    """Beat frames by Ellis's dynamic programme: each beat's score is its onset strength plus the best earlier beat's, less a penalty on the
    log of how far the gap is from the tempo's period."""
    import numpy as np

    period = 60.0 * fps / bpm
    n = len(env)
    score = env.astype(float).copy()
    back = np.full(n, -1)
    lo, hi = int(round(period / 2)), int(round(period * 2))
    for t in range(n):
        a, b = t - hi, t - lo
        if b < 0:
            continue
        a = max(a, 0)
        gaps = np.arange(t - a, t - b - 1, -1)  # gap for candidate previous frame a..b
        prev = np.arange(a, b + 1)
        cand = score[prev] - tightness * np.log(np.maximum(gaps, 1) / period) ** 2
        k = int(np.argmax(cand))
        if cand[k] > 0:
            score[t] = env[t] + cand[k]
            back[t] = prev[k]
    thresh = 0.5 * np.median(score[score > 0]) if np.any(score > 0) else 0
    local = [t for t in range(1, n - 1) if score[t] >= score[t - 1] and score[t] >= score[t + 1] and score[t] > thresh]
    if not local:
        return np.array([], dtype=int)
    t = max(local, key=lambda i: score[i])  # the end of the best path
    beats = [t]
    while back[t] >= 0:
        t = back[t]
        beats.append(t)
    return np.array(beats[::-1])


def beat_grid(beat_times, duration):
    """(t0, period, residual_s): the straight line through the beats (least squares on beat number), and how far the beats stray from it."""
    import numpy as np

    k = np.arange(len(beat_times))
    period, t0 = np.polyfit(k, beat_times, 1)
    resid = float(np.median(np.abs(beat_times - (t0 + period * k))))
    return float(t0), float(period), resid


def bar_phase(beat_times, S_low, fps_low):
    """Which of the four phases of the beats (0-3) carries the most low-frequency energy: the bar's first beat is the kick's downbeat."""
    import numpy as np

    idx = np.clip(np.round(np.asarray(beat_times) * fps_low).astype(int), 0, len(S_low) - 1)
    e = S_low[idx]
    totals = [float(e[p::4].sum() / max(len(e[p::4]), 1)) for p in range(4)]
    return int(np.argmax(totals))


def estimate_key(x):
    """(camelot code, confidence) from the mean chroma against the key profiles; (None, confidence) where nothing wins clearly."""
    import numpy as np

    n_fft, hop = 4096, 4096
    S = stft(x, n_fft, hop)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
    band = (freqs >= 55) & (freqs <= 2000)
    pitch = 12 * np.log2(freqs[band] / 440.0) + 69
    pc = np.round(pitch).astype(int) % 12
    chroma = np.zeros(12)
    mag = (S[:, band] ** 2).mean(axis=0)  # energy, not magnitude: peaks of held notes outweigh noise
    for c in range(12):
        chroma[c] = mag[pc == c].sum()
    if chroma.sum() <= 0:
        return None, 0.0
    chroma = np.sqrt(chroma / chroma.sum())  # compress: one loud note does not decide the key
    best, conf = None, -1.0
    for mode, prof in (("major", MAJOR), ("minor", MINOR)):
        for tonic in range(12):
            r = float(np.corrcoef(chroma, np.roll(prof, tonic))[0, 1])
            if r > conf:
                best, conf = (NAMES[tonic], mode), r
    if best is None or conf < 0.55:
        return None, max(conf, 0.0)
    return camelot(*best), conf


def sound_bounds(x):
    """(start_s, end_s): the first and last 50 ms windows within 45 dB of the loudest (and over -60 dBFS). The last window may be partial
    (the samples left over) and is measured on its own length, so a short sound at the very end still counts."""
    import numpy as np

    w = int(
        0.05 * SR
    )  # 1102 samples at 22050 Hz: seconds are index * w / SR, not index * 0.05, which drifts a second in ten minutes
    n, rest = divmod(len(x), w)
    if n == 0 and rest == 0:
        return 0.0, len(x) / SR
    rms = list(np.sqrt((x[: n * w].reshape(n, w) ** 2).mean(axis=1))) if n else []
    if rest:
        rms.append(float(np.sqrt((x[n * w :] ** 2).mean())))
    db = 20 * np.log10(np.maximum(np.asarray(rms), 1e-9))
    live = np.nonzero(db > max(db.max() - 45.0, -60.0))[0]
    if len(live) == 0:
        return 0.0, len(x) / SR
    return float(live[0] * w / SR), float(min((live[-1] + 1) * w / SR, len(x) / SR))


def energy_of(x, S):
    """0-1 from how loud (RMS, -35 to -8 dBFS) and how bright (spectral centroid, 500 to 4000 Hz, log) the track is, and the loudness a
    second as a curve for drawing."""
    import numpy as np

    sec = SR
    n = max(len(x) // sec, 1)
    rms = (
        np.sqrt((x[: n * sec].reshape(n, -1) ** 2).mean(axis=1))
        if len(x) >= sec
        else np.array([np.sqrt((x**2).mean())])
    )
    db = 20 * np.log10(np.maximum(rms, 1e-9))
    curve = np.clip((db + 35.0) / 27.0, 0, 1)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    centroid = float((S * freqs[None, :]).sum() / max(S.sum(), 1e-9))
    bright = float(np.clip(np.log2(max(centroid, 500.0) / 500.0) / 3.0, 0, 1))
    loud = float(np.clip((20 * np.log10(max(float(np.sqrt((x**2).mean())), 1e-9)) + 35.0) / 27.0, 0, 1))
    return round(0.65 * loud + 0.35 * bright, 3), [round(float(v), 3) for v in curve]


# ---- the role ---------------------------------------------------------------------------------------------------------------------------------
T = {}  # the learned beat tracker, when the model's engine is beat-this


def load(model, models_dir):
    import numpy  # noqa: F401  (fail at load, not at the first job)
    import scipy  # noqa: F401

    o = model.get("options") or {}
    T.clear()
    if o.get("engine") == "beat-this":
        import torch
        from beat_this.inference import File2Beats

        device = "cuda" if torch.cuda.is_available() else "cpu"
        # The checkpoint ("final0", ISMIR 2024) is fetched into torch's hub cache on first load.
        f2b = File2Beats(checkpoint_path=o.get("checkpoint", "final0"), device=device, dbn=False)
        T["tracker"] = lambda path: tuple(map(list, f2b(path)))
        return dict(device=device)
    return dict(device="cpu")


def from_tracker(beats, downbeats, duration):
    """(bpm, beats, downbeats, steady) from a learned tracker's beat and bar-line times: its beats are fitted to one straight grid where
    they stay within STEADY_S of it (the same rule as the classic engine, so a mixer sees no drift), keeping the tracker's choice of which
    beat opens a bar; a live track keeps the tracker's own times."""
    import numpy as np

    b = np.asarray(beats, float)
    if len(b) < 8:
        return None, [], [], False
    t0, period, resid = beat_grid(b, duration)
    bpm = 60.0 / period
    if resid > STEADY_S:
        return bpm, [round(float(t), 3) for t in b], [round(float(t), 3) for t in downbeats], False
    first = t0 - period * int(t0 // period)
    grid = np.arange(first, duration, period)
    phase = 0
    if len(downbeats):
        phase = int(np.argmin(np.abs(grid - downbeats[0]))) % 4
    return bpm, [round(float(t), 3) for t in grid], [round(float(t), 3) for t in grid[phase::4]], True


def analyse(x, path=None, tracker=None):
    import numpy as np

    duration = len(x) / SR
    start_s, end_s = sound_bounds(x)
    S = stft(x, N_FFT, HOP)
    fps = SR / HOP
    env = onset_strength(S)
    beats, downbeats, steady = [], [], False
    if tracker is not None:
        bpm, beats, downbeats, steady = from_tracker(*tracker(path), duration)
    else:
        bpm = estimate_tempo(env, fps)
    if tracker is None and bpm is not None:
        frames = track_beats(env, fps, bpm)
        if len(frames) >= 8:
            times = frames / fps
            t0, period, resid = beat_grid(times, duration)
            bpm = 60.0 / period
            if resid <= STEADY_S:
                steady = True
                first = t0 - period * int(t0 // period)  # the grid reaches back to the start of the file
                times = np.arange(first, duration, period)
            beats = [round(float(t), 3) for t in times]
            low = S[:, : int(150 / (SR / N_FFT)) + 1].sum(axis=1)
            phase = bar_phase(times, low, fps)
            downbeats = [round(float(t), 3) for t in times[phase::4]]
    key, conf = estimate_key(x)
    energy, curve = energy_of(x, S)
    return dict(
        duration=round(duration, 3),
        bpm=round(float(bpm), 2) if bpm else None,
        beats=beats,
        downbeats=downbeats,
        steady=steady,
        key=key,
        key_confidence=round(conf, 3),
        energy=energy,
        energy_curve=curve,
        start_s=round(start_s, 3),
        end_s=round(end_s, 3),
        sample_rate=SR,
    )


def run(p):
    path = p.get("path")
    if not path:
        raise ParamError("path is required")
    t0 = time.time()
    x = decode(path)
    out = analyse(x, path, T.get("tracker"))
    lufs = lufs_of(path)
    out["lufs"] = lufs if lufs is not None else round(20 * math.log10(max(float((x**2).mean()) ** 0.5, 1e-9)) - 0.7, 2)
    out["seconds"] = round(time.time() - t0, 2)
    return out


if __name__ == "__main__":
    serve(load, run)
