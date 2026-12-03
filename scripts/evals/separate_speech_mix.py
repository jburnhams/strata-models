"""Build the dataset of eval `separate-speech-mix`: 2-speaker overlapping speech mixtures (LibriSpeech test-clean pairs at -3, 0, +3 dB
relative level), heard clean and with light background noise (ESC-50 ambience at +10 dB SNR, simulating residual noise after Stage 1
`separate-audio`), so `separate-speech` candidates can be scored with permutation-invariant SI-SDR and crosstalk.

    .venv/bin/python scripts/evals/separate_speech_mix.py \\
        [--speech-root ~/models/eval-data/LibriSpeech/test-clean] \\
        [--sfx-root ~/models/eval-data/esc50/ESC-50-master/audio] \\
        [--n 20] [--duration-s 5] [--channels clean,noisy] [--name separate-speech-mix] [--seed 1]

Items: input {path: <data>/evals/audio/<name>/<id>.flac (16 kHz mono)}; reference {sources: [ref0.flac, ref1.flac]};
tags {channel (clean|noisy), snr_db (-3|0|3)}."""

import argparse
import os
import random
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from stratamodels import settings
from stratamodels.evals import core as C

RATE = 16000
TARGET_RMS_DB = -23.0


def decode_mono(path, rate=RATE):
    p = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "1", "-ar", str(rate), "-"],
        capture_output=True,
    )
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError(f"ffmpeg could not decode {path}: {p.stderr.decode(errors='replace')[-200:]}")
    return np.frombuffer(p.stdout, np.float32).copy()


def write_flac(path, samples, rate=RATE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clipped = np.clip(np.asarray(samples, np.float32), -1.0, 1.0)
    p = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(rate),
            "-ac",
            "1",
            "-i",
            "-",
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            "-bits_per_raw_sample",
            "24",
            path,
        ],
        input=clipped.tobytes(),
        capture_output=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg could not write {path}: {p.stderr.decode(errors='replace')[-200:]}")


def scale_rms(x, db):
    r = float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12))
    return (x * (10.0 ** (db / 20.0) / r)).astype(np.float32)


def trim_silence(a, rate=RATE, floor_db=35.0, pad_s=0.05):
    n = int(0.02 * rate)
    frames = len(a) // n
    if frames == 0:
        return a
    rms = np.sqrt((a[: frames * n].reshape(frames, n) ** 2).mean(1) + 1e-12)
    db = 20.0 * np.log10(rms)
    loud = np.flatnonzero(db >= db.max() - floor_db)
    if len(loud) == 0:
        return a
    i = max(0, int(loud[0]) * n - int(pad_s * rate))
    j = min(len(a), (int(loud[-1]) + 1) * n + int(pad_s * rate))
    return a[i:j]


def speakers_by_id(root):
    """Map LibriSpeech reader id -> sorted list of audio files."""
    by_spk = {}
    for dirpath, _, filenames in os.walk(os.path.expanduser(root)):
        for fn in sorted(filenames):
            if fn.lower().endswith((".flac", ".wav")):
                full = os.path.join(dirpath, fn)
                spk = os.path.relpath(full, os.path.expanduser(root)).split(os.sep)[0]
                by_spk.setdefault(spk, []).append(full)
    return {k: sorted(v) for k, v in sorted(by_spk.items()) if v}


def gather(root, exts=(".flac", ".wav")):
    out = []
    for dirpath, _, filenames in os.walk(os.path.expanduser(root)):
        for fn in sorted(filenames):
            if fn.lower().endswith(exts):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def fit_utterance(rng, files, n_samples, level_db, rate=RATE):
    """Pick an utterance (joining a second if short), trim silence, fit to n_samples at level_db."""
    parts = []
    total = 0
    for _ in range(4):
        u = trim_silence(decode_mono(rng.choice(files), rate), rate)
        if len(u) < int(0.5 * rate):
            continue
        parts.append(u)
        total += len(u)
        if total >= n_samples:
            break
    arr = np.concatenate(parts) if parts else np.zeros(n_samples, np.float32)
    arr = arr[:n_samples] if len(arr) >= n_samples else np.pad(arr, (0, n_samples - len(arr)))
    return scale_rms(arr, level_db)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--speech-root", default="~/models/eval-data/LibriSpeech/test-clean")
    ap.add_argument("--sfx-root", default="~/models/eval-data/esc50/ESC-50-master/audio")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--duration-s", type=float, default=5.0)
    ap.add_argument("--channels", default="clean,noisy")
    ap.add_argument("--name", default="separate-speech-mix")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    by_spk = speakers_by_id(args.speech_root)
    sfx_files = gather(args.sfx_root)
    if len(by_spk) < 2:
        raise SystemExit(f"need at least 2 speakers in {args.speech_root}")
    spk_ids = list(by_spk)
    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    if "noisy" in channels and not sfx_files:
        raise SystemExit(f"noisy channel requested but no SFX files found in {args.sfx_root}")
    rng = random.Random(args.seed)
    n_samples = int(round(args.duration_s * RATE))
    audio_dir = os.path.join(settings.data_dir(), "evals", "audio", args.name)
    os.makedirs(audio_dir, exist_ok=True)

    snrs = (-3, 0, 3)
    items = []
    for i in range(args.n):
        s0_id, s1_id = rng.sample(spk_ids, 2)
        snr = snrs[i % len(snrs)]
        u0 = fit_utterance(rng, by_spk[s0_id], n_samples, TARGET_RMS_DB)
        u1 = fit_utterance(rng, by_spk[s1_id], n_samples, TARGET_RMS_DB - snr)
        clean_mix = u0 + u1
        peak = float(np.max(np.abs(clean_mix)))
        if peak > 0.90:
            g = 0.90 / peak
            u0, u1, clean_mix = u0 * g, u1 * g, clean_mix * g

        base = f"ss-{i:03d}-snr{snr:+d}dB"
        r0_path = os.path.join(audio_dir, f"{base}.s0.flac")
        r1_path = os.path.join(audio_dir, f"{base}.s1.flac")
        write_flac(r0_path, u0)
        write_flac(r1_path, u1)

        for ch in channels:
            if ch == "clean":
                mix = clean_mix
            else:
                # +10 dB speech-to-noise residual ambience (simulating residual noise after Stage 1)
                bg = decode_mono(rng.choice(sfx_files), RATE) if sfx_files else np.zeros(n_samples, np.float32)
                bg = bg[:n_samples] if len(bg) >= n_samples else np.pad(bg, (0, n_samples - len(bg)))
                mix_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(clean_mix**2) + 1e-12)))
                bg = scale_rms(bg, mix_rms_db - 10.0) if float(np.sqrt(np.mean(bg**2))) > 1e-5 else bg
                mix = clean_mix + bg
            m_peak = float(np.max(np.abs(mix)))
            if m_peak > 0.95:
                mix = mix * (0.95 / m_peak)
            item_id = f"{base}-{ch}"
            mix_path = os.path.join(audio_dir, f"{item_id}.flac")
            write_flac(mix_path, mix)
            items.append(
                dict(
                    id=item_id,
                    input=dict(path=mix_path),
                    reference=dict(sources=[r0_path, r1_path]),
                    tags=dict(channel=ch, snr_db=snr),
                )
            )

    rng.shuffle(items)
    dest = C.write_dataset(
        args.name,
        items,
        description=f"{args.n} synthetic 2-speaker overlaps ({args.duration_s:.0f}s, {','.join(channels)}): LibriSpeech pairs + optional +10 dB ESC-50 residual",
    )
    print(f"wrote {len(items)} items to {dest.name} ({len(items)} items)")


if __name__ == "__main__":
    main()
