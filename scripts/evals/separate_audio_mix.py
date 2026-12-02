"""Build the dataset of eval `separate-audio-mix`: synthetic 3-stem soundtracks (speech + instrumental music + environmental SFX)
heard clean and through a simulated VHS soundtrack, so `separate-audio` candidates can be scored objectively against exact reference stems.

    .venv/bin/python scripts/evals/separate_audio_mix.py \\
        [--speech-root ~/models/eval-data/LibriSpeech/test-clean] \\
        [--music-root ~/models/eval-data/musdb-music] \\
        [--sfx-root ~/models/eval-data/esc50/ESC-50-master/audio] \\
        [--n 24] [--duration-s 15] [--channels clean,vhs] [--name separate-audio-mix] [--seed 1]

Three mix compositions (tags.mix) mirror real home-video & 360 recordings:
  all3          speech + music + SFX (two thirds of scenes)
  speech_sfx    speech + SFX, silent music (one sixth — outdoor / family tape)
  speech_music  speech + music, silent SFX (one sixth — indoor tape with TV/radio)

Each scene is rendered at 48 kHz mono 24-bit FLAC as `clean` and through a simulated VHS chain (`vhs`: 120 Hz-6 kHz bandpass,
wow and flutter, soft clip, mains hum, pink tape hiss). Read `tags.channel` apart: the gap is what the tape costs each model.

Items: input {path: <data>/evals/audio/<name>/<id>.flac}; reference {speech, music, sfx, active: [...]}; tags {channel, mix, music_db, sfx_db}."""

import argparse
import math
import os
import random
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from stratamodels import settings
from stratamodels.evals import core as C

RATE = 48000
TARGET_RMS_DB = -22.0


def decode_mono(path, rate=RATE):
    """Decode any audio file ffmpeg reads to 48 kHz mono float32."""
    p = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "1", "-ar", str(rate), "-"],
        capture_output=True,
    )
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError(f"ffmpeg could not decode {path}: {p.stderr.decode(errors='replace')[-200:]}")
    return np.frombuffer(p.stdout, np.float32).copy()


def write_flac(path, samples, rate=RATE):
    """Write 24-bit lossless mono FLAC at `rate` Hz via ffmpeg."""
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
    """Scale `x` to RMS level `db` dBFS."""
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


def build_speech_stem(rng, files, n_samples, rate=RATE):
    """Concatenate 1-3 LibriSpeech utterances with natural pauses to fill ~75% of n_samples."""
    out = np.zeros(n_samples, np.float32)
    cur = int(rng.uniform(0.3, 1.2) * rate)
    while cur < n_samples - int(1.5 * rate):
        u = trim_silence(decode_mono(rng.choice(files), rate), rate)
        if len(u) < int(0.8 * rate):
            continue
        take = min(len(u), n_samples - cur - int(0.2 * rate))
        u = scale_rms(u[:take], TARGET_RMS_DB)
        fade = min(int(0.015 * rate), take // 4)
        if fade > 0:
            u[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            u[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        out[cur : cur + take] += u
        cur += take + int(rng.uniform(0.4, 1.8) * rate)
    return out


def build_music_stem(rng, files, n_samples, level_db, rate=RATE):
    """Extract a random active slice of an instrumental track, scaled to `level_db`."""
    track = decode_mono(rng.choice(files), rate)
    if len(track) <= n_samples:
        tiled = np.tile(track, math.ceil(n_samples / max(1, len(track))))[:n_samples]
        return scale_rms(tiled, level_db)
    # pick a non-silent slice
    for _ in range(10):
        start = rng.randrange(0, len(track) - n_samples)
        sl = track[start : start + n_samples]
        if float(np.sqrt(np.mean(sl**2))) > 1e-3:
            return scale_rms(sl, level_db)
    return scale_rms(track[:n_samples], level_db)


def build_sfx_stem(rng, files, n_samples, level_db, rate=RATE):
    """Layer 2-4 environmental SFX clips across the scene with smooth fades."""
    out = np.zeros(n_samples, np.float32)
    n_events = rng.randint(2, 4)
    for _ in range(n_events):
        clip = decode_mono(rng.choice(files), rate)
        if float(np.sqrt(np.mean(clip**2))) < 1e-4:
            continue
        clip = scale_rms(clip, level_db)
        take = min(len(clip), n_samples)
        clip = clip[:take].copy()
        fade = min(int(0.05 * rate), take // 4)
        if fade > 0:
            clip[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
            clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        pos = rng.randrange(0, max(1, n_samples - take + 1))
        out[pos : pos + take] += clip
    return scale_rms(out, level_db) if float(np.sqrt(np.mean(out**2))) > 1e-6 else out


def pink_noise(n, rng):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(spec), dtype=np.float64)
    f[0] = 1.0
    return np.fft.irfft(spec / np.sqrt(f), n).astype(np.float32)


def vhs_channel(x, rng, rate=RATE):
    """Simulated VHS linear soundtrack: 120 Hz-6 kHz bandpass, wow/flutter, soft clip, mains hum, pink tape hiss."""
    from scipy.signal import butter, sosfilt

    n = len(x)
    t = np.arange(n, dtype=np.float64) / rate
    # slow wow + fast flutter
    drift = 0.0025 * np.sin(2 * np.pi * rng.uniform(0.4, 0.9) * t + rng.uniform(0, 2 * np.pi))
    drift += 0.0006 * np.sin(2 * np.pi * rng.uniform(4.0, 8.0) * t + rng.uniform(0, 2 * np.pi))
    idx = np.clip(np.arange(n, dtype=np.float64) + drift * rate * 0.015, 0, n - 1)
    y = np.interp(idx, np.arange(n, dtype=np.float64), x).astype(np.float32)
    sos = butter(4, [120.0, 6000.0], btype="bandpass", fs=rate, output="sos")
    y = sosfilt(sos, y).astype(np.float32)
    y = np.tanh(y * 1.4).astype(np.float32) / 1.4
    rms = float(np.sqrt(np.mean(y**2) + 1e-12))
    hum = (np.sin(2 * np.pi * 50.0 * t) + 0.4 * np.sin(2 * np.pi * 150.0 * t)).astype(np.float32)
    hum = hum * (rms * 10.0 ** (-rng.uniform(24.0, 32.0) / 20.0) / float(np.sqrt(np.mean(hum**2) + 1e-12)))
    hiss = pink_noise(n, rng)
    hiss = hiss * (rms * 10.0 ** (-rng.uniform(14.0, 22.0) / 20.0) / float(np.sqrt(np.mean(hiss**2) + 1e-12)))
    return (y + hum + hiss).astype(np.float32)


def gather(root, exts=(".flac", ".wav", ".ogg", ".mp3")):
    out = []
    for dirpath, _, filenames in os.walk(os.path.expanduser(root)):
        for fn in sorted(filenames):
            if fn.lower().endswith(exts):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--speech-root", default="~/models/eval-data/LibriSpeech/test-clean")
    ap.add_argument("--music-root", default="~/models/eval-data/musdb-music")
    ap.add_argument("--sfx-root", default="~/models/eval-data/esc50/ESC-50-master/audio")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--duration-s", type=float, default=15.0)
    ap.add_argument("--channels", default="clean,vhs")
    ap.add_argument("--name", default="separate-audio-mix")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    speech_files = gather(args.speech_root)
    music_files = gather(args.music_root)
    sfx_files = gather(args.sfx_root)
    if not speech_files or not music_files or not sfx_files:
        raise SystemExit(
            f"missing source audio: speech={len(speech_files)} music={len(music_files)} sfx={len(sfx_files)}"
        )

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    n_samples = int(round(args.duration_s * RATE))
    audio_dir = os.path.join(settings.data_dir(), "evals", "audio", args.name)
    os.makedirs(audio_dir, exist_ok=True)

    # 2/3 all3, 1/6 speech_sfx, 1/6 speech_music
    mix_kinds = []
    for i in range(args.n):
        r = i % 6
        mix_kinds.append("speech_sfx" if r == 4 else "speech_music" if r == 5 else "all3")

    items = []
    for i, kind in enumerate(mix_kinds):
        speech = build_speech_stem(rng, speech_files, n_samples)
        music_rel = round(rng.uniform(-9.0, -1.0), 1)
        sfx_rel = round(rng.uniform(-10.0, -2.0), 1)
        music = (
            build_music_stem(rng, music_files, n_samples, TARGET_RMS_DB + music_rel)
            if kind in ("all3", "speech_music")
            else np.zeros(n_samples, np.float32)
        )
        sfx = (
            build_sfx_stem(rng, sfx_files, n_samples, TARGET_RMS_DB + sfx_rel)
            if kind in ("all3", "speech_sfx")
            else np.zeros(n_samples, np.float32)
        )
        active = (
            ["speech"]
            + (["music"] if kind in ("all3", "speech_music") else [])
            + (["sfx"] if kind in ("all3", "speech_sfx") else [])
        )

        clean_mix = speech + music + sfx
        peak = float(np.max(np.abs(clean_mix)))
        if peak > 0.92:
            gain = 0.92 / peak
            speech, music, sfx, clean_mix = speech * gain, music * gain, sfx * gain, clean_mix * gain

        base = f"sep-{i:03d}-{kind}"
        ref_paths = {}
        for stem_name, arr in (("speech", speech), ("music", music), ("sfx", sfx)):
            p = os.path.join(audio_dir, f"{base}.{stem_name}.flac")
            write_flac(p, arr)
            ref_paths[stem_name] = p

        for ch in channels:
            mix = clean_mix if ch == "clean" else vhs_channel(clean_mix, np_rng)
            mix_peak = float(np.max(np.abs(mix)))
            if mix_peak > 0.95:
                mix = mix * (0.95 / mix_peak)
            item_id = f"{base}-{ch}"
            mix_path = os.path.join(audio_dir, f"{item_id}.flac")
            write_flac(mix_path, mix)
            items.append(
                dict(
                    id=item_id,
                    input=dict(path=mix_path),
                    reference=dict(
                        speech=ref_paths["speech"], music=ref_paths["music"], sfx=ref_paths["sfx"], active=active
                    ),
                    tags=dict(
                        channel=ch,
                        mix=kind,
                        music_db=music_rel if "music" in active else None,
                        sfx_db=sfx_rel if "sfx" in active else None,
                    ),
                )
            )

    rng.shuffle(items)
    dest = C.write_dataset(
        args.name,
        items,
        description=f"{args.n} synthetic 3-stem scenes ({args.duration_s:.0f}s, {','.join(channels)}): LibriSpeech + MUSDB18 instrumental + ESC-50",
    )
    print(f"wrote {len(items)} items to {dest}")


if __name__ == "__main__":
    main()
