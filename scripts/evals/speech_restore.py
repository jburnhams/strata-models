"""Build the `speech-restore-real` eval dataset from real strata-reels and strata-360 project audio.

Combines:
- **strata-reels** projects (digitised VHS family tapes + modern family recordings): speech windows cut as 48 kHz FLACs,
  tagged `origin="strata-reels"`, `kind="vhs" | "family"`.
- **strata-360** projects (outdoor race speech in wind, breathing, crowds): speech windows from `clips/*/audio_original.flac`
  and `speakers.json`, tagged `origin="strata-360"`, `kind="race"`.

Private recordings stay in `data/evals/audio/<name>/` (never in git). Fixed `--seed` makes rebuilds deterministic.

    .venv/bin/python scripts/evals/speech_restore.py \\
        --reels-dir ~/.reels/projects \\
        --strata360-dir ~/work/strata-360/projects \\
        --reels-n 12 --strata360-n 12 --name speech-restore-real
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import denoise_audio as DA

from stratamodels import settings
from stratamodels.evals import core as C

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".wav", ".flac", ".m4a")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "clip"


def collect_reels_windows(reels_dir: str, n: int, window_s: float, rng: random.Random) -> list[dict]:
    """Spread speech/audio windows across uploaded strata-reels project media (VHS tapes prioritized first)."""
    files: list[tuple[bool, str]] = []
    for root, dirs, fnames in os.walk(os.path.expanduser(reels_dir)):
        dirs.sort()
        for fn in sorted(fnames):
            if not fn.lower().endswith(VIDEO_EXTS):
                continue
            full = os.path.join(root, fn)
            # Skip synthetic SFX/B-roll clips that have no speech
            low = fn.lower()
            if "with sfx" in low or "hand_lifting" in low:
                continue
            is_vhs = "vhs" in low
            files.append((is_vhs, full))
    if not files:
        return []

    # Allocate windows across all found files, giving VHS tapes up to 3 windows each and modern clips 1-2.
    cands: list[tuple[bool, str, float, float]] = []
    for is_vhs, path in files:
        try:
            dur = DA.duration(path)
        except SystemExit:
            continue
        if dur < 3.0:
            continue
        k = 3 if (is_vhs and dur >= 35.0) else (2 if dur >= 20.0 else 1)
        lo, hi = dur * 0.05, dur * 0.95
        span = max(0.0, hi - lo - window_s)
        for i in range(k):
            t0 = lo + (span * (i + 0.5) / k if k > 1 else span * 0.5)
            t1 = min(dur, t0 + min(window_s, dur))
            if t1 - t0 >= 3.0:
                cands.append((is_vhs, path, round(t0, 3), round(t1, 3)))

    rng.shuffle(cands)
    # Keep VHS clips first so they are always well-represented when capped to `n`.
    cands.sort(key=lambda c: not c[0])
    chosen = cands[:n]
    return [
        dict(
            origin="strata-reels",
            kind="vhs" if is_vhs else "family",
            clip=os.path.splitext(os.path.basename(path))[0],
            src=path,
            t0=t0,
            t1=t1,
        )
        for is_vhs, path, t0, t1 in chosen
    ]


def collect_strata360_windows(strata360_dir: str, n: int, rng: random.Random) -> list[dict]:
    """Gather speech windows from all strata-360 projects that have `clips/*/speakers.json` + `audio_original.flac`."""
    all_clips: list[tuple[str, str, str, list[tuple[float, float, str]]]] = []
    base = os.path.expanduser(strata360_dir)
    for proj in sorted(glob.glob(os.path.join(base, "*"))):
        if not os.path.isdir(proj):
            continue
        proj_name = os.path.basename(proj)
        for clip_name, audio_path, segs in DA.project_clips(proj):
            if segs:
                all_clips.append((proj_name, clip_name, audio_path, segs))
    if not all_clips:
        return []

    cands: list[tuple[str, str, str, tuple[float, float, str]]] = []
    for proj_name, clip_name, audio_path, segs in all_clips:
        ws = DA.merge(segs, lo=4.0, hi=10.0)
        rng.shuffle(ws)
        ws.sort(key=lambda w: w[2] != "wearer")
        for w in ws[:2]:
            cands.append((proj_name, clip_name, audio_path, w))
    rng.shuffle(cands)
    cands.sort(key=lambda c: c[3][2] != "wearer")
    chosen = cands[:n]
    return [
        dict(
            origin="strata-360",
            kind="race",
            clip=f"{proj_name}/{clip_name}",
            src=audio_path,
            t0=w[0],
            t1=w[1],
        )
        for proj_name, clip_name, audio_path, w in chosen
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reels-dir", default=os.path.expanduser("~/.reels/projects"))
    ap.add_argument("--strata360-dir", default=os.path.expanduser("~/work/strata-360/projects"))
    ap.add_argument("--reels-n", type=int, default=12)
    ap.add_argument("--strata360-n", type=int, default=12)
    ap.add_argument("--window", type=float, default=8.0)
    ap.add_argument("--name", default="speech-restore-real")
    ap.add_argument("--seed", type=int, default=20261214)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    picks = collect_reels_windows(a.reels_dir, a.reels_n, a.window, rng) + collect_strata360_windows(
        a.strata360_dir, a.strata360_n, rng
    )
    if not picks:
        raise SystemExit("no audio clips found in strata-reels or strata-360 directories")
    rng.shuffle(picks)

    out_dir = os.path.join(settings.data_dir(), "evals", "audio", a.name)
    os.makedirs(out_dir, exist_ok=True)
    items = []
    for idx, pick in enumerate(picks):
        item_id = f"{idx:02d}-{pick['kind']}-{_slug(pick['clip'])}"
        dest = os.path.join(out_dir, f"{item_id}.flac")
        DA.cut(pick["src"], pick["t0"], pick["t1"], dest)
        items.append(
            dict(
                id=item_id,
                input=dict(path=dest),
                tags=dict(origin=pick["origin"], kind=pick["kind"], clip=pick["clip"]),
            )
        )

    n_reels = sum(1 for i in items if i["tags"]["origin"] == "strata-reels")
    n_360 = sum(1 for i in items if i["tags"]["origin"] == "strata-360")
    ds = C.write_dataset(
        a.name,
        items,
        description=f"Real speech restoration eval: {n_reels} strata-reels clips (VHS + family) and {n_360} strata-360 race clips (48 kHz FLAC, 4-10 s windows).",
    )
    print(f"Wrote dataset {a.name!r} v{ds.version}: {len(ds.items)} items ({n_reels} strata-reels, {n_360} strata-360)")


if __name__ == "__main__":
    main()
