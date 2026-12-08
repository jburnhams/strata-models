"""Build the colour-neutralise-auto dataset: each clean source (a picture, or a few frames of a clip) is spoiled in known ways, so the right answer is
known and the eval can score a `colour-estimate` candidate without anyone marking anything.

    .venv/bin/python scripts/evals/colour_shots.py /path/to/clean --name colour-shots [--frames 3] [--size 480]

The folder holds clean pictures (.jpg, .png, .webp) and clips (.mp4, .mov, .mkv, ...), optionally in sub-folders; a sub-folder's name is the
item's `tags.content` (`grass/`, `sky/`, `faces/`, `indoor/`: put the scenes that fool grey-world in folders named for them, on purpose). A picture is
a shot of one frame; a clip gives `--frames` frames spread over its length (the way reels hands the estimator a shot). Pictures should be clean:
colour-correct and not faded, else "clean" is not. Source clips should be progressive or already deinterlaced; the frames are taken as they are.

Every source gives one item per kind (tags.kind), each with the frames spoiled by `evals/colour.py degrade`, in encoded RGB:

  clean     nothing done: any movement the estimator makes is harm
  warm      red up, blue down 18 %: tungsten or a warm tape
  cool      the opposite
  green     green up 15 %: the cast VHS is known for
  magenta   green down 12 %
  faded     blacks lifted by 0.08 and whites dropped by 0.12
  desat     colour at 60 %
  tape      green 8 %, fade 0.06 / 0.10 and colour at 75 % together: the realistic mix

Item: input {shots: [[degraded frame files]]}, reference {clean: [clean frame files], degradation: {...}}, tags {kind, content, source}. Frames are
PNG files under <data>/evals/media/<name>/. The same sources and options give the same items; frames already written are kept (delete them to
rebuild). Cast sizes are chosen near and past the estimator's 15 % cap, so the eval shows what the cap leaves."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from stratamodels import settings  # noqa: E402
from stratamodels.evals import colour as K  # noqa: E402
from stratamodels.evals import core as C  # noqa: E402

PICTURES = (".jpg", ".jpeg", ".png", ".webp")
VIDEO = (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mts", ".webm")
KINDS: dict[str, dict] = {
    "clean": {},
    "warm": dict(gain=(1.18, 1.0, 0.82)),
    "cool": dict(gain=(0.85, 1.0, 1.15)),
    "green": dict(gain=(0.92, 1.15, 0.92)),
    "magenta": dict(gain=(1.06, 0.88, 1.06)),
    "faded": dict(lift=0.08, drop=0.12),
    "desat": dict(saturation=0.6),
    "tape": dict(gain=(0.96, 1.08, 0.96), lift=0.06, drop=0.10, saturation=0.75),
}


def sources(folder: str) -> list[tuple[str, str, str]]:
    """(id, path, content) of each picture and clip under `folder`, sorted so the same folder always gives the same list; content is the name of
    the sub-folder it is in (empty at the top). The id is the folder-relative path with its separators and extension made into dashes, and a
    number is added when two paths still collide (lawn.jpg and lawn.png, or a-b.png and a/b.png), so no two sources share frame files."""
    found, seen = [], set()
    for root, dirs, names in os.walk(folder):
        dirs.sort()
        content = os.path.relpath(root, folder).replace(os.sep, "-")
        for n in sorted(names):
            if n.lower().endswith(PICTURES + VIDEO):
                rel = os.path.relpath(os.path.join(root, n), folder)
                sid = re.sub(r"[^A-Za-z0-9]+", "-", rel).strip("-").lower()
                base, k = sid, 1
                while sid in seen:
                    k += 1
                    sid = f"{base}-{k}"
                seen.add(sid)
                found.append((sid, os.path.join(root, n), "" if content == "." else content))
    if not found:
        raise SystemExit(f"no pictures or clips in {folder}")
    return found


def duration(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return float(out.strip())


def frames_of(path: str, count: int, size: int) -> list[np.ndarray]:
    """The clean frames of one source as float32 (H, W, 3): the picture itself, or `count` frames of a clip at 1/(count+1), 2/(count+1) ... of its
    length (so the first and last, often a fade, are left out)."""
    if path.lower().endswith(PICTURES):
        with Image.open(path) as im:
            return [_fit(im.convert("RGB"), size)]
    length = duration(path)
    out = []
    for k in range(1, count + 1):
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{length * k / (count + 1):.3f}",
                "-i",
                path,
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ],
            capture_output=True,
            check=True,
        ).stdout
        import io

        with Image.open(io.BytesIO(raw)) as im:
            out.append(_fit(im.convert("RGB"), size))
    return out


def _fit(im: Image.Image, size: int) -> np.ndarray:
    h = max(8, round(im.height * size / im.width))
    return np.asarray(im.resize((size, h), Image.Resampling.LANCZOS), np.float32) / 255.0


def save(path: str, a: np.ndarray) -> str:
    if not os.path.isfile(path):
        Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)).save(path)
    return path


def items_for(sid: str, path: str, content: str, media: str, count: int, size: int) -> list[dict]:
    clean = frames_of(path, count, size)
    clean_paths = [save(os.path.join(media, f"{sid}-clean-{i}.png"), f) for i, f in enumerate(clean)]
    out = []
    for kind, spec in KINDS.items():
        if kind == "clean":
            bad = clean_paths
        else:
            bad = [
                save(os.path.join(media, f"{sid}-{kind}-{i}.png"), K.degrade(f, **spec)) for i, f in enumerate(clean)
            ]
        degradation = {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()}
        out.append(
            dict(
                id=f"{sid}-{kind}",
                input=dict(shots=[[os.path.abspath(p) for p in bad]]),
                reference=dict(clean=[os.path.abspath(p) for p in clean_paths], degradation=degradation),
                tags=dict(kind=kind, content=content or "other", source=sid),
            )
        )
    return out


def build(folder: str, name: str, count: int = 3, size: int = 480):
    media = os.path.join(settings.data_dir(), "evals", "media", name)
    os.makedirs(media, exist_ok=True)
    items = []
    for sid, path, content in sources(folder):
        items += items_for(sid, path, content, media, count, size)
    return C.write_dataset(
        name,
        items,
        description=f"{len(items)} shots: {len(items) // len(KINDS)} clean sources, each spoiled {len(KINDS) - 1} ways and kept as is, from {os.path.basename(os.path.abspath(folder))}",
    )


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("folder", help="clean pictures and clips, in sub-folders named for their content")
    a.add_argument("--name", required=True, help="the dataset's name, e.g. colour-shots")
    a.add_argument("--frames", type=int, default=3, help="frames taken from each clip (a picture is one)")
    a.add_argument("--size", type=int, default=480, help="the width the frames are written at")
    o = a.parse_args(argv)
    ds = build(o.folder, o.name, o.frames, o.size)
    print(f"{len(ds.items)} items, version {ds.version}")


if __name__ == "__main__":
    main()
