"""Ingest the Colab outputs of `video-enhance-vhs-refs` (the notebook's `manifest.jsonl` and its MP4s, downloaded
from Drive) as `recorded` candidates: the output dict the video worker would have made — the eval's own finish,
the Judge tab's crops and stills, the quality readings — written to a JSON lines file the `recorded` runtime replays.

Every candidate must get the same treatment the GPU candidates got, so all of it is the video worker's own code:
`finish_args` (lanczos to 1440 x 1080, x264 crf 14, the source's audio, 25 fps), `extras` (each region's
nearest-neighbour enlargement, the stills) and `quality` (fidelity against the tape, flicker, sharpness, noise —
measured against the raw source deinterlaced the plain way, whatever the candidate did). What the worker measures
live, the manifest carries from Colab: the run's seconds and peak VRAM become `seconds`/`enhance_s` and
`peak_vram_mb`, so the eval's latency and VRAM readings are the recorded ones (the `recorded` runtime marks its
outputs, and the metrics read the recorded seconds).

    uv run python scripts/evals/colab_ingest.py --from <downloaded outputs folder> \
        [--dataset vhs-clips-8] [--data data]

The folder is what the notebook left on Drive: `manifest.jsonl` (a row per run: clip, arm, seconds, peak_vram_mb,
weights, out) and the MP4s beside it. Arms become files `<data>/evals/recorded/<arm>.jsonl`, keyed by the item's
`path` — exactly what the `recorded` models in models.toml point at. The SVFR face crops are written too (arm
`svfr-faces`), for the composite candidate once that path exists.

Nothing here uses the GPU: it is ffmpeg and the worker's functions on the CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src", "stratamodels", "workers"))

import video as vw  # noqa: E402  the video worker: finish_args, extras, quality, probe — the eval's own code


def item_inputs(dataset, data):
    """The dataset's items by id: their input (path, crop, regions) is what every candidate's job params hold."""
    path = os.path.join(data, "evals", "datasets", f"{dataset}.jsonl")
    items = {}
    for line in open(path, encoding="utf8").read().splitlines():
        if line.strip() and not line.startswith("#"):
            it = json.loads(line)
            items[it["id"]] = it["input"]
    return items


def job_params(inp):
    """The params a video-enhance job gets for this item, the worker's defaults filled in."""
    return {**vw.DEFAULTS, **inp}


def resolve_out(row, from_dir):
    """The manifest row's output: the notebook wrote Drive paths (a list), and Drive is not mounted here — the file
    was downloaded into `from_dir`, so take its name and look there."""
    out = row["out"]
    out = out[0] if isinstance(out, list) else out
    path = os.path.join(from_dir, os.path.basename(out))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{row['clip']} {row.get('arm')}: {out!r} is not in {from_dir}")
    return path


def ingest_one(row, inp, out_dir, arm_label, from_dir):
    """One manifest row to a finished result: the eval's finish on the Colab output, then the worker's judging
    extras and quality readings, in the result dict the worker itself returns."""
    src = inp["path"]
    src_probe = vw.probe(src)
    p = job_params(inp)
    stem = os.path.join(out_dir, f"{inp_id(inp)}.{arm_label}")
    out = stem + ".mp4"
    vw.ffmpeg(vw.finish_args(["-i", resolve_out(row, from_dir)], p, out, src_probe["fps"], src))
    crop = vw.crop_box(p, src_probe)
    info, crops, stills = vw.extras(p, out, crop, stem)
    plain = {**p, "deinterlace": "bwdif", "cleanup": None}  # what quality measures against, as the worker does
    try:
        q = vw.quality(plain, src_probe, out, info)  # the worker passes the source's probe dict, not its path
    except Exception as e:  # the readings are context: they never fail an output
        q = dict(skipped=f"{type(e).__name__}: {e}"[:300])
    secs = float(row.get("seconds") or 0)
    return dict(
        path=out,
        width=info["width"],
        height=info["height"],
        fps=info["fps"],
        frames=info["frames"],
        seconds=round(secs, 3),
        duration_s=info["seconds"],
        engine=arm_label,
        model=None,
        crops=crops,
        stills=stills,
        enhance_s=round(secs, 3),
        fps_enhance=round(info["frames"] / secs, 3) if secs > 0 else None,
        peak_vram_mb=round(float(row.get("peak_vram_mb") or 0), 1),
        quality=q,
        weights=row.get("weights"),
        source_output=row["out"],
    )


def inp_id(inp):
    """The clip's id is not in its input (the dataset's, not the job's): the file name holds it."""
    return os.path.basename(inp["path"]).rsplit(".", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="from_dir", required=True)
    ap.add_argument("--dataset", default="vhs-clips-8")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--arms", default="ltx25-restore,ltx25-restore-ref")
    a = ap.parse_args()
    items = item_inputs(a.dataset, a.data)
    rows = [json.loads(l) for l in open(os.path.join(a.from_dir, "manifest.jsonl")).read().splitlines() if l.strip()]
    finished = os.path.join(a.data, "evals", "colab", "video-restore", "finished")
    os.makedirs(finished, exist_ok=True)
    os.makedirs(os.path.join(a.data, "evals", "recorded"), exist_ok=True)
    for arm in a.arms.split(","):
        out_rows = []
        for row in rows:
            inp = items.get(row["clip"])
            if row["arm"] != arm or inp is None:
                continue
            print(f"{row['clip']} {arm}: finishing + measuring", flush=True)
            output = ingest_one(row, inp, finished, arm, a.from_dir)
            out_rows.append(dict(key=inp["path"], item=row["clip"], output=output))
        if not out_rows:
            print(f"{arm}: no rows in the manifest")
            continue
        path = os.path.join(a.data, "evals", "recorded", f"{arm}.jsonl")
        with open(path, "w", encoding="utf8") as f:
            for r in out_rows:
                f.write(json.dumps(r) + "\n")
        print(f"{arm}: {len(out_rows)} outputs -> {path}")


if __name__ == "__main__":
    main()
