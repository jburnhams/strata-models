"""Build the upload pack for the Colab candidates of `video-enhance-vhs-refs` (the reference-guided video restorers
that need more than the 12 GB card: LTX-2.5 Restore, VACE 14B).

Two things a Colab run needs, and nothing else:
  clips/   every eval clip prepared exactly as the video worker prepares it (bwdif to 50p with the item's field order
           forced, the active picture cropped, 768 x 576 square pixels): FFV1 (what the models should read) and an
           h264 crf 10 twin (for loaders that cannot read FFV1). The models see the tape, not a denoised or sharpened
           version of it: the Restore card asks for no preprocessing beyond deinterlacing.
  refs/    the face-store references of the people in each clip, cropped at 512 px: the identity material for
           LTX-2.5 Restore's reference-image slot and VACE's src_ref_images. Who is in a clip is found by running
           `face-tracks` on it (through the running service, as a job) and grouping the tracks; each group's
           suggested identity gets its C4 references (`POST /api/identities/{id}/references`, the same selector the
           face-restore work uses: d17, the tape's date, at most a year of age gap).

manifest.json names every file and why it is there. Privacy: the whole folder leaves omarchy (it is what gets uploaded
to Drive), so the folder lives under the gitignored data folder, and the Drive copy should be deleted after the run.

    uv run python scripts/evals/colab_restore_pack.py [--out data/evals/colab/video-restore] [--url http://127.0.0.1:8366]
        [--dataset vhs-clips-8] [--fps 5] [--refs 3] [--px 512]

Reads the dataset and the face store through the API; writes the pack; uses the GPU only for the face-tracks jobs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

TAPE_TAKEN_AT = 629683200.0  # the tape is Xmas 1989: the age gap of references is measured against it


def _call(url, path, body=None, timeout=600):
    r = urllib.request.Request(
        url.rstrip("/") + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.load(f)


def ffmpeg(args):
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(r.stderr or b'').decode(errors='replace').strip()[-500:]}")


def prep_filter(item, w, h):
    """The eval's own preparation chain, exactly as workers/video.py builds it for these items."""
    x, y, cw, ch = item["crop"]
    f = [f"bwdif=mode=send_field:parity={item['field_order']}:deint=all"]
    if (x, y, cw, ch) != (0, 0, w, h):
        f.append(f"crop={cw}:{ch}:{x}:{y}")
    f.append("scale=768:576:flags=lanczos,setsar=1")
    return ",".join(f)


def source_size(path):
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            path,
        ],
        capture_output=True,
        text=True,
    )
    w, h = r.stdout.strip().split(",")
    return int(w), int(h)


def prepare_clip(it, out_dir):
    """One item to FFV1 (bit-exact after the prep) and an h264 twin; returns the two paths."""
    inp = it["input"]
    stem = os.path.join(out_dir, "clips", it["id"])
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    src, w, h = inp["path"], *source_size(inp["path"])
    vf = prep_filter(inp, w, h)
    ffv1, mp4 = stem + ".prep.mkv", stem + ".prep.mp4"
    if not os.path.isfile(ffv1):
        ffmpeg(["-i", src, "-an", "-vf", vf, "-c:v", "ffv1", "-level", "3", ffv1])
    if not os.path.isfile(mp4):
        ffmpeg(
            [
                "-i",
                src,
                "-an",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "10",
                "-pix_fmt",
                "yuv420p",
                mp4,
            ]
        )
    return ffv1, mp4


def clip_identities(url, item, fps):
    """Who is in the clip: face-tracks as a job through the service, then the tracks grouped (each group's suggested
    identity is only a suggestion, so the manifest records the similarity to let a person check it)."""
    r = _call(
        url,
        "/api/run/face-tracks",
        {"app": "colab-pack", "params": {"path": item["path"], "fps": fps, "images": False}},
        timeout=1200,
    )
    result = r.get("result") or r
    tracks = result.get("tracks") or []
    if not tracks:
        return []
    apart = [[str(a), str(b)] for a, b in (result.get("together") or [])]
    g = _call(
        url,
        "/api/faces/group-tracks",
        {
            "app": "colab-pack",
            "tracks": [{"key": str(t["id"]), "embedding": t["embedding"]} for t in tracks],
            "apart": apart,
        },
    )
    found = []
    for grp in g.get("groups") or []:
        sug = grp.get("suggested") or {}
        found.append(
            dict(
                identity=sug.get("identity_id"),
                name=sug.get("name"),
                share=sug.get("share"),
                tracks=[str(t) for t in grp.get("tracks") or []],
            )
        )
    return found


def save_references(url, identity, out_dir, refs, px):
    """The identity's C4 references, cropped at `px` for LTX's reference-image slot and VACE's ref images. The
    selector ranks the tape's own VHS frames first (age gap 0 is what it is asked for), but a restoration reference
    must be sharper than the tape: clean photos (born-digital, print scans) are preferred, VHS frames only as a
    fallback, and what was used is recorded in the manifest."""
    sel = _call(
        url,
        f"/api/identities/{identity}/references",
        {"target_taken_at": TAPE_TAKEN_AT, "k": 40, "max_age_gap_years": 1.0, "strategy": "d17"},
    )

    # a restoration reference must be sharper than the tape, but never from the wrong era: a clean photo within
    # +-10 years of the tape beats anything, then the tape's own frames in the selector's order (a 2020s photo of
    # a six-year-old would tell the model the wrong face).
    def rank(r):
        gap = abs(r.get("age_gap_years") or 99)
        return (0, gap) if r.get("capture_type") != "video_frame" and gap <= 10 else (1, 0)

    ranked = sorted(sel.get("references") or [], key=rank)
    saved, used = [], []
    for r in ranked:
        fid = int(r["face_id"])
        path = os.path.join(out_dir, "refs", f"p{identity}_f{fid}.jpg")
        if not os.path.isfile(path):
            try:
                with urllib.request.urlopen(f"{url.rstrip('/')}/api/faces/{fid}/crop?px={px}&pad=1.6", timeout=60) as f:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    tmp = path + ".part"
                    with open(tmp, "wb") as out:
                        out.write(f.read())
                    os.replace(tmp, path)
            except Exception as e:  # a reference that cannot be read is skipped, not fatal
                print(f"  reference {fid} skipped: {e}", file=sys.stderr)
                continue
        saved.append(path)
        used.append(dict(face_id=fid, capture_type=r.get("capture_type"), age_gap_years=r.get("age_gap_years")))
        if len(saved) >= refs:
            break
    return [
        os.path.relpath(p, out_dir) for p in saved
    ], used  # pack-relative: the notebook joins them to the Drive pack root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/evals/colab/video-restore")
    ap.add_argument("--url", default="http://127.0.0.1:8366")
    ap.add_argument("--dataset", default="vhs-clips-8")
    ap.add_argument("--fps", type=int, default=5)
    ap.add_argument("--refs", type=int, default=3)
    ap.add_argument("--px", type=int, default=512)
    a = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo root
    ds_path = os.path.join(root, "data", "evals", "datasets", f"{a.dataset}.jsonl")
    raw = open(ds_path, encoding="utf8").read().splitlines()
    items = [json.loads(l) for l in raw if l.strip() and not l.startswith("#")]
    version = hashlib.sha256(open(ds_path, "rb").read()).hexdigest()[:12]
    os.makedirs(a.out, exist_ok=True)
    print(f"{len(items)} items, dataset {a.dataset} {version}", flush=True)

    manifest = dict(dataset=a.dataset, version=version, fps=a.fps, created=int(time.time()), items=[])
    seen: dict[
        int, tuple[list[str], list[dict]]
    ] = {}  # identity -> (reference crops, what they are), shared between clips
    for it in items:
        inp = it["input"]
        print(f"{it['id']}: preparing", flush=True)
        ffv1, mp4 = prepare_clip(it, a.out)
        entry = dict(id=it["id"], clip=dict(ffv1=ffv1, h264=mp4), regions=inp.get("regions") or [], identities=[])
        has_faces = any("face" in (r.get("id") or "") for r in inp.get("regions") or [])
        if has_faces:
            for grp in clip_identities(a.url, inp, a.fps):
                ident = grp["identity"]
                if ident is None:
                    entry["identities"].append({**grp, "refs": []})  # unnamed: nothing to reference
                    continue
                if ident not in seen:
                    print(f"  identity {ident} ({grp['name']}): references", flush=True)
                    seen[ident] = save_references(a.url, ident, a.out, a.refs, a.px)
                entry["identities"].append({**grp, "refs": seen[ident][0], "ref_faces": seen[ident][1]})
        manifest["items"].append(entry)
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf8") as f:
        json.dump(manifest, f, indent=1)
    print(f"manifest written: {os.path.join(a.out, 'manifest.json')}")


if __name__ == "__main__":
    main()
