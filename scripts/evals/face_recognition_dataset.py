"""Build the `face-recognition-archive` eval dataset from the face store's confirmed faces: which recogniser tells people apart best.

Every item is one confirmed face (a person a human or the store's own confirmation named), as `{path, box, kps}` of the original
picture, with `reference = {person, box, ...}` where `person` is an anonymous `p<id>`. People with too few faces are left out, a person
is capped (so one prolific person does not decide the result), and a person has at most one face per picture and per day, so the
pairs are not near-duplicates of one burst. Tags give the cuts the answer is read by: the app, the face size (inter-ocular pixels),
and the person's age at the time when their birth date is known.

Private: items are written under the data folder (gitignored); no name or path goes into a tracked file.

    uv run python scripts/evals/face_recognition_dataset.py --name face-recognition-archive --people 150 --per-person 30 --register
    # the harder one: only faces a person confirmed, none of the large easy ones
    uv run python scripts/evals/face_recognition_dataset.py --name face-recognition-hard --human-only --max-iod 40 --min-iod 10 --register
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import urllib.request

from strata_python.clients.faces import age_at, age_band

DEFAULT_URL = os.environ.get("STRATA_MODELS_URL", "http://127.0.0.1:8366").rstrip("/")
READABLE = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})
IOD_BINS = (("iod_lt20", 0.0, 20.0), ("iod_20_40", 20.0, 40.0), ("iod_40_80", 40.0, 80.0), ("iod_gt80", 80.0, 1e9))


def _get(url: str, path: str) -> dict:
    with urllib.request.urlopen(url + path, timeout=60) as resp:
        return json.loads(resp.read())


def iod_bin(iod_px: float | None) -> str:
    if iod_px is None:
        return "iod_unknown"
    for label, lo, hi in IOD_BINS:
        if lo <= iod_px < hi:
            return label
    return "iod_gt80"


def day_key(taken_at: float | None, image_id: int) -> str:
    if taken_at is None:
        return f"image-{image_id}"
    return datetime.datetime.fromtimestamp(float(taken_at), tz=datetime.UTC).strftime("%Y-%m-%d")


def pick_faces(
    faces: list[dict],
    per_person: int,
    min_det: float,
    min_iod: float,
    rng: random.Random,
    *,
    max_iod: float | None = None,
    human_only: bool = False,
    decided_in: frozenset[str] = frozenset(),
) -> list[dict]:
    """One face per picture and per day (the sharpest), over the bar, then up to `per_person` spread at random. `human_only` keeps the
    faces whose current decision is labelled `human` (not the store's own proposals, `hint` and `embed`, or an import, which an earlier
    recogniser may have made, favouring it); `decided_in` narrows that to decisions made in those apps (an app that confirms with the
    default label is not always a person's click, so name the apps whose decisions you trust); `max_iod` leaves out the large, easy faces."""
    best: dict[str, dict] = {}
    for f in faces:
        iod = float(f.get("iod_px") or 0.0)
        if float(f.get("det_score") or 0.0) < min_det or iod < min_iod or not f.get("kps"):
            continue
        if max_iod is not None and iod >= max_iod:
            continue
        if (human_only or decided_in) and f.get("decided_by") != "human":
            continue
        if decided_in and f.get("decided_app") not in decided_in:
            continue
        key = day_key(f.get("taken_at"), int(f["image_id"]))
        prev = best.get(key)
        if prev is None or float(f.get("iod_px") or 0.0) > float(prev.get("iod_px") or 0.0):
            best[key] = f
    chosen = sorted(best.values(), key=lambda f: f["id"])
    rng.shuffle(chosen)
    return chosen[:per_person]


def collect(
    url: str,
    *,
    people: int,
    per_person: int,
    min_faces: int,
    min_det: float,
    min_iod: float,
    seed: int,
    max_iod: float | None = None,
    human_only: bool = False,
    decided_in: frozenset[str] = frozenset(),
) -> list[dict]:
    rng = random.Random(seed)
    idents = [p for p in _get(url, "/api/identities?limit=2000")["items"] if int(p.get("faces") or 0) >= min_faces]
    if len(idents) >= 2000:
        print("warning: the store lists 2000 people at most; the ones beyond are not considered")
    idents.sort(key=lambda p: -int(p["faces"]))
    paths: dict[int, tuple[str | None, str]] = {}
    items: list[dict] = []
    taken_people = 0
    for p in idents:
        if taken_people >= people:
            break
        pid = int(p["id"])
        faces = _get(url, f"/api/identities/{pid}/faces?status=confirmed&limit=5000")["items"]
        if (human_only or decided_in) and faces and not any("decided_by" in f for f in faces):
            raise SystemExit("this service does not say who decided a face yet (`decided_by`): deploy the change first")
        chosen = pick_faces(
            faces, per_person, min_det, min_iod, rng, max_iod=max_iod, human_only=human_only, decided_in=decided_in
        )
        rows = []
        for f in chosen:
            iid = int(f["image_id"])
            if iid not in paths:
                img = _get(url, f"/api/faces/images/{iid}")
                paths[iid] = (img.get("path"), str(img.get("app") or "unknown"))
            path, app = paths[iid]
            if not path or not os.path.isfile(path) or os.path.splitext(path)[1].lower() not in READABLE:
                continue  # the face-judge venv reads what Pillow reads: no HEIC or camera raw (their kept copies are not the original)
            rows.append((f, path, app))
        if len(rows) < min_faces:
            continue
        taken_people += 1
        dob = (p.get("fields") or {}).get("birth_date")
        for f, path, app in rows:
            band = age_band(age_at(dob, f.get("taken_at"))) if dob else None
            tags = dict(
                app=app,
                iod=iod_bin(f.get("iod_px")),
                **({"band": band} if band else {}),
                **({"by": f["decided_by"]} if f.get("decided_by") else {}),
            )
            items.append(
                dict(
                    id=f"f{f['id']}",
                    input=dict(path=path, box=f["box"], kps=f["kps"]),
                    reference=dict(person=f"p{pid}", box=f["box"], app=app, iod_px=f.get("iod_px"), age_band=band),
                    tags=tags,
                )
            )
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="face-recognition-archive")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--people", type=int, default=150)
    ap.add_argument("--per-person", type=int, default=30)
    ap.add_argument("--min-faces", type=int, default=12)
    ap.add_argument("--min-det", type=float, default=0.7)
    ap.add_argument("--min-iod", type=float, default=20.0)
    ap.add_argument("--max-iod", type=float, default=None, help="leave out faces this large or larger (a harder set)")
    ap.add_argument(
        "--human-only",
        action="store_true",
        help="only faces whose decision is labelled human (not hint, embed, auto or import)",
    )
    ap.add_argument(
        "--decided-in",
        default="",
        help="with that: only decisions made in these apps (comma separated), the ones whose clicks you trust",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--register", action="store_true", help="PUT the dataset to the running service (its versioned store)"
    )
    args = ap.parse_args()
    items = collect(
        args.url,
        people=args.people,
        per_person=args.per_person,
        min_faces=args.min_faces,
        min_det=args.min_det,
        min_iod=args.min_iod,
        seed=args.seed,
        max_iod=args.max_iod,
        human_only=args.human_only,
        decided_in=frozenset(a.strip() for a in args.decided_in.split(",") if a.strip()),
    )
    out = os.path.join("data", "evals", "datasets", f"{args.name}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    who = {it["reference"]["person"] for it in items}
    print(f"{len(items)} faces of {len(who)} people -> {out}")
    if args.register:
        body = json.dumps(
            dict(
                items=items,
                description=f"Confirmed faces of {len(who)} people ({len(items)} faces) from the face store; private",
            )
        ).encode()
        req = urllib.request.Request(
            f"{args.url}/api/evals/datasets/{args.name}",
            data=body,
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            print(r.read().decode()[:300])


if __name__ == "__main__":
    main()
