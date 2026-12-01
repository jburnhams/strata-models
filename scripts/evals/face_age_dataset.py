"""Build a local-only, event-deduplicated F7 chronological age eval dataset from verified people who have a birth_date
and dated photos (EXIF / capture taken_at) in strata-models' face store.

Privacy (visual-research D1, D26): outputs go under gitignored `data/evals/` with anonymous `p<id>` tags; names and
photos are never written to tracked files.

Usage:
    STRATA_DB_LIVE=1 STRATA_DB_DATABASE=omarchy uv run python scripts/evals/face_age_dataset.py \\
        --name face-age-archive --per-band 60 --register
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import urllib.request
from collections import defaultdict

from strata_python.clients.faces import AGE_BANDS, age_at, age_band

DEFAULT_URL = os.environ.get("STRATA_MODELS_URL", "http://127.0.0.1:8366").rstrip("/")
IOD_BINS = (
    ("iod_lt20", 0.0, 20.0),
    ("iod_20_40", 20.0, 40.0),
    ("iod_40_80", 40.0, 80.0),
    ("iod_gt80", 80.0, 1e9),
)


def _get(url: str, path: str) -> dict:
    with urllib.request.urlopen(url + path, timeout=30) as resp:
        return json.loads(resp.read())


def _iod_bin(iod_px: float | None) -> str:
    if iod_px is None:
        return "iod_unknown"
    for label, lo, hi in IOD_BINS:
        if lo <= iod_px < hi:
            return label
    return "iod_gt80"


def _day_key(taken_at: float) -> str:
    return datetime.datetime.fromtimestamp(taken_at, tz=datetime.UTC).strftime("%Y-%m-%d")


def _parse_iso_ts(raw: str) -> float:
    parts = [int(x) for x in raw.strip().split("-")]
    year = parts[0]
    month = parts[1] if len(parts) > 1 else 7
    day = parts[2] if len(parts) > 2 else (15 if len(parts) > 1 else 1)
    return datetime.datetime(year, month, day, tzinfo=datetime.UTC).timestamp()


def collect_candidates(
    url: str,
    *,
    seed: int = 42,
    per_band: int = 60,
    min_det: float = 0.7,
    app_dates: dict[str, float] | None = None,
    max_per_app_override: int = 20,
) -> list[dict]:
    """Fetch confirmed dated faces for all identities with birth_date, deduplicate to 1/person/day
    (or up to `max_per_app_override` distinct images per person for undated apps given an explicit `--app-date`),
    and sample up to `per_band` faces per F7 age band balanced across people."""
    rng = random.Random(seed)
    app_dates = app_dates or {}
    people = [p for p in _get(url, "/api/identities?limit=1000")["items"] if p["fields"].get("birth_date")]
    image_cache: dict[int, dict] = {}
    by_band: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    override_items: list[dict] = []

    def _get_img(iid: int) -> dict:
        img = image_cache.get(iid)
        if img is None:
            img = _get(url, f"/api/faces/images/{iid}")
            image_cache[iid] = img
        return img

    for p in people:
        pid = int(p["id"])
        dob = str(p["fields"]["birth_date"])
        faces = _get(url, f"/api/identities/{pid}/faces?status=confirmed&limit=5000")["items"]
        # Event-deduplicate dated faces: keep highest det_score face per person per UTC day
        best_per_day: dict[str, dict] = {}
        undated_faces: list[dict] = []
        for f in faces:
            if float(f.get("det_score") or 0.0) < min_det:
                continue
            age = f.get("implied_age_years")
            taken = f.get("taken_at")
            band = None if age is None else age_band(float(age))
            if age is None or band is None or taken is None:
                if app_dates:
                    undated_faces.append(f)
                continue
            day = _day_key(float(taken))
            prev = best_per_day.get(day)
            if prev is None or float(f.get("det_score") or 0.0) > float(prev.get("det_score") or 0.0):
                best_per_day[day] = f

        for day, f in sorted(best_per_day.items()):
            img = _get_img(int(f["image_id"]))
            path = img.get("path")
            if not path or not os.path.isfile(path):
                continue
            iod = f.get("iod_px")
            band = str(age_band(float(f["implied_age_years"])))
            by_band[band][pid].append(
                {
                    "id": f"f{f['id']}",
                    "input": {
                        "path": path,
                        "box": f["box"],
                        "kps": f.get("kps") or None,
                    },
                    "reference": {
                        "age": round(float(f["implied_age_years"]), 3),
                        "age_band": band,
                        "iod_px": None if iod is None else round(float(iod), 1),
                        "person": f"p{pid}",
                        "day": day,
                        "app": img.get("app") or "unknown",
                    },
                    "tags": [
                        f"band:{band}",
                        f"person:p{pid}",
                        _iod_bin(None if iod is None else float(iod)),
                        f"app:{img.get('app') or 'unknown'}",
                    ],
                }
            )

        # Include faces from apps with an explicit --app-date override (e.g. strata-reels=1989-12-25)
        if undated_faces and app_dates:
            per_app: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
            for f in undated_faces:
                img = _get_img(int(f["image_id"]))
                app = str(img.get("app") or "")
                if app not in app_dates:
                    continue
                path = img.get("path")
                if not path or not os.path.isfile(path):
                    continue
                per_app[app].append((f, img))
            for app, pairs in per_app.items():
                ts = app_dates[app]
                age = age_at(dob, ts)
                band = age_band(age)
                if age is None or band is None:
                    continue
                rng.shuffle(pairs)
                for f, img in pairs[:max_per_app_override]:
                    iod = f.get("iod_px")
                    override_items.append(
                        {
                            "id": f"f{f['id']}",
                            "input": {
                                "path": img["path"],
                                "box": f["box"],
                                "kps": f.get("kps") or None,
                            },
                            "reference": {
                                "age": round(float(age), 3),
                                "age_band": band,
                                "iod_px": None if iod is None else round(float(iod), 1),
                                "person": f"p{pid}",
                                "day": _day_key(ts),
                                "app": app,
                            },
                            "tags": [
                                f"band:{band}",
                                f"person:p{pid}",
                                _iod_bin(None if iod is None else float(iod)),
                                f"app:{app}",
                            ],
                        }
                    )

    selected: list[dict] = []
    for band_label, _, _ in AGE_BANDS:
        per_person = by_band.get(band_label)
        if not per_person:
            continue
        # Round-robin across people in this band so one prolific person doesn't dominate
        pids = sorted(per_person.keys())
        pools = {pid: list(per_person[pid]) for pid in pids}
        for pid in pids:
            rng.shuffle(pools[pid])
        chosen: list[dict] = []
        while len(chosen) < per_band and any(pools.values()):
            for pid in pids:
                if pools[pid] and len(chosen) < per_band:
                    chosen.append(pools[pid].pop())
        selected.extend(chosen)

    selected.extend(override_items)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="face-age-archive")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--per-band", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--app-date", action="append", default=[], help="Override date for an undated app: app=YYYY-MM-DD")
    ap.add_argument("--max-per-app-override", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    app_dates: dict[str, float] = {}
    for entry in args.app_date:
        app, raw_date = entry.split("=", 1)
        app_dates[app.strip()] = _parse_iso_ts(raw_date)

    items = collect_candidates(
        args.url,
        seed=args.seed,
        per_band=args.per_band,
        app_dates=app_dates,
        max_per_app_override=args.max_per_app_override,
    )
    out_path = args.out or os.path.join("data", "evals", "datasets", f"{args.name}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")

    from collections import Counter

    bands = Counter(it["reference"]["age_band"] for it in items)
    people = Counter(it["reference"]["person"] for it in items)
    iods = Counter(next(t for t in it["tags"] if t.startswith("iod_")) for it in items)
    apps = Counter(it["reference"]["app"] for it in items)
    print(f"Wrote {len(items)} items to {out_path}")
    print(f"  bands:  {dict(sorted(bands.items()))}")
    print(f"  people: {dict(sorted(people.items()))}")
    print(f"  iod:    {dict(sorted(iods.items()))}")
    print(f"  apps:   {dict(sorted(apps.items()))}")


if __name__ == "__main__":
    main()
