"""The best N pictures of a person over a date range, for a montage of aligned faces (`POST /api/identities/{id}/montage-set`).

The choosing is `strata_python.montage` (scores, the age-model date check, annealing); this module is only the store's side: it turns a
person's confirmed faces into candidates, measures the brightness and colour balance of the shortlist's crops (cheap: the cached 160 px
crops), and answers the picks with where each goes in the frame (`alignment`) and where its pixels are (the original when it can be read,
else the kept 1600 px copy). It decides nothing about the montage itself: an app cuts and orders the frames. A person whose
`fields.consent.allow_compose` is false is refused, as for reference selection."""

from __future__ import annotations

import dataclasses
import datetime
import math
import os
from collections.abc import Callable
from typing import Any

import sqlalchemy as sa
from strata_python import montage as M

from stratamodels.db.models import FaceImage
from stratamodels.faces.store import NotFound

EXCLUDED_CAPTURE_TYPES = frozenset({"generated", "derivative"})
# Dates over everything else: an even spread over the range counts (1.5) well above the faces' own score (0.45); the `quality` slot is spent on how far a date
# can be trusted (1 a date the face agrees with, 0 a date read off the face's apparent age), so a reliably dated picture is preferred, never required.
WEIGHTS = M.Weights(quality=0.3, ages=1.5)
SHORTLIST = 300  # candidates whose crops are read for light: the best by their own score, so a long archive costs a bounded read


def parse_time(v: Any, name: str) -> float:
    """A Unix time given as a number, or a date `YYYY`, `YYYY-MM` or `YYYY-MM-DD` (UTC; an end date is the end of that day, month or year)."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    parts = str(v).strip().split("-")
    try:
        y, mo, d = (int(parts[0]), int(parts[1]) if len(parts) > 1 else 1, int(parts[2]) if len(parts) > 2 else 1)
        t = datetime.datetime(y, mo, d, tzinfo=datetime.UTC)
    except (ValueError, IndexError):
        raise ValueError(f"{name} is a Unix time or a date like 1999, 1999-07 or 1999-07-04, not {v!r}") from None
    if name == "end":  # the end of that day, month or year
        t = (
            t.replace(year=y + 1)
            if len(parts) == 1
            else t.replace(year=y + (mo == 12), month=mo % 12 + 1)
            if len(parts) == 2
            else t + datetime.timedelta(days=1)
        )
        return math.nextafter(
            t.timestamp(), -math.inf
        )  # the last instant before the next period, fractions of a second included
    return t.timestamp()


def light_of(path: str) -> tuple[float, float] | None:
    """(mean brightness 0..1, red-against-blue balance -1..1) of a crop, or None when it cannot be read."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            raw = im.convert("RGB").resize((24, 24)).tobytes()
    except (OSError, ValueError):
        return None
    n = len(raw) / 3.0
    r, g, b = (sum(raw[i::3]) / n for i in range(3))
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0, (r - b) / (r + b + 1e-6)


def quarter_turns(kps: Any) -> int:
    """Quarter turns clockwise that bring a face upright by its eye line alone: a hint, not a decision (a tilted head or a profile has the same eye line as a picture on its side)."""
    (x0, y0), (x1, y1) = kps[0], kps[1]
    return (-round(math.degrees(math.atan2(y1 - y0, x1 - x0)) / 90.0)) % 4


def _dropped_answer(dropped: dict[str, str]) -> dict:
    reasons: dict[str, int] = {}
    for why in dropped.values():
        key = "date disagrees with the face" if "years off" in why else why
        reasons[key] = reasons.get(key, 0) + 1
    return dict(
        count=len(dropped),
        reasons=reasons,
        faces=[dict(face_id=int(k), why=v) for k, v in list(dropped.items())[:50]],
    )


def select(
    store: Any,
    identity_id: int,
    *,
    n: int,
    start: Any = None,
    end: Any = None,
    use_ages: bool | None = None,
    target: M.Target | None = None,
    tolerance_years: float = 3.0,
    iters: int = 4000,
    seed: int = 0,
    measure_light: bool = True,
    crop_path: Callable[[int], str | None] | None = None,
    medium_url: Callable[[int], str] = lambda image_id: f"/api/faces/images/{image_id}/picture",
    medium_px: int = 1600,
) -> dict:
    """The answer of `montage-set`: {allowed, n, range, pool, dropped, score, parts, weights, target, items}. `crop_path(face_id)` gives a
    cached crop to measure light on (None when there is none); without it, or with `measure_light` false, light is left out of the score.

    `start` and `end` are optional: left out, they are the earliest and latest date available. `use_ages` (default true) lets a picture whose date
    is missing or disagrees with the face (a scan of a childhood photo carries its scan date) count at the date its estimated age puts it, given
    the person's birth date, instead of being left out: such a picture is scored as less reliably dated (`WEIGHTS`), so one with a trustworthy date is
    preferred, and the range grows to take in an earlier one. Even coverage of the range outweighs the pictures' own scores (`WEIGHTS`)."""
    if n < 1:
        raise ValueError("n is at least 1")
    t0 = None if start in (None, "") else parse_time(start, "start")
    t1 = None if end in (None, "") else parse_time(end, "end")
    if t0 is not None and t1 is not None and t1 <= t0:
        raise ValueError("end is not after start")
    ages_ok = True if use_ages is None else use_ages
    target = target or M.Target()
    ident = store.identity(identity_id)
    if ((ident.get("fields") or {}).get("consent") or {}).get("allow_compose") is False:
        return dict(allowed=False, n=n, items=[], pool=0, dropped=[])
    rows: list[dict] = []
    for offset in range(0, 1_000_000, 5000):
        page = store.faces_of(identity_id, "confirmed", 5000, offset)
        rows += page
        if len(page) < 5000:
            break
    with store.session() as s:
        imgs = {
            i.id: i
            for i in s.scalars(sa.select(FaceImage).where(FaceImage.id.in_({int(r["image_id"]) for r in rows} or {0})))
        }
        info = {
            i: dict(
                width=img.width,
                height=img.height,
                app=img.app,
                ref=img.ref,
                path=img.path,
                capture=img.capture_type,
                medium=img.medium,
            )
            for i, img in imgs.items()
        }
    faces: dict[str, M.Face] = {}
    by_key: dict[str, dict] = {}
    dropped: dict[str, str] = {}
    for r in rows:
        im = info.get(int(r["image_id"]))
        key = str(r["id"])
        if im is None or not im["width"] or not im["height"]:
            dropped[key] = "the picture's size is not known"
        elif not (im["medium"] or (im["path"] and os.path.isfile(im["path"]))):
            dropped[key] = "no picture to show: neither the original nor a kept copy"
        elif im["capture"] in EXCLUDED_CAPTURE_TYPES:
            dropped[key] = f"a {im['capture']} picture"
        elif len(r.get("kps") or []) != 5:
            dropped[key] = "no landmarks"
        else:
            pose = r.get("pose") or [0.0, 0.0, 0.0]
            faces[key] = M.Face(
                key=key,
                taken_at=r.get("taken_at"),
                box=tuple(float(v) for v in r["box"]),  # type: ignore[arg-type]
                kps=tuple((float(p[0]), float(p[1])) for p in r["kps"]),  # type: ignore[arg-type]
                width=float(im["width"]),
                height=float(im["height"]),
                yaw=float(pose[1]) if len(pose) > 1 else 0.0,
                pitch=float(pose[0]) if pose else 0.0,
                age=r.get("implied_age_years"),
                est_age=r.get("age_years") if r.get("age_source") == "model" else None,
            )
            by_key[key] = r
    kept, off = M.date_outliers(list(faces.values()), tolerance_years)
    dropped.update(off)
    redated: set[str] = set()
    birth = (ident.get("fields") or {}).get("birth_date")
    if ages_ok and isinstance(birth, str) and off:
        try:
            born = parse_time(birth, "start")
        except ValueError:
            born = None
        if born is not None:
            for key in list(off):
                f = faces[key]
                if f.est_age is None or f.est_age < 0:
                    continue
                when = born + f.est_age * 365.25 * M.SECONDS_PER_DAY
                if (t0 is None or when >= t0) and (t1 is None or when <= t1):
                    kept.append(dataclasses.replace(f, taken_at=when, age=f.est_age))
                    redated.add(key)
                    del dropped[key]
    kept = [
        dataclasses.replace(f, quality=0.0 if f.key in redated else 1.0) for f in kept
    ]  # how far the date can be trusted
    # the open end of the range is the earliest or latest date there is within the end that was stated
    dates = [
        f.taken_at
        for f in kept
        if f.taken_at is not None and (t0 is None or f.taken_at >= t0) and (t1 is None or f.taken_at <= t1)
    ]
    if not dates:
        return dict(allowed=True, n=n, range=[t0, t1], pool=0, found=0, items=[], dropped=_dropped_answer(dropped))
    if t0 is None:
        t0 = min(dates)
    if t1 is None:
        t1 = math.nextafter(max(dates) + 1.0, math.inf)
    if t1 <= t0:
        t1 = math.nextafter(t0 + 1.0, math.inf)
    inside = [f for f in kept if f.taken_at is not None and t0 <= f.taken_at <= t1]
    # one candidate a day, then the best by their own score get their crop read for light
    per_day: dict[int, M.Face] = {}
    for f in inside:
        day = int((f.taken_at or 0.0) // M.SECONDS_PER_DAY)
        if day not in per_day or M.face_score(f, target, WEIGHTS) > M.face_score(per_day[day], target, WEIGHTS):
            per_day[day] = f
    # the shortlist keeps the best of every stretch of the range first (a poor scan from a sparse year must not lose to a dense year's best), then the best of the rest
    ranked = sorted(per_day.values(), key=lambda f: -M.face_score(f, target, WEIGHTS))
    room = max(SHORTLIST, n)  # never fewer than asked for
    stretches = max(1, min(room // 2, max(n * 4, 40)))
    width = (t1 - t0) / stretches or 1.0
    best_of: dict[int, M.Face] = {}
    for f in ranked:
        best_of.setdefault(min(stretches - 1, int(((f.taken_at if f.taken_at is not None else t0) - t0) / width)), f)
    short = list(best_of.values())
    short += [f for f in ranked if f not in short][: max(0, room - len(short))]
    if measure_light and crop_path is not None:
        lit: list[M.Face] = []
        for f in short:
            p = crop_path(int(f.key))
            reading = light_of(p) if p and os.path.isfile(p) else None
            lit.append(dataclasses.replace(f, luma=reading[0], warmth=reading[1]) if reading else f)
        short = lit
    got = M.pick(short, n, start=t0, end=t1, target=target, weights=WEIGHTS, iters=iters, seed=seed)
    items = []
    for f in got.faces:
        r, im = by_key[f.key], info[int(by_key[f.key]["image_id"])]
        a = M.alignment(f, target)
        original = im["path"] if im["path"] and os.path.isfile(im["path"]) else None
        items.append(
            dict(
                face_id=int(f.key),
                image_id=int(r["image_id"]),
                app=im["app"],
                ref=im["ref"],
                taken_at=f.taken_at,
                age=f.age,
                box=list(f.box),
                kps=[list(p) for p in f.kps],
                width=int(f.width),
                height=int(f.height),
                alignment=dataclasses.asdict(a),
                score=round(got.face_scores[f.key], 4),
                luma=f.luma,
                warmth=f.warmth,
                rotate=int(r.get("turn") or 0),
                dated_by="age" if f.key in redated else "date",
                source=dict(
                    original=original,
                    medium=medium_url(int(r["image_id"])),
                    # the kept copy fits MEDIUM_PX, so its pixels are the original's times this: scale the alignment (in original pixels) by it
                    medium_scale=round(min(1.0, medium_px / max(f.width, f.height)), 6),
                ),
            )
        )
    return dict(
        allowed=True,
        n=n,
        range=[t0, t1],
        pool=len(per_day),
        found=len(items),
        dropped=_dropped_answer(dropped),
        redated=len(redated),
        score=round(
            (WEIGHTS.face * got.parts["face"] + WEIGHTS.ages * got.parts["ages"] + WEIGHTS.alike * got.parts["alike"])
            / (WEIGHTS.face + WEIGHTS.ages + WEIGHTS.alike),
            4,
        ),  # from the parts: the picked score leaves out the ages unit the parts use
        parts={k: round(v, 4) for k, v in got.parts.items()},
        weights=dataclasses.asdict(WEIGHTS),
        target=dataclasses.asdict(target),
        items=items,
    )


__all__ = ["NotFound", "parse_time", "select"]
