"""Which settings of colour-estimate give the best flat base for a look, by measurement (docs/evals.md, `colour-neutralise`).

    uv run python scripts/evals/colour_neutralise.py manifest.json [--rendered "name=folder" ...]

The manifest (private: it names a tape's pictures) is JSON:
    {"shots": [{"id": 4, "keyframes": [paths the estimator is given], "frames": {"mid": png, "q1": png, ...}}],
     "neutral": [[shot, x0, y0, x1, y1]],            # things that are white or grey, on the "mid" frame
     "surfaces": {"carpet": [[shot, x0, y0, x1, y1], ...]}}   # one real surface in several shots
`frames` are ungraded pictures from the app's render path; patch boxes are in their pixels. Each setting is applied with the same arithmetic as
the render's filters (near, not exact: confirm a winner on real renders). `--rendered name=folder` measures real renders instead (files
`<shot, two digits>-<tag>.png`, as `frames` names them).

THE RULE, fixed before the first score:
  eligible: mean clipped share (a channel at the top, or a pixel at black) at most 0.5 point above no fix, and no shot more than 3 above;
  score (lower better): mean of neutral chroma / no fix, same-surface spread / no fix, and 1 - share of an injected shift removed;
  ties within 0.02 go to the setting that moves the pixels least."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np
from PIL import Image

from stratamodels.runtimes import colourestimate as ce

L709 = np.array([0.2126, 0.7152, 0.0722], np.float32)
SHIFTS = {
    "warm": ([1.1, 1.0, 0.9], 0.0, 1.0),
    "cool": ([0.9, 1.0, 1.1], 0.0, 1.0),
    "green": ([0.95, 1.1, 0.95], 0.0, 1.0),
    "lifted black": ([1.0, 1.0, 1.0], 0.06, 1.0),
    "dull white": ([1.0, 1.0, 1.0], 0.0, 0.85),
}
FULL: dict[str, Any] = dict(levels=1.0, max_lift=1.25, halve_dominant=True)
VARIANTS: dict[str, dict[str, Any] | None] = {
    "no fix": None,
    "white balance only": {},
    "white balance, halved on one hue": dict(halve_dominant=True),
    "white balance and lift": dict(max_lift=1.25),
    "white balance and half levels": dict(levels=0.5),
    "everything, half": dict(FULL, amount=0.5, max_lift=1.25),
    "everything": FULL,
}


def apply(x: Any, grade: dict[str, Any] | None) -> Any:
    """colorlevels, the channel gains, then saturation: what strata-python's `grade.fix_filters` does to a picture."""
    if grade is None:
        return x
    y = np.clip((x - grade["black"]) / (grade["white"] - grade["black"]), 0, 1) * np.array(grade["gain"], np.float32)
    y = np.clip(y, 0, 1)
    if grade["saturation"] != 1.0:
        luma = (y @ L709)[..., None]
        y = np.clip(luma + (y - luma) * grade["saturation"], 0, 1)
    return y.astype(np.float32)


def lab(x: Any) -> Any:
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32)
    xyz = lin @ m / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def load(path: str) -> Any:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), np.float32) / 255.0


def inner(x: Any) -> Any:
    """Every second pixel inside the borders the estimator also leaves out."""
    h, w = x.shape[:2]
    left, top, right, bottom = ce.CROP
    return x[int(h * top) : h - int(h * bottom) : 2, int(w * left) : w - int(w * right) : 2].reshape(-1, 3)


def shifted(x: Any, name: str) -> Any:
    gain, low, high = SHIFTS[name]
    return np.clip(low + x * np.array(gain, np.float32) * (high - low), 0, 1).astype(np.float32)


def measure(
    manifest: Any, keys: Any, plain: Any, kw: dict[str, Any] | None, rendered: str | None = None
) -> dict[str, Any]:
    ids = [s["id"] for s in manifest["shots"]]
    grades = {i: None if kw is None else ce.estimate(keys[i], **kw)["grade"] for i in ids}
    if rendered is None:
        after = {i: {t: apply(x, grades[i]) for t, x in plain[i].items()} for i in ids}
    else:
        after = {i: {t: load(os.path.join(rendered, f"{i:02d}-{t}.png")) for t in plain[i]} for i in ids}

    def patch(p: list[int]) -> Any:
        i, x0, y0, x1, y1 = p
        return lab(after[i]["mid"][y0:y1, x0:x1].reshape(-1, 3).mean(0))

    spread = []
    for group in manifest["surfaces"].values():
        m = np.array([patch(p) for p in group])
        spread.append(np.linalg.norm(m - m.mean(0), axis=1).mean())
    pooled = {i: np.concatenate([inner(x) for x in after[i].values()]) for i in ids}
    clip = {i: float((v.max(1) >= 254 / 255).mean() + (v.max(1) <= 2 / 255).mean()) * 100 for i, v in pooled.items()}
    casts = np.array([lab(v)[:, 1:].mean(0) for v in pooled.values()])
    luma = [v @ L709 for v in pooled.values()]
    removed = None
    if rendered is None:
        shares = []
        for name in SHIFTS:
            error, injected = [], []
            for i in ids:
                clean = keys[i][len(keys[i]) // 2].reshape(-1, 3)
                dirty = shifted(clean, name)
                g = None if kw is None else ce.estimate([shifted(f, name) for f in keys[i]], **kw)["grade"]
                error.append(np.mean((apply(dirty, g) - apply(clean, grades[i])) ** 2))
                injected.append(np.mean((dirty - clean) ** 2))
            shares.append(1 - np.sqrt(np.mean(error)) / np.sqrt(np.mean(injected)))
        removed = float(np.mean(shares))
    return dict(
        neutral=float(np.mean([np.hypot(*patch(p)[1:]) for p in manifest["neutral"]])),
        spread=float(np.mean(spread)),
        removed=removed,
        clip=float(np.mean(list(clip.values()))),
        clip_by=clip,
        sd_cast=float(np.hypot(*casts.std(0))),
        sd_black=float(np.std([np.percentile(y, 1) for y in luma])),
        sd_white=float(np.std([np.percentile(y, 99) for y in luma])),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="measure colour-estimate settings on a tape's frames")
    parser.add_argument("manifest")
    parser.add_argument("--rendered", action="append", default=[], help="name=folder of real renders")
    args = parser.parse_args()
    with open(args.manifest, encoding="utf8") as f:
        manifest = json.load(f)
    keys = {s["id"]: [ce.read(p, ce.SIZE) for p in s["keyframes"]] for s in manifest["shots"]}
    plain = {s["id"]: {t: load(p) for t, p in s["frames"].items()} for s in manifest["shots"]}
    base = measure(manifest, keys, plain, None)
    rows = {name: base if kw is None else measure(manifest, keys, plain, kw) for name, kw in VARIANTS.items()}
    for spec in args.rendered:
        name, folder = spec.split("=", 1)
        rows[f"render: {name}"] = measure(manifest, keys, plain, None, rendered=folder)
    print(f"{'setting':34s}neutral  spread removed  clip% sd_cast sd_black sd_white  eligible score")
    for name, r in rows.items():
        ok = r["clip"] <= base["clip"] + 0.5 and max(r["clip_by"][i] - base["clip_by"][i] for i in r["clip_by"]) <= 3
        score, removed = "", "      -"
        if r["removed"] is not None:
            score = f"{(r['neutral'] / base['neutral'] + r['spread'] / base['spread'] + 1 - r['removed']) / 3:.3f}"
            removed = f"{r['removed']:7.3f}"
        print(
            f"{name:34s}{r['neutral']:7.2f} {r['spread']:7.2f} {removed} {r['clip']:6.2f} {r['sd_cast']:7.2f} {r['sd_black']:8.3f} {r['sd_white']:8.3f}  {ok!s:8s} {score}"
        )


if __name__ == "__main__":
    main()
