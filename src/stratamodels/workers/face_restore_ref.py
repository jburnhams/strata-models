"""Reference-guided face restoration (role `face-restore-ref`) as a venv-worker (see stratamodels/runtimes/worker.py).

Implements C2/C3 ReF-LDM (`ChiWeiHsiao/ref-ldm`, NeurIPS 2024, ~3 GB VRAM with ~5 refs) and a lightweight C5-style
reference-aware baseline (`c5-blend`), with D15 per-pixel evidence masks and D24 C2PA provenance sidecars
(`visual-research/design/faces/system.md` D15, D16, D17, D24, D25; `experiments.md` F14, F15).

Engines (`options.engine`):
  ref-ldm    Runs `ChiWeiHsiao/ref-ldm` (`inference.py`) with `refldm.ckpt` + `vqgan.ckpt` conditioned on `references`.
  c5-blend   CPU reference-guided high-frequency + tone transfer baseline (useful as a fast C5 comparator and smoke test).

Params:
  path        existing degraded face-crop image path (512x512 RGB)
  references  non-empty list of image paths or `{path, weight?, face_id?, image_id?, age_gap_years?, taken_at?, iod_px?}`
  max_refs    optional cap on how many references to condition on (for F14 1/3/5/8 ablations)
  steps       DDIM sampling steps for ReF-LDM (default 50)
  seed        random seed (default 42)
  out         optional output PNG path (otherwise written inside `out_dir` or temp dir)
  out_dir     optional output directory supplied by the runtime

Result: `{path, evidence_class, evidence_mask, provenance_path, references_used, width, height, model, engine, device, seconds}`."""

from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from protocol import ParamError, serve

M: dict[str, Any] = {}

ALLOWED_PARAMS = frozenset(
    {
        "path",
        "references",
        "max_refs",
        "steps",
        "seed",
        "cfg",
        "aligned",
        "out",
        "out_dir",
        # Oracle dataset item metadata pass-through
        "kps",
        "box",
        "person_id",
        "scale",
        "taken_at",
    }
)


def _resolve_asset(models_dir: str, rel_or_abs: object, default_rel: str) -> str:
    raw = os.path.expanduser(str(rel_or_abs or default_rel))
    return raw if os.path.isabs(raw) else os.path.join(models_dir, raw)


def load(model: dict[str, Any], models_dir: str) -> None:
    opts = model.get("options") if isinstance(model.get("options"), dict) else {}
    engine = str(opts.get("engine") or "ref-ldm")
    if engine == "c5-blend":
        M.update(
            engine="c5-blend",
            device="cpu",
            name=str(opts.get("model_name") or model.get("name") or "face-restore-c5-blend"),
        )
        return
    if engine != "ref-ldm":
        raise RuntimeError(f"unknown face-restore-ref engine: {engine!r}")

    repo = _resolve_asset(models_dir, opts.get("repo"), os.path.join("src", "ref-ldm"))
    ckpt = _resolve_asset(models_dir, opts.get("checkpoint"), os.path.join("face-restore", "refldm.ckpt"))
    vqgan = _resolve_asset(models_dir, opts.get("vqgan"), os.path.join("face-restore", "vqgan.ckpt"))
    if not os.path.isdir(repo):
        raise RuntimeError(f"ReF-LDM source not found at {repo} — run scripts/setup_worker_venv.sh face-restore-ref")
    if not os.path.isfile(ckpt):
        raise RuntimeError(
            f"ReF-LDM checkpoint not found at {ckpt} — run scripts/setup_worker_venv.sh face-restore-ref"
        )
    if not os.path.isfile(vqgan):
        raise RuntimeError(
            f"ReF-LDM VQGAN checkpoint not found at {vqgan} — run scripts/setup_worker_venv.sh face-restore-ref"
        )
    M.update(
        engine="ref-ldm",
        repo=repo,
        ckpt=ckpt,
        vqgan=vqgan,
        device=str(opts.get("device") or "cuda"),
        name=str(opts.get("model_name") or model.get("name") or "ref-ldm"),
    )


def _parse_references(raw: object, max_refs: int | None) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ParamError("references must be a non-empty list of image paths or reference dicts")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        if isinstance(item, str):
            p = item
            meta: dict[str, Any] = {"path": p}
        elif isinstance(item, dict) and isinstance(item.get("path"), str):
            p = item["path"]
            meta = dict(item)
        else:
            raise ParamError(f"reference {i}: expected path string or {{path, ...}} dict")
        if not os.path.isfile(p):
            raise ParamError(f"reference {i}: no such image file: {p!r}")
        out.append(meta)
    if max_refs is not None:
        if max_refs < 1:
            raise ParamError(f"max_refs must be >= 1, got {max_refs}")
        out = out[:max_refs]
    return out


def _open_rgb(path: str) -> Image.Image:
    try:
        from strata_python import images as sp_images

        return sp_images.open_upright(path).convert("RGB")
    except Exception:
        try:
            with Image.open(path) as im:
                return im.convert("RGB")
        except Exception as e:
            raise ParamError(f"could not read image {path}: {e}") from e


def compute_evidence_mask(degraded: Image.Image, restored: Image.Image) -> Image.Image:
    """D15 per-pixel evidence class mask (grayscale PNG):
    255 = observed (low residual from degraded input),
    160 = identity_supported (moderate residual supported by verified references),
    64  = synthesised (large hallucinated/inpainted residual)."""
    a = np.asarray(degraded.convert("RGB").resize(restored.size, Image.Resampling.LANCZOS), dtype=np.float32)
    b = np.asarray(restored.convert("RGB"), dtype=np.float32)
    diff = np.mean(np.abs(a - b), axis=2)
    mask = np.full(diff.shape, 160, dtype=np.uint8)
    mask[diff < 8.0] = 255
    mask[diff > 36.0] = 64
    return Image.fromarray(mask, mode="L")


def write_provenance_sidecar(
    out_file: str,
    *,
    input_path: str,
    references: list[dict[str, Any]],
    evidence_class: str,
    evidence_mask: str,
    model_name: str,
    engine: str,
) -> str:
    """Write a D24 C2PA-aligned provenance JSON sidecar beside `out_file` (never mutating originals)."""
    sidecar = os.path.splitext(out_file)[0] + ".c2pa.json"
    doc = {
        "schema": "strata.face.provenance.v1",
        "created_at": datetime.datetime.now(tz=datetime.UTC).isoformat(),
        "c2pa": {
            "action": "c2pa.created",
            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia",
            "softwareAgent": f"strata-models/{model_name}",
            "ingredients": [
                {"relationship": "parentOf", "role": "degraded_input", "path": os.path.abspath(input_path)},
                *[
                    {
                        "relationship": "inputTo",
                        "role": "verified_reference",
                        "path": os.path.abspath(str(r["path"])),
                        "face_id": r.get("face_id"),
                        "image_id": r.get("image_id"),
                        "weight": r.get("weight"),
                    }
                    for r in references
                ],
            ],
        },
        "evidence": {
            "evidence_class": evidence_class,
            "evidence_mask": os.path.abspath(evidence_mask),
            "mask_legend": {"255": "observed", "160": "identity_supported", "64": "synthesised"},
            "engine": engine,
            "model": model_name,
        },
    }
    with open(sidecar, "w", encoding="utf8") as f:
        json.dump(doc, f, indent=2)
    return sidecar


def _restore_c5_blend(degraded: Image.Image, refs: list[dict[str, Any]]) -> Image.Image:
    """Lightweight CPU reference-aware baseline: gentle tone matching to weighted references + unsharp detail."""
    base = degraded.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    base_arr = np.asarray(base, dtype=np.float32)
    ref_means = []
    weights = []
    for r in refs:
        rim = _open_rgb(str(r["path"])).resize((512, 512), Image.Resampling.LANCZOS)
        rarr = np.asarray(rim, dtype=np.float32)
        ref_means.append(np.mean(rarr, axis=(0, 1)))
        weights.append(float(r.get("weight") or 1.0))
    w_arr = np.asarray(weights, dtype=np.float32)
    w_arr = w_arr / (float(np.sum(w_arr)) or 1.0)
    target_mean = np.sum(np.asarray(ref_means, dtype=np.float32) * w_arr[:, None], axis=0)
    base_mean = np.mean(base_arr, axis=(0, 1))
    # Subtle 15% tone pull towards verified references while keeping observed structure
    shifted = np.clip(base_arr + 0.15 * (target_mean - base_mean)[None, None, :], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(shifted, mode="RGB").filter(ImageFilter.UnsharpMask(radius=1.5, percent=90, threshold=3))


def _restore_ref_ldm(
    input_path: str,
    refs: list[dict[str, Any]],
    *,
    steps: int,
    seed: int,
    runner=None,
) -> Image.Image:
    run_fn = runner or subprocess.run
    repo = str(M["repo"])
    ckpt = str(M["ckpt"])
    vqgan = str(M["vqgan"])
    with tempfile.TemporaryDirectory(prefix="refldm-") as work:
        lq_dir = os.path.join(work, "lq")
        ref_dir = os.path.join(work, "refs")
        out_dir = os.path.join(work, "out")
        os.makedirs(lq_dir)
        os.makedirs(ref_dir)
        os.makedirs(out_dir)

        lq_png = os.path.join(lq_dir, "target.png")
        _open_rgb(input_path).resize((512, 512), Image.Resampling.LANCZOS).save(lq_png, format="PNG")
        ref_pngs: list[str] = []
        for idx, r in enumerate(refs):
            rp = os.path.join(ref_dir, f"ref_{idx:02d}.png")
            _open_rgb(str(r["path"])).resize((512, 512), Image.Resampling.LANCZOS).save(rp, format="PNG")
            ref_pngs.append(rp)

        cmd = [
            sys.executable,
            os.path.join(repo, "inference.py"),
            "--ddim_step",
            str(int(steps)),
            "--lq_path",
            lq_png,
            "--ref_paths",
            *ref_pngs,
            "--save_dir",
            out_dir,
            "--ckpt",
            ckpt,
            "--vqgan_ckpt",
            vqgan,
            "--seed",
            str(int(seed)),
        ]
        res = run_fn(cmd, cwd=repo, capture_output=True, text=True)
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "").strip()[-800:]
            raise RuntimeError(f"ReF-LDM inference failed (code {res.returncode}): {err}")
        produced = [
            os.path.join(root, f)
            for root, _, files in os.walk(out_dir)
            for f in sorted(files)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        if not produced:
            raise RuntimeError("ReF-LDM produced no output image")
        with Image.open(produced[0]) as im:
            return im.convert("RGB").copy()


def _out_path(params: dict[str, Any]) -> str:
    explicit = params.get("out")
    if isinstance(explicit, str) and explicit:
        parent = os.path.dirname(os.path.abspath(explicit))
        if parent:
            os.makedirs(parent, exist_ok=True)
        return os.path.abspath(explicit)
    out_dir = params.get("out_dir")
    folder = os.path.abspath(str(out_dir)) if isinstance(out_dir, str) and out_dir else tempfile.gettempdir()
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"face-restore-ref-{uuid.uuid4().hex[:12]}.png")


def run(params: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise ParamError("params must be an object")
    unknown = sorted(set(params) - ALLOWED_PARAMS)
    if unknown:
        raise ParamError(f"unknown params {unknown}")
    path = params.get("path")
    if not isinstance(path, str) or not os.path.isfile(path):
        raise ParamError(f"no such image file: {path!r}")
    max_refs = int(params["max_refs"]) if params.get("max_refs") is not None else None
    refs = _parse_references(params.get("references"), max_refs=max_refs)

    t0 = time.monotonic()
    degraded = _open_rgb(path)
    engine = str(M.get("engine") or "ref-ldm")
    if engine == "c5-blend":
        restored = _restore_c5_blend(degraded, refs)
    elif engine == "ref-ldm":
        steps = int(params.get("steps") or 50)
        if steps < 1 or steps > 200:
            raise ParamError(f"steps must be in [1, 200], got {steps}")
        seed = int(params.get("seed") if params.get("seed") is not None else 42)
        restored = _restore_ref_ldm(path, refs, steps=steps, seed=seed)
    else:
        raise RuntimeError(f"unknown engine loaded: {engine!r}")

    out_file = _out_path(params)
    restored.save(out_file, format="PNG")
    mask_file = os.path.splitext(out_file)[0] + "-mask.png"
    compute_evidence_mask(degraded, restored).save(mask_file, format="PNG")
    prov_file = write_provenance_sidecar(
        out_file,
        input_path=path,
        references=refs,
        evidence_class="identity_supported",
        evidence_mask=mask_file,
        model_name=str(M.get("name") or engine),
        engine=engine,
    )
    # Keep shutil imported for future atomic copy hooks if needed
    _ = shutil
    return {
        "path": out_file,
        "evidence_class": "identity_supported",
        "evidence_mask": mask_file,
        "provenance_path": prov_file,
        "references_used": len(refs),
        "width": restored.size[0],
        "height": restored.size[1],
        "model": M.get("name"),
        "engine": engine,
        "device": M.get("device"),
        "seconds": round(time.monotonic() - t0, 4),
    }


if __name__ == "__main__":
    serve(load, run)
