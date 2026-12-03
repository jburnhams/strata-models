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

Result: `{path, evidence_class, evidence_mask, provenance_path, references_used (the paths conditioned on, as face-generate reports them), width, height, model, engine, device, seconds}`."""

from __future__ import annotations

import contextlib
import datetime
import json
import os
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
        "ref_sets",
        "ref_mode",
        "max_refs",
        "steps",
        "seed",
        "cfg",
        "blend",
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
    import torch
    from omegaconf import OmegaConf  # type: ignore[import-not-found]

    # CompVis latent-diffusion (used by ReF-LDM) imports rank_zero_only from
    # pytorch_lightning.utilities.distributed, which moved to utilities.rank_zero in Lightning 2.x.
    if "pytorch_lightning.utilities.distributed" not in sys.modules:
        try:
            import pytorch_lightning.utilities.rank_zero as _pl_rz  # type: ignore[import-not-found]

            sys.modules["pytorch_lightning.utilities.distributed"] = _pl_rz
        except ImportError:
            pass

    if repo not in sys.path:
        sys.path.insert(0, repo)
    from ldm.models.diffusion.ddim import DDIMSampler  # type: ignore[import-not-found]
    from ldm.util import instantiate_from_config  # type: ignore[import-not-found]

    device_str = str(opts.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_str)
    cfg_path = _resolve_asset(models_dir, opts.get("config"), os.path.join(repo, "configs", "refldm.yaml"))
    model_config = OmegaConf.load(cfg_path)
    model_config.model.params.first_stage_config.params.ckpt_path = vqgan
    for k in ("ckpt_path", "perceptual_loss_config"):
        model_config.model.params.pop(k, None)
    # ReF-LDM's vqgan.ckpt and refldm.ckpt are PyTorch Lightning checkpoints containing non-tensor metadata;
    # PyTorch 2.6+ defaults torch.load to weights_only=True, which rejects Lightning checkpoints.
    _orig_torch_load = torch.load

    def _compat_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        net = instantiate_from_config(model_config.model)
        net.load_state_dict(_compat_load(ckpt, map_location=device), strict=False)
    finally:
        torch.load = _orig_torch_load
    net.to(device)
    net.eval()
    sampler = DDIMSampler(net, print_tqdm=False, schedule=str(opts.get("schedule") or "uniform_trailing"))
    M.update(
        engine="ref-ldm",
        net=net,
        sampler=sampler,
        device=device_str,
        torch_device=device,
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


def _open_ref_crop(ref: dict[str, Any], size: int = 512, pad: float = 1.6) -> Image.Image:
    """Open a reference image, cropping a padded square around `ref['box']` when supplied (e.g. full-photo references
    from `POST /api/identities/{id}/references`), or resizing directly for already-cropped path-only references."""
    im = _open_rgb(str(ref["path"]))
    box = ref.get("box")
    if isinstance(box, list | tuple) and len(box) == 4:
        w, h = im.size
        x0, y0, x1, y1 = (float(v) for v in box)
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        side = max(x1 - x0, y1 - y0, 1.0) * pad
        half = side / 2.0
        left = max(0, int(round(cx - half)))
        top = max(0, int(round(cy - half)))
        right = min(w, int(round(cx + half)))
        bottom = min(h, int(round(cy + half)))
        if right > left and bottom > top:
            im = im.crop((left, top, right, bottom))
    return im.resize((size, size), Image.Resampling.LANCZOS)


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
        rim = _open_ref_crop(r)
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


def _pil_to_norm_tensor(im: Image.Image):
    import torch

    arr = np.asarray(im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32)
    arr = np.ascontiguousarray(arr.transpose(2, 0, 1))
    return torch.from_numpy(arr) / 127.5 - 1.0


def _restore_ref_ldm(
    degraded: Image.Image,
    refs: list[dict[str, Any]],
    *,
    steps: int,
    seed: int,
    cfg_scale: float = 1.5,
) -> Image.Image:
    import torch

    net = M["net"]
    sampler = M["sampler"]
    device = M["torch_device"]
    latent_shape = [net.model.diffusion_model.out_channels, net.image_size, net.image_size]
    torch.manual_seed(int(seed))
    x_t = torch.randn([1, *latent_shape], device=device)

    with torch.no_grad():
        lq_t = _pil_to_norm_tensor(degraded).unsqueeze(0).to(device)
        # Encode each 512x512 reference individually through VQGAN before concatenating in latent space
        # (concatenating N images horizontally before encoding causes quadratic attention memory and OOMs at N=5 on 12 GB).
        amp_ctx = (
            torch.autocast("cuda", dtype=torch.float16)
            if getattr(device, "type", str(device)) == "cuda"
            else contextlib.nullcontext()
        )
        with amp_ctx:
            lq_cond = net.get_learned_conditioning({"lq_image": lq_t})["lq_image"]
            ref_latents = [
                net.get_learned_conditioning(
                    {"ref_image": _pil_to_norm_tensor(_open_ref_crop(r)).unsqueeze(0).to(device)}
                )["ref_image"]
                for r in refs
            ]
            cond = {"lq_image": lq_cond, "ref_image": torch.cat(ref_latents, dim=-1)}
            uc = None
            if cfg_scale != 1.0:
                uc = {k: v.detach().clone() for k, v in cond.items()}
                uc["ref_image"] = uc["ref_image"] * 0
            with net.ema_scope():
                out_latent, _ = sampler.sample(
                    S=int(steps),
                    unconditional_guidance_scale=float(cfg_scale),
                    conditioning=cond,
                    unconditional_conditioning=uc,
                    shape=latent_shape,
                    x_T=x_t,
                    batch_size=1,
                    verbose=False,
                )
            out_img = net.decode_first_stage(out_latent)
        out_np = ((out_img + 1.0) / 2.0).clamp(0.0, 1.0).squeeze(0).float().cpu().numpy()
    rgb = (out_np * 255.0).round().clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
    return Image.fromarray(rgb, mode="RGB")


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
    # Validated before the model runs: a bad value must be a ParamError (the request's fault), not a failure after inference that unloads a healthy model.
    try:
        blend = float(params["blend"]) if params.get("blend") is not None else 1.0
    except (TypeError, ValueError) as e:
        raise ParamError(f"blend must be a number in [0, 1], got {params.get('blend')!r}") from e
    if not (0.0 <= blend <= 1.0):
        raise ParamError(f"blend must be in [0, 1], got {blend}")
    raw_refs = params.get("references")
    ref_mode = params.get("ref_mode")
    ref_sets = params.get("ref_sets")
    if isinstance(ref_mode, str) and isinstance(ref_sets, dict) and ref_mode in ref_sets:
        raw_refs = ref_sets[ref_mode]
    refs = _parse_references(raw_refs, max_refs=max_refs)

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
        cfg_scale = float(params.get("cfg") if params.get("cfg") is not None else 1.5)
        restored = _restore_ref_ldm(degraded, refs, steps=steps, seed=seed, cfg_scale=cfg_scale)
    else:
        raise RuntimeError(f"unknown engine loaded: {engine!r}")

    if blend < 1.0:
        base_rs = degraded.convert("RGB").resize(restored.size, Image.Resampling.LANCZOS)
        arr = blend * np.asarray(restored, dtype=np.float32) + (1.0 - blend) * np.asarray(base_rs, dtype=np.float32)
        restored = Image.fromarray(arr.round().clip(0, 255).astype(np.uint8), mode="RGB")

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
    return {
        "path": out_file,
        "evidence_class": "identity_supported",
        "evidence_mask": mask_file,
        "provenance_path": prov_file,
        "references_used": [r["path"] for r in refs],
        "width": restored.size[0],
        "height": restored.size[1],
        "model": M.get("name"),
        "engine": engine,
        "device": M.get("device"),
        "seconds": round(time.monotonic() - t0, 4),
    }


if __name__ == "__main__":
    serve(load, run)
