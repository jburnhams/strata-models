"""Blind face restoration (role `face-restore-blind`) as a venv-worker (see stratamodels/runtimes/worker.py).

Implements the C0 classical baselines and C1 blind neural comparators from `visual-research/design/faces/system.md`
(D15, D16, D25) and `experiments.md` (F13):

Engines (`options.engine`):
  classical   CPU, no GPU: `passthrough` (degraded-input floor, D23), `lanczos` (Lanczos + gentle unsharp),
              or `denoise` (edge-preserving median blend + unsharp). Tagged `evidence_class = "observed"`.
  codeformer  CodeFormer (`sczhou/CodeFormer`, S-Lab License 1.0 non-commercial) with fidelity knob `w` in [0, 1].
              Tagged `evidence_class = "synthesised"` at every `w` (D15).
  gfpgan      GFPGAN v1.4 (`TencentARC/GFPGAN`, clean arch, no custom CUDA ops) with `weight` in [0, 1].
              Tagged `evidence_class = "synthesised"` (D15).

Params:
  path        existing face-crop image path (aligned 512x512 RGB)
  out         optional output PNG path (otherwise written inside `out_dir` or a temp folder)
  mode        for `classical`: "passthrough" | "lanczos" (default) | "denoise"
  size        square output size for classical/resized output (default 512)
  w           fidelity weight in [0, 1] for CodeFormer (alias `fidelity`, default 0.5)
  weight      blending weight in [0, 1] for GFPGAN (default 0.5)
  out_dir     optional output directory supplied by the runtime

Result: `{path, evidence_class, evidence_mask, width, height, model, engine, device, seconds}`."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import uuid

import numpy as np
from PIL import Image, ImageFilter
from protocol import ParamError, serve

M: dict[str, object] = {}

CLASSICAL_MODES = ("passthrough", "lanczos", "denoise")
ALLOWED_PARAMS = frozenset(
    {
        "path",
        "out",
        "out_dir",
        "mode",
        "size",
        "w",
        "fidelity",
        "weight",
        "upscale",
        "aligned",
        "seed",
        # Oracle dataset item metadata fields ignored by blind restorers
        "kps",
        "box",
        "person_id",
        "scale",
        "taken_at",
        "references",
    }
)


def open_rgb(path: str) -> Image.Image:
    """Read an image upright as RGB, using `strata_python.images.open_upright` when installed."""
    try:
        from strata_python import images as sp_images

        return sp_images.open_upright(path).convert("RGB")
    except Exception:
        try:
            with Image.open(path) as im:
                return im.convert("RGB")
        except Exception as e:
            raise ParamError(f"could not read image {path}: {e}") from e


def restore_classical(img: Image.Image, *, mode: str = "lanczos", size: int = 512) -> Image.Image:
    """C0 classical baselines (`passthrough`, `lanczos`, `denoise`): no generative prior, honest `observed` pixels."""
    if mode not in CLASSICAL_MODES:
        raise ParamError(f"unknown classical mode {mode!r}; expected one of {CLASSICAL_MODES}")
    rgb = img.convert("RGB")
    if mode == "passthrough":
        return rgb
    resized = rgb if rgb.size == (size, size) else rgb.resize((size, size), Image.Resampling.LANCZOS)
    if mode == "lanczos":
        return resized.filter(ImageFilter.UnsharpMask(radius=1.5, percent=80, threshold=3))
    # mode == "denoise": gentle edge-preserving median blend + light unsharp
    med = resized.filter(ImageFilter.MedianFilter(size=3))
    blended = Image.blend(resized, med, alpha=0.5)
    return blended.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=4))


def _resolve_asset(models_dir: str, rel_or_abs: object, default_rel: str) -> str:
    raw = os.path.expanduser(str(rel_or_abs or default_rel))
    return raw if os.path.isabs(raw) else os.path.join(models_dir, raw)


def _load_codeformer(model: dict[str, object], models_dir: str) -> None:
    import torch

    opts = model.get("options") if isinstance(model.get("options"), dict) else {}
    repo = _resolve_asset(models_dir, opts.get("repo"), os.path.join("src", "codeformer"))
    ckpt = _resolve_asset(models_dir, opts.get("checkpoint"), os.path.join("face-restore", "codeformer.pth"))
    if not os.path.isdir(repo):
        raise RuntimeError(
            f"CodeFormer source not found at {repo} — run scripts/setup_worker_venv.sh face-restore-blind"
        )
    if not os.path.isfile(ckpt):
        raise RuntimeError(
            f"CodeFormer checkpoint not found at {ckpt} — run scripts/setup_worker_venv.sh face-restore-blind"
        )
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from basicsr.archs.codeformer_arch import CodeFormer  # type: ignore[import-not-found]

    device = str(opts.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = CodeFormer(
        dim_embd=512,
        codebook_size=1024,
        n_head=8,
        n_layers=9,
        connect_list=["32", "64", "128", "256"],
    )
    state = torch.load(ckpt, map_location="cpu")
    weights = state.get("params_ema", state.get("params", state)) if isinstance(state, dict) else state
    net.load_state_dict(weights, strict=True)
    net.eval().to(device)
    M.update(
        engine="codeformer",
        net=net,
        device=device,
        name=str(opts.get("model_name") or model.get("name") or "codeformer"),
    )


def _load_gfpgan(model: dict[str, object], models_dir: str) -> None:
    import torch

    opts = model.get("options") if isinstance(model.get("options"), dict) else {}
    ckpt = _resolve_asset(models_dir, opts.get("checkpoint"), os.path.join("face-restore", "GFPGANv1.4.pth"))
    if not os.path.isfile(ckpt):
        raise RuntimeError(
            f"GFPGAN checkpoint not found at {ckpt} — run scripts/setup_worker_venv.sh face-restore-blind"
        )
    from gfpgan import GFPGANer  # type: ignore[import-not-found]

    device = str(opts.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    restorer = GFPGANer(
        model_path=ckpt,
        upscale=1,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=torch.device(device),
    )
    M.update(
        engine="gfpgan",
        restorer=restorer,
        device=device,
        name=str(opts.get("model_name") or model.get("name") or "gfpgan-v14"),
    )


def load(model: dict[str, object], models_dir: str) -> None:
    opts = model.get("options") if isinstance(model.get("options"), dict) else {}
    engine = str(opts.get("engine") or "classical")
    if engine == "classical":
        M.update(
            engine="classical",
            device="cpu",
            name=str(opts.get("model_name") or model.get("name") or "face-restore-lanczos"),
        )
    elif engine == "codeformer":
        _load_codeformer(model, models_dir)
    elif engine == "gfpgan":
        _load_gfpgan(model, models_dir)
    else:
        raise RuntimeError(f"unknown face-restore engine: {engine!r}")


def _restore_codeformer(img: Image.Image, w: float) -> Image.Image:
    import torch

    net = M["net"]
    device = str(M["device"])
    resized = img.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)[None])).to(device)
    with torch.no_grad():
        out = net(tensor, w=w, adain=True)[0]  # type: ignore[operator]
    out_np = out.squeeze(0).float().cpu().clamp(-1.0, 1.0).numpy()
    out_np = ((out_np * 0.5 + 0.5) * 255.0).round().clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
    return Image.fromarray(out_np, mode="RGB")


def _restore_gfpgan(img: Image.Image, weight: float) -> Image.Image:
    restorer = M["restorer"]
    resized = img.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    bgr = np.ascontiguousarray(np.asarray(resized, dtype=np.uint8)[:, :, ::-1])
    _cropped, restored_faces, _restored_img = restorer.enhance(  # type: ignore[attr-defined]
        bgr, has_aligned=True, only_center_face=True, paste_back=False, weight=weight
    )
    if not restored_faces:
        raise RuntimeError("GFPGAN returned no restored face")
    rgb = np.ascontiguousarray(restored_faces[0][:, :, ::-1])
    return Image.fromarray(rgb, mode="RGB")


def _unit_float(val: object, name: str) -> float:
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError) as e:
        raise ParamError(f"{name} must be a number in [0, 1], got {val!r}") from e
    if not (0.0 <= f <= 1.0):
        raise ParamError(f"{name} must be in [0, 1], got {f}")
    return f


def _out_path(params: dict[str, object]) -> str:
    explicit = params.get("out")
    if isinstance(explicit, str) and explicit:
        parent = os.path.dirname(os.path.abspath(explicit))
        if parent:
            os.makedirs(parent, exist_ok=True)
        return os.path.abspath(explicit)
    out_dir = params.get("out_dir")
    folder = os.path.abspath(str(out_dir)) if isinstance(out_dir, str) and out_dir else tempfile.gettempdir()
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"face-restore-{uuid.uuid4().hex[:12]}.png")


def run(params: dict[str, object]) -> dict[str, object]:
    if not isinstance(params, dict):
        raise ParamError("params must be an object")
    unknown = sorted(set(params) - ALLOWED_PARAMS)
    if unknown:
        raise ParamError(f"unknown params {unknown}")
    path = params.get("path")
    if not isinstance(path, str) or not os.path.isfile(path):
        raise ParamError(f"no such image file: {path!r}")

    t0 = time.monotonic()
    img = open_rgb(path)
    engine = str(M.get("engine") or "classical")
    if engine == "classical":
        mode = str(params.get("mode") or "lanczos")
        size = int(params.get("size") or 512)  # type: ignore[arg-type]
        if size < 16 or size > 4096:
            raise ParamError(f"size must be in [16, 4096], got {size}")
        out_img = restore_classical(img, mode=mode, size=size)
        evidence_class = "observed"
    elif engine == "codeformer":
        w = _unit_float(params.get("w", params.get("fidelity", 0.5)), "w")
        out_img = _restore_codeformer(img, w=w)
        evidence_class = "synthesised"
    elif engine == "gfpgan":
        weight = _unit_float(params.get("weight", params.get("w", 0.5)), "weight")
        out_img = _restore_gfpgan(img, weight=weight)
        evidence_class = "synthesised"
    else:
        raise RuntimeError(f"unknown engine loaded: {engine!r}")

    out_file = _out_path(params)
    out_img.save(out_file, format="PNG")
    return {
        "path": out_file,
        "evidence_class": evidence_class,
        "evidence_mask": None,
        "width": out_img.size[0],
        "height": out_img.size[1],
        "model": M.get("name"),
        "engine": engine,
        "device": M.get("device"),
        "seconds": round(time.monotonic() - t0, 4),
    }


if __name__ == "__main__":
    serve(load, run)
