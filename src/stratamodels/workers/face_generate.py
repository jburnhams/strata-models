"""Identity-conditioned target-age portrait generation (role `face-generate`) as a venv-worker.

Benchmarks and serves 12 GB-friendly C8 identity generators (`visual-research/design/faces/system.md` D20, D23, D25;
`experiments.md` F18):

Engines (`options.engine`):
  nearest-ref        CPU D23 baseline: copies the nearest-age conditioning reference without synthesis.
  ip-adapter-faceid  SD 1.5 Realistic Vision v4 + IP-Adapter FaceID Plus v2 (multi-ref mean buffalo_l embedding).
  photomaker-v2      SDXL RealVisXL v4 + PhotoMaker v2 (native stacked multi-reference up to 4 refs, CPU offload).
  instantid          SDXL RealVisXL v4 + InstantID ControlNet + IP-Adapter (mean antelopev2 embedding + canonical
                     frontal 5-point keypoints so pose is not copied from the reference, CPU offload).

Params:
  references            non-empty list of image paths or `{path, age_years?, taken_at?, ...}` (near-age pool)
  cross_age_references  optional list of cross-age references (used when `ref_mode="cross_age"`)
  ref_mode              "near_age" (default) or "cross_age"
  max_refs              cap on references used (default 4)
  target_age            optional target chronological age in years
  gender                optional subject noun ("person", "man", "woman", "boy", "girl", "child")
  use_age_prompt        include `target_age` in the portrait prompt (default True)
  prompt                optional custom prompt override
  negative_prompt       optional negative prompt override
  steps                 diffusion steps (default 25)
  guidance_scale        CFG scale (default 5.0 for SDXL, 6.0 for SD 1.5)
  seed                  random seed (default 42)
  width, height         output portrait size (default 512 for SD 1.5, 1024 for SDXL)
  out, out_dir          optional output path / directory

Result:
  `{path, portrait_path, evidence_class, references_used, ref_mode, prompt, target_age, detected_faces, box, kps,
    width, height, model, engine, device, seconds}`
  `path` is the 5-point ArcFace-aligned 512x512 face crop (for untouched `face-judge` scoring and `ref-ldm` input);
  `portrait_path` is the full uncropped generated portrait.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import uuid
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from protocol import ParamError, serve

M: dict[str, Any] = {}

ALIGN_SIZE = 512
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
ARCFACE_DST_512 = ARCFACE_DST_112 * (ALIGN_SIZE / 112.0)

DEFAULT_NEGATIVE = (
    "(lowres, low quality, worst quality:1.2), blurry, illustration, 3d render, cartoon, anime, painting, "
    "sketch, watermark, getty, gettyimages, stock photo, editorial credit, text, logo, signature, caption, "
    "border, frame, deformed, mutated, cross-eyed, asymmetric eyes, disfigured, extra fingers"
)

ALLOWED_PARAMS = frozenset(
    {
        "references",
        "cross_age_references",
        "ref_sets",
        "ref_mode",
        "max_refs",
        "use_ref_weights",
        "target_age",
        "target_yaw",
        "pose",
        "gender",
        "use_age_prompt",
        "prompt",
        "negative_prompt",
        "steps",
        "guidance_scale",
        "seed",
        "width",
        "height",
        "start_merge_step",
        "ip_adapter_scale",
        "controlnet_scale",
        "control_guidance_end",
        "out",
        "out_dir",
        # Dataset metadata pass-through
        "person_id",
        "age_band",
        "kps",
        "box",
        "taken_at",
    }
)

POSE_PRESETS: dict[str, tuple[float, str]] = {
    "front": (0.0, "front-facing, looking directly at camera"),
    "left_30": (-30.0, "three-quarter view portrait, head turned 30 degrees to the left"),
    "right_30": (30.0, "three-quarter view portrait, head turned 30 degrees to the right"),
    "left_45": (-45.0, "side three-quarter view portrait, head turned 45 degrees to the left"),
    "right_45": (45.0, "side three-quarter view portrait, head turned 45 degrees to the right"),
}


def _resolve_asset(models_dir: str, rel_or_abs: object, default_rel: str) -> str:
    raw = os.path.expanduser(str(rel_or_abs or default_rel))
    return raw if os.path.isabs(raw) else os.path.join(models_dir, raw)


def _open_rgb(path: str) -> Image.Image:
    try:
        from strata_python import images as _sp_images  # type: ignore[import-not-found]

        return _sp_images.open_upright(path).convert("RGB")
    except ImportError:
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")


def _estimate_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_d = src - src_mean
    dst_d = dst - dst_mean
    var = float(np.sum(src_d**2) / src.shape[0])
    if var < 1e-12:
        raise ValueError("degenerate landmarks")
    cov = (dst_d.T @ src_d) / src.shape[0]
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1] = -1.0
    rot = u @ np.diag(d) @ vt
    scale = float(np.sum(s * d) / var)
    t = dst_mean - scale * (rot @ src_mean)
    mat = np.zeros((2, 3), dtype=np.float32)
    mat[:, :2] = (scale * rot).astype(np.float32)
    mat[:, 2] = t.astype(np.float32)
    return mat


def _align_crop_512(rgb: Image.Image, kps: np.ndarray | None) -> Image.Image:
    import cv2

    arr = np.asarray(rgb, dtype=np.uint8)
    if kps is not None and len(kps) == 5:
        mat = _estimate_similarity(kps, ARCFACE_DST_512)
        warped = cv2.warpAffine(
            arr, mat, (ALIGN_SIZE, ALIGN_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return Image.fromarray(warped)
    return ImageOps.fit(rgb, (ALIGN_SIZE, ALIGN_SIZE), method=Image.Resampling.LANCZOS)


def _canonical_pose_kps(width: int, height: int, yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """3D-projected 5-point landmarks in (width, height) for a target yaw/pitch angle so InstantID synthesises
    controlled multi-angle portraits (front, +/-30 deg, +/-45 deg) without copying a reference's pose.
    Sign convention matches InsightFace `face.pose[1]`: yaw > 0 turns the nose toward image-right."""
    cx, cy = width * 0.5, height * 0.48
    face_s = min(width, height) * 0.30
    # Canonical 3D 5-point head (unit face scale, +x right, +y down, +z toward camera)
    pts3d = np.array(
        [
            [-0.34, -0.14, 0.25],  # left eye
            [0.34, -0.14, 0.25],  # right eye
            [0.00, 0.14, 0.58],  # nose tip (protrudes forward in +z)
            [-0.28, 0.44, 0.32],  # left mouth corner
            [0.28, 0.44, 0.32],  # right mouth corner
        ],
        dtype=np.float64,
    )
    ry = np.deg2rad(float(yaw_deg))
    rx = np.deg2rad(float(pitch_deg))
    cy_r, sy_r = np.cos(ry), np.sin(ry)
    cx_r, sx_r = np.cos(rx), np.sin(rx)
    rot_y = np.array([[cy_r, 0.0, sy_r], [0.0, 1.0, 0.0], [-sy_r, 0.0, cy_r]])
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx_r, -sx_r], [0.0, sx_r, cx_r]])
    rotated = (pts3d @ rot_x.T) @ rot_y.T
    # Recenter horizontally on eye-nose centroid so the turned head stays cleanly framed
    rotated[:, 0] -= rotated[:, 0].mean() * 0.35
    out = np.zeros((5, 2), dtype=np.float32)
    out[:, 0] = cx + rotated[:, 0] * face_s
    out[:, 1] = cy + rotated[:, 1] * face_s
    return out


def _canonical_frontal_kps(width: int, height: int) -> np.ndarray:
    return _canonical_pose_kps(width, height, yaw_deg=0.0, pitch_deg=0.0)


def _resolve_pose(pose: str | None, target_yaw: float | None) -> tuple[str, float, str]:
    if pose is None and target_yaw is not None:
        yaw = float(target_yaw)
        if abs(yaw) < 5.0:
            return "front", yaw, POSE_PRESETS["front"][1]
        side = "right" if yaw > 0 else "left"
        deg = int(round(abs(yaw)))
        return f"{side}_{deg}", yaw, f"three-quarter view portrait, head turned {deg} degrees to the {side}"
    name = (pose or "front").strip().lower()
    if name not in POSE_PRESETS:
        raise ParamError(f"pose must be one of {sorted(POSE_PRESETS)}, got {pose!r}")
    preset_yaw, phrase = POSE_PRESETS[name]
    if target_yaw is not None:
        yaw = float(target_yaw)
        if abs(yaw - preset_yaw) >= 5.0:
            if abs(yaw) < 5.0:
                phrase = POSE_PRESETS["front"][1]
            else:
                side = "right" if yaw > 0 else "left"
                phrase = f"three-quarter view portrait, head turned {int(round(abs(yaw)))} degrees to the {side}"
    else:
        yaw = preset_yaw
    return name, yaw, phrase


def _build_prompt(
    *,
    target_age: float | None,
    gender: str | None,
    use_age_prompt: bool,
    trigger_word: str | None,
    custom_prompt: str | None,
    pose_phrase: str = "front-facing, looking directly at camera",
) -> str:
    if custom_prompt:
        text = str(custom_prompt).strip()
        if trigger_word and trigger_word not in text.split():
            text = f"{text}, {trigger_word}"
        return text
    noun = (gender or "").strip().lower()
    if not noun or noun not in {"man", "woman", "boy", "girl", "child", "person"}:
        noun = ("child" if target_age < 13 else "person") if use_age_prompt and target_age is not None else "person"
    if use_age_prompt and target_age is not None:
        age_int = max(1, int(round(float(target_age))))
        subject = f"a {age_int} year old {noun}"
    else:
        subject = f"a {noun}"
    if trigger_word:
        subject = f"{subject} {trigger_word}"
    return (
        f"natural candid photograph of {subject}, {pose_phrase}, "
        f"relaxed natural expression, soft daylight, plain neutral wall background, natural skin texture, sharp focus, 85mm lens"
    )


def _normalise_refs(raw: object, max_refs: int) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ParamError("references must be a non-empty list")
    out: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            p = item
            meta: dict[str, Any] = {"path": p}
        elif isinstance(item, dict) and isinstance(item.get("path"), str):
            p = item["path"]
            meta = dict(item)
        else:
            raise ParamError("each reference must be a path string or {path, ...}")
        if not os.path.isfile(p):
            raise ParamError(f"reference image not found: {p!r}")
        out.append(meta)
        if len(out) >= max_refs:
            break
    if not out:
        raise ParamError("no valid reference images")
    return out


def _make_out_paths(params: dict[str, Any]) -> tuple[str, str]:
    out = params.get("out")
    if isinstance(out, str) and out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        stem, ext = os.path.splitext(out)
        return out, f"{stem}-portrait{ext or '.png'}"
    out_dir = params.get("out_dir")
    folder = str(out_dir) if isinstance(out_dir, str) and out_dir else tempfile.gettempdir()
    os.makedirs(folder, exist_ok=True)
    tag = uuid.uuid4().hex[:12]
    return (
        os.path.join(folder, f"face-generate-{tag}.png"),
        os.path.join(folder, f"face-generate-{tag}-portrait.png"),
    )


def _load_face_analyzer(models_dir: str, pack: str = "buffalo_l") -> Any:
    from insightface.app import FaceAnalysis

    root = os.path.join(models_dir, "insightface")
    app = FaceAnalysis(name=pack, root=root, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def _pick_face(faces: list[Any], width: int, height: int) -> Any:
    """Pick the face closest to the crop centre (where head crops centre the target subject) so a second person
    leaning into a 2.6x head crop cannot hijack the identity embedding."""
    if len(faces) == 1:
        return faces[0]
    tx, ty = width * 0.5, height * 0.52

    def _dist2(f: Any) -> float:
        cx = 0.5 * (float(f.bbox[0]) + float(f.bbox[2]))
        cy = 0.5 * (float(f.bbox[1]) + float(f.bbox[3]))
        return (cx - tx) ** 2 + (cy - ty) ** 2

    return min(faces, key=_dist2)


def _largest_face(analyzer: Any, rgb: Image.Image) -> Any | None:
    bgr = np.asarray(rgb, dtype=np.uint8)[:, :, ::-1].copy()
    w, h = rgb.size
    faces = analyzer.get(bgr)
    if not faces:
        # Close-up headshots can fill >65% of the frame and miss SCRFD anchors; retry with a 25% border pad.
        pad = max(64, int(round(max(rgb.size) * 0.25)))
        padded = ImageOps.expand(rgb, border=pad, fill=(128, 128, 128))
        pfaces = analyzer.get(np.asarray(padded, dtype=np.uint8)[:, :, ::-1].copy())
        if not pfaces:
            return None
        best = _pick_face(pfaces, w + 2 * pad, h + 2 * pad)
        best.bbox = best.bbox - np.array([pad, pad, pad, pad], dtype=best.bbox.dtype)
        if getattr(best, "kps", None) is not None:
            best.kps = best.kps - np.array([pad, pad], dtype=best.kps.dtype)
        return best
    return _pick_face(faces, w, h)


def load(model: dict[str, Any], models_dir: str) -> None:
    opts = model.get("options") if isinstance(model.get("options"), dict) else {}
    engine = str(opts.get("engine") or "photomaker-v2")
    name = str(model.get("name") or engine)

    os.environ.setdefault("HF_HOME", os.path.join(models_dir, "hf"))

    if engine == "nearest-ref":
        analyzer = _load_face_analyzer(models_dir, "buffalo_l")
        M.update(engine=engine, name=name, device="cpu", analyzer=analyzer)
        return

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    sdxl_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else dtype

    if engine == "ip-adapter-faceid":
        from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline

        repo = _resolve_asset(models_dir, opts.get("repo"), os.path.join("src", "ip-adapter"))
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from ip_adapter.ip_adapter_faceid import IPAdapterFaceIDPlus  # type: ignore[import-not-found]

        ip_ckpt = _resolve_asset(
            models_dir, opts.get("ip_ckpt"), os.path.join("face-generate", "ip-adapter-faceid-plusv2_sd15.bin")
        )
        lora_ckpt = _resolve_asset(
            models_dir,
            opts.get("lora_ckpt"),
            os.path.join("face-generate", "ip-adapter-faceid-plusv2_sd15_lora.safetensors"),
        )
        base_model = str(opts.get("base_model") or "SG161222/Realistic_Vision_V4.0_noVAE")
        vae_model = str(opts.get("vae_model") or "stabilityai/sd-vae-ft-mse")
        image_encoder = str(opts.get("image_encoder") or "laion/CLIP-ViT-H-14-laion2B-s32B-b79K")

        vae = AutoencoderKL.from_pretrained(vae_model, torch_dtype=dtype)
        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )
        pipe = StableDiffusionPipeline.from_pretrained(
            base_model,
            torch_dtype=dtype,
            scheduler=scheduler,
            vae=vae,
            feature_extractor=None,
            safety_checker=None,
        )
        if os.path.isfile(lora_ckpt):
            pipe.load_lora_weights(os.path.dirname(lora_ckpt), weight_name=os.path.basename(lora_ckpt))
            pipe.fuse_lora()
        ip_model = IPAdapterFaceIDPlus(pipe, image_encoder, ip_ckpt, device, torch_dtype=dtype)
        analyzer = _load_face_analyzer(models_dir, "buffalo_l")
        M.update(engine=engine, name=name, device=device, ip_model=ip_model, analyzer=analyzer)
        return

    if engine == "photomaker-v2":
        from diffusers import EulerDiscreteScheduler

        repo = _resolve_asset(models_dir, opts.get("repo"), os.path.join("src", "photomaker"))
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from photomaker import PhotoMakerStableDiffusionXLPipeline  # type: ignore[import-not-found]

        pm_ckpt = _resolve_asset(models_dir, opts.get("pm_ckpt"), os.path.join("face-generate", "photomaker-v2.bin"))
        base_model = str(opts.get("base_model") or "SG161222/RealVisXL_V4.0")
        pipe = PhotoMakerStableDiffusionXLPipeline.from_pretrained(
            base_model, torch_dtype=sdxl_dtype, use_safetensors=True
        )
        pipe.load_photomaker_adapter(
            os.path.dirname(pm_ckpt),
            subfolder="",
            weight_name=os.path.basename(pm_ckpt),
            trigger_word="img",
        )
        pipe.fuse_lora()
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        pipe.enable_vae_slicing()
        if device == "cuda":
            pipe.enable_model_cpu_offload()
            pipe.id_encoder.to(device, dtype=sdxl_dtype)
        analyzer = _load_face_analyzer(models_dir, "buffalo_l")
        M.update(engine=engine, name=name, device=device, pipe=pipe, analyzer=analyzer)
        return

    if engine == "instantid":
        from diffusers.models import ControlNetModel

        repo = _resolve_asset(models_dir, opts.get("repo"), os.path.join("src", "instantid"))
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from pipeline_stable_diffusion_xl_instantid import (  # type: ignore[import-not-found]
            StableDiffusionXLInstantIDPipeline,
            draw_kps,
        )

        ip_ckpt = _resolve_asset(
            models_dir, opts.get("ip_ckpt"), os.path.join("face-generate", "instantid-ip-adapter.bin")
        )
        base_model = str(opts.get("base_model") or "SG161222/RealVisXL_V4.0")
        cn_repo = str(opts.get("controlnet_repo") or "InstantX/InstantID")
        cn_sub = str(opts.get("controlnet_subfolder") or "ControlNetModel")

        controlnet = ControlNetModel.from_pretrained(cn_repo, subfolder=cn_sub, torch_dtype=sdxl_dtype)
        pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(
            base_model,
            controlnet=controlnet,
            torch_dtype=sdxl_dtype,
            use_safetensors=True,
        )
        pipe.load_ip_adapter_instantid(ip_ckpt)
        pipe.enable_vae_slicing()
        if device == "cuda":
            pipe.enable_model_cpu_offload()
            if hasattr(pipe, "image_proj_model"):
                pipe.image_proj_model.to(device, dtype=sdxl_dtype)
        analyzer = _load_face_analyzer(models_dir, "antelopev2")
        M.update(engine=engine, name=name, device=device, pipe=pipe, draw_kps=draw_kps, analyzer=analyzer)
        return

    raise RuntimeError(f"unknown face-generate engine: {engine!r}")


def _extract_embeddings(analyzer: Any, imgs: list[Image.Image]) -> tuple[list[np.ndarray], list[Image.Image]]:
    embs: list[np.ndarray] = []
    valid_imgs: list[Image.Image] = []
    for im in imgs:
        face = _largest_face(analyzer, im)
        if face is not None and getattr(face, "embedding", None) is not None:
            embs.append(np.asarray(face.embedding, dtype=np.float32))
            valid_imgs.append(im)
    return embs, valid_imgs


def _run_nearest_ref(ref_imgs: list[Image.Image]) -> Image.Image:
    return ref_imgs[0]


def _run_ip_adapter(
    ref_imgs: list[Image.Image],
    prompt: str,
    neg_prompt: str,
    *,
    steps: int,
    guidance_scale: float,
    seed: int,
    width: int,
    height: int,
    scale: float,
) -> Image.Image:
    import torch
    from insightface.utils import face_align

    analyzer = M["analyzer"]
    embs: list[np.ndarray] = []
    aligned_primary: Image.Image | None = None
    for im in ref_imgs:
        bgr = np.asarray(im, dtype=np.uint8)[:, :, ::-1].copy()
        faces = analyzer.get(bgr)
        if not faces:
            continue
        face = _pick_face(faces, im.size[0], im.size[1])
        embs.append(np.asarray(face.normed_embedding, dtype=np.float32))
        if aligned_primary is None:
            aligned_bgr = face_align.norm_crop(bgr, landmark=face.kps, image_size=224)
            aligned_primary = Image.fromarray(aligned_bgr[:, :, ::-1])
    if not embs or aligned_primary is None:
        raise RuntimeError("no face detected in any conditioning reference")
    mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
    mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
    faceid_embeds = torch.from_numpy(mean_emb).unsqueeze(0)
    images = M["ip_model"].generate(
        prompt=prompt,
        negative_prompt=neg_prompt,
        face_image=aligned_primary,
        faceid_embeds=faceid_embeds,
        shortcut=True,
        s_scale=1.0,
        scale=scale,
        num_samples=1,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
    )
    return images[0]


def _run_photomaker(
    ref_imgs: list[Image.Image],
    prompt: str,
    neg_prompt: str,
    *,
    steps: int,
    guidance_scale: float,
    seed: int,
    width: int,
    height: int,
    start_merge_step: int,
) -> Image.Image:
    import torch

    embs, valid_imgs = _extract_embeddings(M["analyzer"], ref_imgs)
    if not embs:
        raise RuntimeError("no face detected in any conditioning reference")
    id_embeds = torch.stack([torch.from_numpy(e) for e in embs], dim=0)
    gen = torch.Generator(device=M["device"]).manual_seed(seed)
    out = M["pipe"](
        prompt=prompt,
        negative_prompt=neg_prompt,
        input_id_images=valid_imgs,
        id_embeds=id_embeds,
        num_images_per_prompt=1,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        start_merge_step=start_merge_step,
        width=width,
        height=height,
        generator=gen,
    ).images[0]
    return out


def _run_instantid(
    ref_imgs: list[Image.Image],
    prompt: str,
    neg_prompt: str,
    *,
    steps: int,
    guidance_scale: float,
    seed: int,
    width: int,
    height: int,
    ip_scale: float,
    cn_scale: float,
    target_yaw: float = 0.0,
    ref_weights: list[float] | None = None,
    control_guidance_end: float = 1.0,
) -> Image.Image:
    import torch

    embs: list[np.ndarray] = []
    weights: list[float] = []
    for idx, im in enumerate(ref_imgs):
        face = _largest_face(M["analyzer"], im)
        if face is not None and getattr(face, "embedding", None) is not None:
            embs.append(np.asarray(face.embedding, dtype=np.float32))
            w_val = float(ref_weights[idx]) if ref_weights is not None and idx < len(ref_weights) else 1.0
            weights.append(max(w_val, 1e-6))
    if not embs:
        raise RuntimeError("no face detected in any conditioning reference")
    if ref_weights is not None:
        w = np.asarray(weights, dtype=np.float32)
        w = w / float(w.sum())
        mean_emb = np.sum(np.stack(embs, axis=0) * w[:, None], axis=0)
        mean_norm = float(sum(float(wi) * float(np.linalg.norm(e)) for wi, e in zip(w, embs)))
    else:
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
        # InstantID expects unnormalised / L2-scaled InsightFace embeddings; preserve mean norm
        mean_norm = float(np.mean([np.linalg.norm(e) for e in embs]))
    mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8) * mean_norm

    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    face_kps = M["draw_kps"](canvas, _canonical_pose_kps(width, height, yaw_deg=target_yaw))
    gen = torch.Generator(device=M["device"]).manual_seed(seed)
    out = M["pipe"](
        prompt=prompt,
        negative_prompt=neg_prompt,
        image_embeds=mean_emb,
        image=face_kps,
        controlnet_conditioning_scale=cn_scale,
        control_guidance_end=control_guidance_end,
        ip_adapter_scale=ip_scale,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=gen,
    ).images[0]
    return out


def run(params: dict[str, Any]) -> dict[str, Any]:
    unknown = set(params) - ALLOWED_PARAMS
    if unknown:
        raise ParamError(f"unknown parameters: {sorted(unknown)}")

    ref_mode = str(params.get("ref_mode") or "near_age")
    ref_sets = params.get("ref_sets") if isinstance(params.get("ref_sets"), dict) else None
    valid_modes = {"near_age", "cross_age"} | (set(ref_sets) if ref_sets else set())
    if ref_mode not in valid_modes:
        raise ParamError(f"ref_mode must be one of {sorted(valid_modes)}, got {ref_mode!r}")
    max_refs = int(params["max_refs"] if params.get("max_refs") is not None else 4)
    if max_refs < 1:
        raise ParamError("max_refs must be >= 1")

    if ref_sets and ref_mode in ref_sets:
        raw_refs = ref_sets[ref_mode]
    elif ref_mode == "cross_age" and params.get("cross_age_references"):
        raw_refs = params.get("cross_age_references")
    else:
        raw_refs = params.get("references")
    refs = _normalise_refs(raw_refs, max_refs)
    ref_imgs = [_open_rgb(r["path"]) for r in refs]
    use_ref_weights = bool(params.get("use_ref_weights", False))
    ref_weights = [float(r.get("weight", 1.0)) for r in refs] if use_ref_weights else None

    target_age = float(params["target_age"]) if params.get("target_age") is not None else None
    pose_name, target_yaw, pose_phrase = _resolve_pose(
        str(params["pose"]) if params.get("pose") is not None else None,
        float(params["target_yaw"]) if params.get("target_yaw") is not None else None,
    )
    gender = str(params["gender"]) if params.get("gender") else None
    use_age_prompt = bool(params.get("use_age_prompt", True))
    engine = M["engine"]
    trigger = "img" if engine == "photomaker-v2" else None
    prompt = _build_prompt(
        target_age=target_age,
        gender=gender,
        use_age_prompt=use_age_prompt,
        trigger_word=trigger,
        custom_prompt=params.get("prompt"),
        pose_phrase=pose_phrase,
    )
    neg_prompt = str(params.get("negative_prompt") or DEFAULT_NEGATIVE)
    steps = int(params.get("steps") or (25 if engine != "ip-adapter-faceid" else 30))
    seed = int(params.get("seed") if params.get("seed") is not None else 42)
    if engine in {"nearest-ref", "ip-adapter-faceid"}:
        default_w, default_h = 512, 512
    elif engine == "instantid":
        # Portrait 7:9 aspect ratio (896x1152, same pixel budget as 1024^2) frames head+shoulders cleanly and avoids
        # SDXL 1024x1024 square stock-photo Getty watermark priors baked into InstantID.
        default_w, default_h = 896, 1152
    else:
        default_w, default_h = 1024, 1024
    width = int(params.get("width") or default_w)
    height = int(params.get("height") or default_h)
    guidance = float(
        params.get("guidance_scale")
        if params.get("guidance_scale") is not None
        else (6.0 if engine == "ip-adapter-faceid" else 5.0)
    )

    t0 = time.perf_counter()
    if engine == "nearest-ref":
        portrait = _run_nearest_ref(ref_imgs)
    elif engine == "ip-adapter-faceid":
        portrait = _run_ip_adapter(
            ref_imgs,
            prompt,
            neg_prompt,
            steps=steps,
            guidance_scale=guidance,
            seed=seed,
            width=width,
            height=height,
            scale=float(params["ip_adapter_scale"] if params.get("ip_adapter_scale") is not None else 0.8),
        )
    elif engine == "photomaker-v2":
        portrait = _run_photomaker(
            ref_imgs,
            prompt,
            neg_prompt,
            steps=steps,
            guidance_scale=guidance,
            seed=seed,
            width=width,
            height=height,
            start_merge_step=int(
                params["start_merge_step"]
                if params.get("start_merge_step") is not None
                else max(2, int(round(steps * 0.2)))
            ),
        )
    elif engine == "instantid":
        portrait = _run_instantid(
            ref_imgs,
            prompt,
            neg_prompt,
            steps=steps,
            guidance_scale=guidance,
            seed=seed,
            width=width,
            height=height,
            ip_scale=float(params["ip_adapter_scale"] if params.get("ip_adapter_scale") is not None else 0.8),
            cn_scale=float(params["controlnet_scale"] if params.get("controlnet_scale") is not None else 0.6),
            target_yaw=target_yaw,
            ref_weights=ref_weights,
            control_guidance_end=float(
                params["control_guidance_end"] if params.get("control_guidance_end") is not None else 1.0
            ),
        )
    else:
        raise RuntimeError(f"unknown engine: {engine!r}")
    elapsed = round(time.perf_counter() - t0, 3)

    # Detect generated face and save exact 5-point ArcFace-aligned 512x512 crop at `path`
    face = _largest_face(M["analyzer"], portrait)
    kps = face.kps.tolist() if face is not None and getattr(face, "kps", None) is not None else None
    box = (
        [float(v) for v in face.bbox.tolist()] if face is not None and getattr(face, "bbox", None) is not None else None
    )
    raw_pose = getattr(face, "pose", None) if face is not None else None
    pose_deg = [round(float(v), 2) for v in raw_pose.tolist()] if raw_pose is not None and len(raw_pose) >= 3 else None
    detected_yaw = pose_deg[1] if pose_deg is not None else None
    aligned = _align_crop_512(portrait, face.kps if face is not None else None)

    out_path, portrait_path = _make_out_paths(params)
    aligned.save(out_path, format="PNG")
    portrait.save(portrait_path, format="PNG")

    return {
        "path": out_path,
        "portrait_path": portrait_path,
        "evidence_class": "observed" if engine == "nearest-ref" else "synthesised",
        "references_used": [r["path"] for r in refs],
        "ref_mode": ref_mode,
        "pose": pose_name,
        "target_yaw": target_yaw,
        "detected_pose": pose_deg,
        "detected_yaw": detected_yaw,
        "prompt": prompt,
        "target_age": target_age,
        "detected_faces": 1 if face is not None else 0,
        "box": box,
        "kps": kps,
        "width": portrait.width,
        "height": portrait.height,
        "model": M["name"],
        "engine": engine,
        "device": M["device"],
        "seconds": elapsed,
    }


if __name__ == "__main__":
    serve(load, run)
