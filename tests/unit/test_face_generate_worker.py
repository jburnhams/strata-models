"""Unit tests for workers/face_generate.py (role `face-generate`) and the F18 `face_copy_paste` metric."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from stratamodels.evals import metrics as M_EVAL

WORKERS_DIR = str(Path(__file__).resolve().parents[2] / "src" / "stratamodels" / "workers")
if WORKERS_DIR not in sys.path:
    sys.path.insert(0, WORKERS_DIR)

import face_generate as fg  # noqa: E402
from protocol import ParamError  # noqa: E402


def _make_img(path: Path, size: tuple[int, int] = (256, 256), color: tuple[int, int, int] = (120, 140, 160)) -> str:
    Image.new("RGB", size, color).save(path, format="PNG")
    return str(path)


class _FakeFace:
    def __init__(self, emb: np.ndarray | None = None, kps: np.ndarray | None = None, bbox: np.ndarray | None = None):
        self.embedding = np.ones(512, dtype=np.float32) if emb is None else emb
        self.normed_embedding = self.embedding / (np.linalg.norm(self.embedding) + 1e-8)
        self.kps = fg._canonical_frontal_kps(256, 256) if kps is None else kps
        self.bbox = np.array([40.0, 40.0, 200.0, 220.0], dtype=np.float32) if bbox is None else bbox


class _FakeAnalyzer:
    def __init__(self, *, pad_only: bool = False, empty: bool = False):
        self.pad_only = pad_only
        self.empty = empty
        self.calls = 0

    def get(self, bgr: np.ndarray):
        self.calls += 1
        if self.empty:
            return []
        if self.pad_only and self.calls == 1:
            return []
        return [_FakeFace()]


def test_build_prompt_variants():
    p_age = fg._build_prompt(target_age=34.4, gender=None, use_age_prompt=True, trigger_word="img", custom_prompt=None)
    assert "34 year old person img" in p_age
    p_child = fg._build_prompt(target_age=8.2, gender=None, use_age_prompt=True, trigger_word=None, custom_prompt=None)
    assert "8 year old child" in p_child
    p_no_age = fg._build_prompt(
        target_age=34.0, gender="woman", use_age_prompt=False, trigger_word="img", custom_prompt=None
    )
    assert "a woman img" in p_no_age and "34" not in p_no_age
    p_custom = fg._build_prompt(
        target_age=20.0, gender=None, use_age_prompt=True, trigger_word="img", custom_prompt="portrait"
    )
    assert p_custom == "portrait, img"


def test_normalise_refs_and_errors(tmp_path: Path):
    img = _make_img(tmp_path / "a.png")
    refs = fg._normalise_refs([img, {"path": img, "age_years": 30}], max_refs=1)
    assert len(refs) == 1 and refs[0]["path"] == img
    with pytest.raises(ParamError):
        fg._normalise_refs([], 4)
    with pytest.raises(ParamError):
        fg._normalise_refs([123], 4)
    with pytest.raises(ParamError):
        fg._normalise_refs([str(tmp_path / "missing.png")], 4)


def test_largest_face_padded_retry_and_align(tmp_path: Path):
    im = Image.new("RGB", (256, 256), (100, 120, 140))
    a_pad = _FakeAnalyzer(pad_only=True)
    face = fg._largest_face(a_pad, im)
    assert face is not None and a_pad.calls == 2
    assert fg._largest_face(_FakeAnalyzer(empty=True), im) is None

    aligned = fg._align_crop_512(im, face.kps)
    assert aligned.size == (512, 512)
    fallback = fg._align_crop_512(im, None)
    assert fallback.size == (512, 512)

    with pytest.raises(ValueError, match="degenerate"):
        fg._estimate_similarity(np.zeros((5, 2)), fg.ARCFACE_DST_512)


def test_run_nearest_ref_and_param_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    img_near = _make_img(tmp_path / "near.png", color=(200, 100, 100))
    img_cross = _make_img(tmp_path / "cross.png", color=(100, 200, 100))
    fg.M.clear()
    monkeypatch.setattr(fg, "_load_face_analyzer", lambda *_a, **_kw: _FakeAnalyzer())
    fg.load({"name": "nearest-ref", "options": {"engine": "nearest-ref"}}, str(tmp_path))

    out_file = str(tmp_path / "out.png")
    res = fg.run(
        {
            "references": [img_near],
            "cross_age_references": [img_cross],
            "ref_mode": "cross_age",
            "target_age": 35.0,
            "out": out_file,
        }
    )
    assert res["path"] == out_file
    assert Path(res["portrait_path"]).is_file()
    assert res["evidence_class"] == "observed"
    assert res["references_used"] == [img_cross]
    assert res["detected_faces"] == 1

    with pytest.raises(ParamError):
        fg.run({"references": [img_near], "bogus": 1})
    with pytest.raises(ParamError):
        fg.run({"references": [img_near], "ref_mode": "bad"})
    with pytest.raises(ParamError):
        fg.run({"references": [img_near], "max_refs": 0})


def test_run_synthesised_engines_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    img = _make_img(tmp_path / "ref.png")
    fake_out = Image.new("RGB", (512, 512), (80, 90, 100))

    # Fake torch module minimal surface for unit test
    class _FakeGen:
        def manual_seed(self, _s: int):
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda a: SimpleNamespace(unsqueeze=lambda _d: a)  # type: ignore[attr-defined]
    fake_torch.stack = lambda xs, dim=0: xs  # type: ignore[attr-defined]
    fake_torch.Generator = lambda device="cpu": _FakeGen()  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False)  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # 1. ip-adapter-faceid
    fake_align = types.ModuleType("insightface.utils.face_align")
    fake_align.norm_crop = lambda bgr, landmark=None, image_size=224: np.zeros((224, 224, 3), dtype=np.uint8)  # type: ignore[attr-defined]
    fake_utils = types.ModuleType("insightface.utils")
    fake_utils.face_align = fake_align  # type: ignore[attr-defined]
    fake_if = types.ModuleType("insightface")
    fake_if.utils = fake_utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "insightface", fake_if)
    monkeypatch.setitem(sys.modules, "insightface.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "insightface.utils.face_align", fake_align)

    fg.M.clear()
    fg.M.update(
        engine="ip-adapter-faceid",
        name="ip-adapter-faceid-sd15",
        device="cpu",
        analyzer=_FakeAnalyzer(),
        ip_model=SimpleNamespace(generate=lambda **_kw: [fake_out]),
    )
    r_ip = fg.run({"references": [img], "target_age": 30.0, "out_dir": str(tmp_path)})
    assert r_ip["evidence_class"] == "synthesised" and r_ip["engine"] == "ip-adapter-faceid"

    # 2. photomaker-v2
    fg.M.clear()
    fg.M.update(
        engine="photomaker-v2",
        name="photomaker-v2",
        device="cpu",
        analyzer=_FakeAnalyzer(),
        pipe=lambda **_kw: SimpleNamespace(images=[fake_out]),
    )
    r_pm = fg.run({"references": [img], "target_age": 30.0, "out_dir": str(tmp_path)})
    assert "img" in r_pm["prompt"] and r_pm["engine"] == "photomaker-v2"

    # 3. instantid
    fg.M.clear()
    fg.M.update(
        engine="instantid",
        name="instantid-sdxl",
        device="cpu",
        analyzer=_FakeAnalyzer(),
        draw_kps=lambda canvas, _kps: canvas,
        pipe=lambda **_kw: SimpleNamespace(images=[fake_out]),
    )
    r_id = fg.run({"references": [img], "target_age": 30.0, "out_dir": str(tmp_path)})
    assert r_id["engine"] == "instantid"

    # 4. unknown engine raises
    with pytest.raises(RuntimeError, match="unknown face-generate engine"):
        fg.load({"name": "bad", "options": {"engine": "nonexistent"}}, str(tmp_path))


def test_face_copy_paste_metric():
    # Truth at angle 0, ref at 60 deg (pi/3)
    t = [1.0, 0.0]
    r = [math.cos(math.pi / 3), math.sin(math.pi / 3)]
    item = {"reference": {"truth_embedding": t, "ref_embeddings": [r], "cross_ref_embeddings": [[-1.0, 0.0]]}}

    # Pure copy of ref -> theta_gt = pi/3, theta_gr = 0, theta_tr = pi/3 => M_CP = +1.0
    m_copy = M_EVAL._face_copy_paste(item, {"judge_embedding": r}, None)
    assert m_copy == pytest.approx(1.0, abs=1e-6)

    # Exact truth -> theta_gt = 0, theta_gr = pi/3, theta_tr = pi/3 => M_CP = -1.0
    m_truth = M_EVAL._face_copy_paste(item, {"judge_embedding": t}, None)
    assert m_truth == pytest.approx(-1.0, abs=1e-6)

    # Equidistant (30 deg) -> M_CP = 0.0
    mid = [math.cos(math.pi / 6), math.sin(math.pi / 6)]
    m_mid = M_EVAL._face_copy_paste(item, {"judge_embedding": mid}, None)
    assert m_mid == pytest.approx(0.0, abs=1e-6)

    # Cross-age mode uses cross_ref_embeddings ([-1, 0])
    m_cross = M_EVAL._face_copy_paste(item, {"judge_embedding": t, "ref_mode": "cross_age"}, None)
    assert m_cross == pytest.approx(-1.0, abs=1e-6)

    # Missing/error returns None
    assert M_EVAL._face_copy_paste(item, {"judge_embedding": t}, "boom") is None
    assert M_EVAL._face_copy_paste({"reference": {}}, {"judge_embedding": t}, None) is None


def test_pose_kps_and_pose_metrics():
    name, yaw, phrase = fg._resolve_pose("left_30", None)
    assert name == "left_30" and yaw == -30.0 and "left" in phrase
    n2, y2, p2 = fg._resolve_pose(None, 45.0)
    assert n2 == "right_45" and y2 == 45.0 and "45 degrees to the right" in p2
    n3, y3, p3 = fg._resolve_pose("front", -30.0)
    assert n3 == "front" and y3 == -30.0 and "30 degrees to the left" in p3
    assert fg._resolve_pose(None, 0.0)[0] == "front"
    assert fg._resolve_pose("left_30", 0.0)[2] == fg.POSE_PRESETS["front"][1]
    with pytest.raises(ParamError):
        fg._resolve_pose("upside_down", None)

    k_front = fg._canonical_pose_kps(1024, 1024, yaw_deg=0.0)
    k_right = fg._canonical_pose_kps(1024, 1024, yaw_deg=30.0)
    k_left = fg._canonical_pose_kps(1024, 1024, yaw_deg=-30.0)
    # Nose shifts right for positive yaw and left for negative yaw relative to eye midpoint
    nose_shift_r = k_right[2, 0] - 0.5 * (k_right[0, 0] + k_right[1, 0])
    nose_shift_l = k_left[2, 0] - 0.5 * (k_left[0, 0] + k_left[1, 0])
    assert nose_shift_r > 10.0 and nose_shift_l < -10.0
    assert abs(k_front[2, 0] - 0.5 * (k_front[0, 0] + k_front[1, 0])) < 1e-3

    it = {"reference": {"target_yaw": 30.0}}
    assert M_EVAL._face_pose_yaw_mae(it, {"detected_yaw": 24.0}, None) == pytest.approx(6.0)
    assert M_EVAL._face_pose_within(15.0)(it, {"detected_yaw": 24.0}, None) is True
    assert M_EVAL._face_pose_within(15.0)(it, {"detected_yaw": -5.0}, None) is False
    assert M_EVAL._face_pose_within(15.0)(it, {}, "failed") is False


def test_load_all_engines_mocked_and_zero_scales(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Cover load() for ip-adapter-faceid, photomaker-v2 and instantid plus explicit zero scale preservation."""
    img = _make_img(tmp_path / "ref.png")
    fake_out = Image.new("RGB", (256, 256), (90, 90, 90))

    class _FakePipe:
        def __init__(self, **_kw):
            self.scheduler = SimpleNamespace(config={})
            self.id_encoder = SimpleNamespace(to=lambda *_a, **_kw: None)
            self.image_proj_model = SimpleNamespace(to=lambda *_a, **_kw: None)
            self.last_kwargs: dict = {}

        def load_lora_weights(self, *_a, **_kw): ...
        def fuse_lora(self): ...
        def load_photomaker_adapter(self, *_a, **_kw): ...
        def load_ip_adapter_instantid(self, *_a, **_kw): ...
        def enable_vae_slicing(self): ...
        def enable_model_cpu_offload(self): ...

        def __call__(self, **kw):
            self.last_kwargs = kw
            return SimpleNamespace(images=[fake_out])

    class _FakeGen:
        def manual_seed(self, _s: int):
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)  # type: ignore[attr-defined]
    fake_torch.float16 = "fp16"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    fake_torch.float32 = "fp32"  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda a: SimpleNamespace(unsqueeze=lambda _d: a)  # type: ignore[attr-defined]
    fake_torch.stack = lambda xs, dim=0: xs  # type: ignore[attr-defined]
    fake_torch.Generator = lambda device="cuda": _FakeGen()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.AutoencoderKL = SimpleNamespace(from_pretrained=lambda *_a, **_kw: object())  # type: ignore[attr-defined]
    fake_diffusers.DDIMScheduler = lambda **_kw: object()  # type: ignore[attr-defined]
    fake_diffusers.EulerDiscreteScheduler = SimpleNamespace(from_config=lambda _c: object())  # type: ignore[attr-defined]
    fake_diffusers.StableDiffusionPipeline = SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakePipe())  # type: ignore[attr-defined]
    fake_diffusers_models = types.ModuleType("diffusers.models")
    fake_diffusers_models.ControlNetModel = SimpleNamespace(from_pretrained=lambda *_a, **_kw: object())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.models", fake_diffusers_models)

    captured_ip_scale: list[float] = []

    class _FakeIPModel:
        def __init__(self, *_a, **_kw): ...
        def generate(self, **kw):
            captured_ip_scale.append(kw["scale"])
            return [fake_out]

    fake_ip_mod = types.ModuleType("ip_adapter.ip_adapter_faceid")
    fake_ip_mod.IPAdapterFaceIDPlus = _FakeIPModel  # type: ignore[attr-defined]
    fake_ip_pkg = types.ModuleType("ip_adapter")
    fake_ip_pkg.ip_adapter_faceid = fake_ip_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ip_adapter", fake_ip_pkg)
    monkeypatch.setitem(sys.modules, "ip_adapter.ip_adapter_faceid", fake_ip_mod)

    fake_pm_mod = types.ModuleType("photomaker")
    fake_pm_mod.PhotoMakerStableDiffusionXLPipeline = SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakePipe())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "photomaker", fake_pm_mod)

    inst_pipe = _FakePipe()
    fake_inst_mod = types.ModuleType("pipeline_stable_diffusion_xl_instantid")
    fake_inst_mod.StableDiffusionXLInstantIDPipeline = SimpleNamespace(from_pretrained=lambda *_a, **_kw: inst_pipe)  # type: ignore[attr-defined]
    fake_inst_mod.draw_kps = lambda canvas, _kps: canvas  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pipeline_stable_diffusion_xl_instantid", fake_inst_mod)

    fake_align = types.ModuleType("insightface.utils.face_align")
    fake_align.norm_crop = lambda bgr, landmark=None, image_size=224: np.zeros((224, 224, 3), dtype=np.uint8)  # type: ignore[attr-defined]
    fake_utils = types.ModuleType("insightface.utils")
    fake_utils.face_align = fake_align  # type: ignore[attr-defined]
    fake_if = types.ModuleType("insightface")
    fake_if.utils = fake_utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "insightface", fake_if)
    monkeypatch.setitem(sys.modules, "insightface.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "insightface.utils.face_align", fake_align)
    monkeypatch.setattr(fg, "_load_face_analyzer", lambda *_a, **_kw: _FakeAnalyzer())

    # 1. ip-adapter-faceid load + explicit scale=0.0
    lora_file = tmp_path / "lora.safetensors"
    lora_file.write_bytes(b"x")
    fg.M.clear()
    fg.load({"name": "ip", "options": {"engine": "ip-adapter-faceid", "lora_ckpt": str(lora_file)}}, str(tmp_path))
    fg.run({"references": [img], "ip_adapter_scale": 0.0, "out_dir": str(tmp_path)})
    assert captured_ip_scale == [0.0]

    # 2. photomaker-v2 load + empty-face error path
    fg.M.clear()
    fg.load({"name": "pm", "options": {"engine": "photomaker-v2"}}, str(tmp_path))
    fg.run({"references": [img], "out_dir": str(tmp_path)})
    fg.M["analyzer"] = _FakeAnalyzer(empty=True)
    with pytest.raises(RuntimeError, match="no face detected"):
        fg.run({"references": [img], "out_dir": str(tmp_path)})

    # 3. instantid load + explicit controlnet_scale=0.0 & ip_adapter_scale=0.0
    fg.M.clear()
    fg.load({"name": "inst", "options": {"engine": "instantid"}}, str(tmp_path))
    fg.run({"references": [img], "controlnet_scale": 0.0, "ip_adapter_scale": 0.0, "out_dir": str(tmp_path)})
    assert inst_pipe.last_kwargs["controlnet_conditioning_scale"] == 0.0
    assert inst_pipe.last_kwargs["ip_adapter_scale"] == 0.0


def test_ref_sets_and_weighted_instantid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """ref_sets selects strategy pools, use_ref_weights weights InstantID embeddings, and metrics resolve by path."""
    img_a = _make_img(tmp_path / "a.png")
    img_b = _make_img(tmp_path / "b.png")
    fake_out = Image.new("RGB", (256, 256), (90, 90, 90))

    class _PerImgAnalyzer:
        def __init__(self):
            self.calls = 0

        def get(self, _bgr):
            self.calls += 1
            # First call returns [1, 0, ...], second returns [0, 1, ...], third (output portrait) returns [1, 0, ...]
            e = np.zeros(512, dtype=np.float32)
            e[0 if self.calls != 2 else 1] = 10.0
            return [
                SimpleNamespace(
                    bbox=np.array([10.0, 10.0, 200.0, 200.0], dtype=np.float32),
                    kps=np.array([[70, 90], [140, 90], [105, 130], [80, 165], [130, 165]], dtype=np.float32),
                    embedding=e,
                    normed_embedding=e / 10.0,
                    pose=np.array([0.0, 0.0, 0.0], dtype=np.float32),
                )
            ]

    captured: list[np.ndarray] = []

    class _Pipe:
        def __call__(self, **kw):
            captured.append(np.asarray(kw["image_embeds"], dtype=np.float32))
            return SimpleNamespace(images=[fake_out])

    fake_torch = types.ModuleType("torch")
    fake_torch.Generator = lambda device="cpu": SimpleNamespace(manual_seed=lambda _s: None)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    fg.M.clear()
    fg.M.update(
        engine="instantid",
        name="instantid-sdxl",
        device="cpu",
        analyzer=_PerImgAnalyzer(),
        draw_kps=lambda canvas, _kps: canvas,
        pipe=_Pipe(),
    )
    res = fg.run(
        {
            "references": [img_a],
            "ref_sets": {
                "d17": [{"path": img_a, "weight": 0.9}, {"path": img_b, "weight": 0.1}],
            },
            "ref_mode": "d17",
            "max_refs": 2,
            "use_ref_weights": True,
            "out_dir": str(tmp_path),
        }
    )
    assert res["references_used"] == [img_a, img_b]
    # Weighted mean should be heavily tilted toward dim 0 (0.9 vs 0.1)
    assert captured[0][0] > captured[0][1] * 5.0

    # Metrics resolve ref_embeddings_by_path using output["references_used"]
    item = {
        "reference": {
            "truth_embedding": [1.0, 0.0],
            "ref_embeddings": [[0.0, 1.0]],
            "ref_embeddings_by_path": {img_a: [1.0, 0.0], img_b: [0.0, 1.0]},
        }
    }
    assert M_EVAL._resolve_face_ref_embeddings(item["reference"], {"references_used": [img_b]}) == [[0.0, 1.0]]
    assert M_EVAL._resolve_face_ref_embeddings(item["reference"], {"references_used": [img_a]}) == [[1.0, 0.0]]
