"""Unit tests for the specialist SVG venv-workers (svgdraw_omnisvg, vectorise_unlimitedsvg, vectorise_refinesvg): reading an answer,
checking a request, the correction loop's heat map, and loading and running with fake torch and transformers."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import svgdraw_omnisvg as OMNI  # noqa: E402
import vectorise_refinesvg as REF  # noqa: E402
import vectorise_unlimitedsvg as UNL  # noqa: E402
from PIL import Image  # noqa: E402
from protocol import ParamError  # noqa: E402

SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M0 0 L10 10"/></svg>'


@pytest.fixture
def picture(tmp_path: Path) -> str:
    path = tmp_path / "in.png"
    Image.new("RGB", (16, 16), (255, 255, 255)).save(path)
    return str(path)


# ---- Unlimited-SVG ----


def test_unlimited_extract_svg_complete_cut_off_and_missing():
    assert UNL.extract_svg(f"text {SVG} more") == SVG
    cut = UNL.extract_svg('<svg viewBox="0 0 4 4"><path d="M0 0"/><path d="M1')
    assert cut.endswith("</svg>")
    assert 'd="M1' not in cut
    with pytest.raises(RuntimeError, match="no <svg>"):
        UNL.extract_svg("nothing drawn")
    with pytest.raises(RuntimeError, match="embedded raster"):
        UNL.extract_svg('<svg><image href="data:image/png;base64,AAAA"/></svg>')


def test_unlimited_flatten_alpha_goes_onto_white():
    clear = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
    assert UNL.flatten_alpha(clear).getpixel((0, 0)) == (255, 255, 255)
    assert UNL.flatten_alpha(Image.new("L", (2, 2), 7)).mode == "RGB"


def test_unlimited_run_refuses_a_bad_request(picture, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    UNL.M.update(max_tokens=100)
    with pytest.raises(ParamError, match="unknown params"):
        UNL.run({"image": picture, "colour": "red"})
    with pytest.raises(ParamError, match="no such image"):
        UNL.run({"image": str(tmp_path / "none.png")})
    with pytest.raises(ParamError, match="out is"):
        UNL.run({"image": picture, "out": str(tmp_path / "missing" / "x.svg")})
    with pytest.raises(ParamError, match="numbers"):
        UNL.run({"image": picture, "max_tokens": "many"})
    with pytest.raises(ParamError, match="positive"):
        UNL.run({"image": picture, "max_tokens": 0})


# ---- RefineSVG ----


def test_refine_svg_in_reads_the_tagged_drawing_or_any_drawing():
    assert REF.svg_in(f"<SVG_DRAFT>{SVG}</SVG_DRAFT>", "SVG_DRAFT") == SVG
    assert REF.svg_in(f"<SVG_FINAL>{SVG}", "SVG_FINAL") == SVG  # the closing tag was cut off, the drawing is whole
    assert REF.svg_in(f"here: {SVG}", "SVG_FINAL") == SVG
    assert REF.svg_in("<SVG_FINAL><svg><path", "SVG_FINAL") is None


def test_refine_diff_map_is_dark_where_the_pictures_agree_and_hot_where_they_differ():
    same, mean_same = REF.diff_map(Image.new("RGB", (8, 8), (200, 30, 30)), Image.new("RGB", (8, 8), (200, 30, 30)))
    assert mean_same == 0.0
    assert same.getpixel((0, 0)) == (0, 0, 0)
    left = Image.new("RGB", (8, 8), (255, 255, 255))
    right = Image.new("RGB", (8, 8), (255, 255, 255))
    for x in range(4):
        for y in range(8):
            right.putpixel((x, y), (0, 0, 0))
    _, mean_diff = REF.diff_map(left, right)
    assert mean_diff > 0.1


def test_refine_triptych_is_three_panels_and_survives_a_drawing_that_will_not_render(monkeypatch):
    def broken(svg: str, size: int) -> Any:
        raise ValueError("does not draw")

    monkeypatch.setattr(REF, "to_png_rgb", broken)
    sheet, mean = REF.triptych(Image.new("RGB", (40, 40), (255, 255, 255)), "<svg")
    assert sheet.size == (REF.PANEL * 3, REF.PANEL)
    assert mean >= 0.0


def test_refine_run_refuses_a_bad_request(picture, tmp_path):
    REF.M["max_tokens"] = 100
    with pytest.raises(ParamError, match="unknown params"):
        REF.run({"image": picture, "style": "x"})
    with pytest.raises(ParamError, match="no such image"):
        REF.run({"image": str(tmp_path / "none.png")})
    with pytest.raises(ParamError, match="out is"):
        REF.run({"image": picture, "out": str(tmp_path / "gone" / "x.svg")})
    with pytest.raises(ParamError, match="numbers"):
        REF.run({"image": picture, "rounds": "one"})
    with pytest.raises(ParamError, match="0 to 3"):
        REF.run({"image": picture, "rounds": 4})
    with pytest.raises(ParamError, match="positive"):
        REF.run({"image": picture, "max_tokens": 0})
    with pytest.raises(ParamError, match="complete <svg>"):
        REF.run({"image": picture, "draft_svg": "just words"})


def test_refine_run_corrects_a_given_draft_and_keeps_it_when_the_correction_fails(picture, tmp_path, monkeypatch):
    REF.M.update(max_tokens=100, side=32)
    monkeypatch.setattr(REF, "triptych", lambda target, svg: (Image.new("RGB", (8, 8)), 0.25))
    replies = iter([f"<SVG_FINAL>{SVG.replace('L10 10', 'L5 5')}</SVG_FINAL>", "no drawing at all"])
    monkeypatch.setattr(REF, "chat", lambda *a, **k: next(replies))
    monkeypatch.setattr(REF, "render_preview", lambda svg, w, h: Image.new("RGB", (w, h)))
    out = REF.run({"image": picture, "draft_svg": SVG, "rounds": 1, "out": str(tmp_path / "a.svg")})
    assert out["rounds"] == 1
    assert out["drafted"] is False
    assert "L5 5" in out["svg"]
    assert out["diff_before"] == [0.25]
    failed = REF.run({"image": picture, "draft_svg": SVG, "rounds": 1, "out": str(tmp_path / "b.svg")})
    assert failed["rounds"] == 0
    assert failed["svg"] == SVG


# ---- OmniSVG ----


def test_omni_run_refuses_a_bad_request(picture, tmp_path, monkeypatch):
    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    OMNI.M.update(inf=types.SimpleNamespace(), candidates=2, max_length=1536, key="svgdraw-omnisvg-4b")
    with pytest.raises(ParamError, match="unknown params"):
        OMNI.run({"prompt": "a duck", "colour": "red"})
    with pytest.raises(ParamError, match="either a prompt"):
        OMNI.run({})
    with pytest.raises(ParamError, match="either a prompt"):
        OMNI.run({"prompt": "a duck", "image": picture})
    with pytest.raises(ParamError, match="out is"):
        OMNI.run({"prompt": "a duck", "out": str(tmp_path / "gone" / "x.svg")})
    with pytest.raises(ParamError, match="width must be a number"):
        OMNI.run({"prompt": "a duck", "width": "wide"})


def test_omni_run_draws_with_the_authors_code_and_states_the_size_asked_for(monkeypatch, tmp_path):
    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    seen: dict[str, Any] = {}

    def generate(inputs, task, subtype, temperature, top_p, top_k, penalty, max_length, samples):
        seen.update(task=task, subtype=subtype, temperature=temperature, max_length=max_length, samples=samples)
        return [
            {"svg": '<svg viewBox="0 0 448 448"><path d="M0 0"/></svg>', "path_count": 1},
            {"svg": '<svg width="448" height="448"><path d="M0 0"/><path d="M1 1"/></svg>', "path_count": 2},
        ]

    inf = types.SimpleNamespace(
        TASK_CONFIGS={
            "text-to-svg-icon": dict(
                default_temperature=0.5, default_top_p=0.9, default_top_k=50, default_repetition_penalty=1.05
            )
        },
        detect_text_subtype=lambda text: "icon",
        prepare_inputs=lambda task, content: {"text": content},
        generate_candidates=generate,
        TARGET_IMAGE_SIZE=448,
    )
    OMNI.M.update(inf=inf, candidates=2, max_length=1536, key="svgdraw-omnisvg-4b")
    out = OMNI.run(
        {"prompt": " a calendar icon ", "width": 200, "height": 100, "out": str(tmp_path / "a.svg"), "seed": 3}
    )
    assert seen["task"] == "text-to-svg"
    assert seen["subtype"] == "icon"
    assert seen["max_length"] == 1536
    assert out["valid"]
    assert out["shapes"] == 2
    assert out["candidates"] == 2
    assert 'width="200"' in out["svg"]
    assert 'xmlns="http://www.w3.org/2000/svg"' in out["svg"]
    assert (tmp_path / "a.svg").read_text() == out["svg"]

    seen_text: list[Any] = []
    inf.prepare_inputs = lambda task, content: seen_text.append(content) or {"text": content}
    here = os.getcwd()
    OMNI.run({"prompt": "a duck", "palette": ["#fff", "#000"]})
    assert "Use only these colours: #fff, #000." in seen_text[0]
    assert os.getcwd() == here
    with pytest.raises(ParamError, match="positive"):
        OMNI.run({"prompt": "a duck", "width": 0})
    inf.generate_candidates = lambda *a, **k: [{"svg": "<svg><g/>", "path_count": 0}]
    cut = OMNI.run({"prompt": "a duck"})
    assert cut["valid"] is False
    assert cut["complete"] is False
    assert len(cut["problems"]) == 2

    inf.generate_candidates = lambda *a, **k: []
    nothing = OMNI.run({"prompt": "a duck"})
    assert nothing["valid"] is False
    assert nothing["svg"] == ""
    assert nothing["problems"]
    with pytest.raises(ParamError, match="subtype"):
        OMNI.run({"prompt": "a duck", "subtype": "poster"})


# ---- loading and running with fake torch / transformers ----

import contextlib  # noqa: E402


def _fake_modules(monkeypatch, **extra):
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
    torch.manual_seed = lambda seed: None  # type: ignore[attr-defined]
    torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", torch)
    for name, attrs in extra.items():
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
    return torch


class _Net:
    """A stand-in model: .cuda() and .eval() return itself, .infer answers, .generate records."""

    def __init__(self, answer: str = f"<svg>{SVG}</svg>") -> None:
        self.answer = answer
        self.device = "cpu"
        self.generated: list[dict[str, Any]] = []

    def cuda(self):
        return self

    def eval(self):
        return self

    def generate(self, *args, **kwargs):
        self.generated.append(kwargs)

    def infer(self, tok, **kwargs):
        self.generate(do_sample=None, temperature=1)
        self.last = kwargs
        return self.answer


def test_unlimited_loads_and_draws_in_a_view_the_size_asked(monkeypatch, picture, tmp_path):
    net = _Net(SVG)

    class Shard:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def metadata(self):
            return None  # no metadata: the authors load the state dict themselves

    weights = tmp_path / "model-00001-of-00001.safetensors"
    weights.write_bytes(b"")
    seen: dict[str, Any] = {}

    class AutoModel:
        @staticmethod
        def from_pretrained(path, **kw):
            seen.update(kw)
            return net

    _fake_modules(
        monkeypatch,
        huggingface_hub={"snapshot_download": lambda model_id: str(tmp_path)},
        safetensors={"safe_open": lambda *a, **k: Shard()},
        **{"safetensors.torch": {"load_file": lambda p: {"w": 1}}},
        transformers={
            "AutoModel": AutoModel,
            "AutoTokenizer": types.SimpleNamespace(from_pretrained=lambda *a, **k: "tok"),
        },
    )
    monkeypatch.setattr(UNL, "hf_token", lambda: "t")
    info = UNL.load({"options": {"side": 512, "max_tokens": 50, "attn": "eager"}}, str(tmp_path))
    assert info["engine"] == "unlimited-svg"
    assert seen["state_dict"] == {"w": 1}
    assert seen["low_cpu_mem_usage"] is False
    monkeypatch.setattr(UNL, "render_preview", lambda svg, w, h: Image.new("RGB", (w, h)))
    out = UNL.run(
        {"image": picture, "out": str(tmp_path / "x.svg"), "max_tokens": 20, "temperature": 0.5, "background": "white"}
    )
    assert out["engine"] == "unlimited-svg"
    assert out["paths"] == 2
    assert "<rect" in out["svg"]
    assert net.last["base_size"] == 512
    assert net.last["image_size"] == 512
    assert net.generated[-1]["temperature"] == 0.5
    UNL.run({"image": picture, "out": str(tmp_path / "y.svg"), "max_tokens": 20})  # greedy by default
    assert net.generated[-1]["do_sample"] is False
    UNL.run({"image": picture, "out_dir": str(tmp_path / "vec"), "max_tokens": 20})
    assert len(list((tmp_path / "vec").glob("*.svg"))) == 1


class _Ids:
    def __getitem__(self, key):
        return [3, 4]


def test_refine_loads_in_four_bit_and_talks_to_the_model(monkeypatch, picture):
    seen: dict[str, Any] = {}

    class Net:
        device = "cpu"

        def generate(self, **kw):
            seen["gen"] = kw
            return _Ids()

        def eval(self):
            return self

    class Proc:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return "chat"

        def __call__(self, text, images, return_tensors):
            class Batch(dict):
                def to(self, device):
                    return self

            return Batch(input_ids=types.SimpleNamespace(shape=(1, 2)))

        def batch_decode(self, ids, skip_special_tokens):
            return [f"<SVG_DRAFT>{SVG}</SVG_DRAFT>"]

    class Qwen:
        @staticmethod
        def from_pretrained(model_id, **kw):
            seen["load"] = kw
            return Net()

    Proc.batch_decode = lambda self, ids, skip_special_tokens: [f"<SVG_DRAFT>{SVG}</SVG_DRAFT>"]  # type: ignore[method-assign]
    _fake_modules(
        monkeypatch,
        transformers={
            "AutoProcessor": types.SimpleNamespace(from_pretrained=lambda *a, **k: Proc()),
            "BitsAndBytesConfig": lambda **kw: ("bnb", kw),
            "Qwen2_5_VLForConditionalGeneration": Qwen,
        },
    )
    monkeypatch.setattr(REF, "hf_token", lambda: None)
    info = REF.load({"options": {"quant": "4bit", "side": 64}}, "/models")
    assert info["quant"] == "4bit"
    assert seen["load"]["quantization_config"][1]["load_in_4bit"] is True
    messages = [{"role": "user", "content": [{"type": "image"}]}]
    out = REF.chat(messages, [Image.new("RGB", (4, 4))], 10, 0.6, 0.95)
    assert out.startswith("<SVG_DRAFT>")
    assert seen["gen"]["max_new_tokens"] == 10
    REF.load({"options": {"quant": "bf16"}}, "/models")
    assert "quantization_config" not in seen["load"]


def test_refine_draws_its_own_draft_first_then_corrects_it(monkeypatch, picture, tmp_path):
    REF.M.update(max_tokens=100, side=32)
    replies = iter([f"<SVG_DRAFT>{SVG}</SVG_DRAFT>", f"<SVG_FINAL>{SVG}</SVG_FINAL>"])
    monkeypatch.setattr(REF, "chat", lambda *a, **k: next(replies))
    monkeypatch.setattr(REF, "render_preview", lambda svg, w, h: Image.new("RGB", (w, h)))
    out = REF.run({"image": picture, "out": str(tmp_path / "a.svg"), "background": "white"})
    assert out["drafted"] is True
    assert out["rounds"] == 1
    assert "<rect" in out["svg"]
    monkeypatch.setattr(REF, "chat", lambda *a, **k: "I could not")
    with pytest.raises(RuntimeError, match="no complete <svg>"):
        REF.run({"image": picture, "out": str(tmp_path / "b.svg")})
    nothing = REF.run({"image": picture, "draft_svg": SVG, "rounds": 0, "out_dir": str(tmp_path / "o")})
    assert nothing["rounds"] == 0
    assert nothing["svg"] == SVG


def test_refine_triptych_renders_the_drawing_beside_the_target(monkeypatch):
    cairosvg = types.ModuleType("cairosvg")
    import io

    def svg2png(bytestring, output_width, output_height, background_color):
        buf = io.BytesIO()
        Image.new("RGB", (output_width, output_height), (10, 200, 10)).save(buf, format="PNG")
        return buf.getvalue()

    cairosvg.svg2png = svg2png  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cairosvg", cairosvg)
    sheet, mean = REF.triptych(Image.new("RGB", (64, 64), (255, 255, 255)), SVG)
    assert sheet.size == (REF.PANEL * 3, REF.PANEL)
    assert mean > 0.0


def test_omni_loads_the_authors_code_and_draws_from_a_picture(monkeypatch, tmp_path, picture):
    src = tmp_path / "src" / "omnisvg"
    src.mkdir(parents=True)
    (src / "inference.py").write_text("")
    cwd = os.getcwd()
    seen: dict[str, Any] = {}

    class Decoder:
        def __init__(self, *a, **k):
            self.transformer = types.SimpleNamespace(to=lambda device: seen.setdefault("moved", device))

    class Qwen:
        @classmethod
        def from_pretrained(cls, *a, **k):
            seen["device_map"] = k.get("device_map", "gone")
            return "model"

    inference = types.ModuleType("inference")
    inference.SketchDecoder = Decoder  # type: ignore[attr-defined]
    inference.load_models = lambda size: seen.setdefault("size", size)  # type: ignore[attr-defined]
    inference.EXTRA_CANDIDATES_BUFFER = 4  # type: ignore[attr-defined]
    inference.TASK_CONFIGS = {
        "image-to-svg": dict(
            default_temperature=0.3, default_top_p=0.9, default_top_k=50, default_repetition_penalty=1.05
        )
    }  # type: ignore[attr-defined]
    inference.preprocess_image_for_svg = lambda im: im  # type: ignore[attr-defined]
    inference.prepare_inputs = lambda task, content: {"task": task}  # type: ignore[attr-defined]
    inference.generate_candidates = lambda *a, **k: [{"svg": SVG, "path_count": 1}]  # type: ignore[attr-defined]
    inference.TARGET_IMAGE_SIZE = 448  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "inference", inference)
    _fake_modules(monkeypatch, transformers={"Qwen2_5_VLForConditionalGeneration": Qwen})
    try:
        info = OMNI.load({"options": {"model_size": "4B", "candidates": 3, "extra_candidates": 1}}, str(tmp_path))
        assert info["model_size"] == "4B"
        assert seen["size"] == "4B"
        assert inference.EXTRA_CANDIDATES_BUFFER == 1
        decoder = Decoder()  # the patched init loads on the CPU and then moves across
        assert seen["moved"] == "cuda"
        assert Qwen.from_pretrained(device_map="auto") == "model"
        assert seen["device_map"] == "gone"
        out = OMNI.run({"image": picture})
        assert out["valid"]
        assert out["subtype"] == "illustration"
        assert "viewBox" in out["svg"]
        with pytest.raises(ParamError, match="no such image"):
            OMNI.run({"image": picture + ".nope"})
        assert decoder
    finally:
        os.chdir(cwd)


def test_omni_without_the_authors_code_says_how_to_install_it(tmp_path):
    with pytest.raises(RuntimeError, match="setup_worker_venv.sh svgvlm"):
        OMNI.load({"options": {}}, str(tmp_path))
