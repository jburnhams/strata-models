"""Unit tests for the StarVector-1B venv-worker (stratamodels/workers/vectorise_starvector.py) using fake torch/transformers."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

WORKERS = os.path.join(os.path.dirname(__file__), "..", "..", "src", "stratamodels", "workers")
sys.path.insert(0, os.path.abspath(WORKERS))
import vectorise_starvector as SV  # noqa: E402
from protocol import ParamError  # noqa: E402


def _png_bytes(w: int = 16, h: int = 12) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_extract_svg_complete_fenced_truncated_and_missing():
    raw = '```svg\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><path d="M0 0 L10 10"/></svg>\n```'
    assert SV.extract_svg(raw).startswith("<svg") and SV.extract_svg(raw).endswith("</svg>")

    # Truncated mid-tag before </svg>
    trunc = '<svg viewBox="0 0 10 10"><path d="M0 0 L5 5"/><path d="M1 1'
    fixed = SV.extract_svg(trunc)
    assert fixed.endswith("</svg>") and 'd="M0 0 L5 5"' in fixed and 'd="M1 1' not in fixed

    with pytest.raises(RuntimeError, match="no <svg>"):
        SV.extract_svg("hello world")

    with pytest.raises(RuntimeError, match="base64 raster"):
        SV.extract_svg('<svg viewBox="0 0 10 10"><image href="data:image/png;base64,AAAA"/></svg>')


def test_svg_stats_and_with_background(tmp_path: Path):
    svg = '<svg viewBox="0 0 10 10"><path d="M0 0 L10 10 Z"/><circle cx="5" cy="5" r="2"/></svg>'
    st = SV.svg_stats(svg)
    assert st["paths"] == 2 and st["nodes"] == 3 and st["bytes"] == len(svg.encode("utf-8"))
    bg = SV.with_background(svg)
    assert '<rect width="100%" height="100%" fill="#ffffff"/>' in bg

    # Transparent black-RGB PNG must composite onto white rather than turning black
    rgba = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    rgba.putpixel((4, 4), (0, 0, 0, 255))
    rgba_path = tmp_path / "icon.png"
    rgba.save(rgba_path)
    rgb = SV.load_rgb_image(str(rgba_path))
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
    assert rgb.getpixel((4, 4)) == (0, 0, 0)


@pytest.fixture
def fake_starvector(monkeypatch):
    calls: list[dict] = []

    class FakeTensor:
        def __init__(self, payload):
            self.payload = payload

        def to(self, **kw):
            calls.append({"to": kw})
            return self

    class FakeModel:
        def __init__(self, raw_svg: str):
            self._raw = raw_svg
            self.model = types.SimpleNamespace(
                svg_transformer=types.SimpleNamespace(
                    transformer=types.SimpleNamespace(tie_weights=lambda: calls.append({"tie_weights": True}))
                )
            )

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

        def process_images(self, images):
            calls.append({"process_images": len(images)})
            return [FakeTensor(images[0])]

        def generate_im2svg(self, batch, max_length=4000):
            calls.append({"generate_im2svg": max_length, "has_image": "image" in batch})
            return [self._raw]

    holder = {
        "raw": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 12"><path d="M0 0 L16 12"/></svg>',
        "resvg_fail": False,
    }

    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "fp16"
    fake_torch.float32 = "fp32"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    fake_torch.inference_mode = contextlib.nullcontext

    fake_tf = types.ModuleType("transformers")

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id, **kw):
            calls.append({"from_pretrained": model_id, **kw})
            return FakeModel(holder["raw"])

    fake_tf.AutoModelForCausalLM = FakeAutoModel

    fake_resvg = types.ModuleType("resvg_py")

    def _svg_to_bytes(svg_string, width, height, background="#ffffff"):
        if holder["resvg_fail"]:
            raise RuntimeError("bad svg")
        return _png_bytes(width, height)

    fake_resvg.svg_to_bytes = _svg_to_bytes

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "resvg_py", fake_resvg)
    monkeypatch.setattr(SV, "M", {})
    return calls, holder


def test_starvector_load_and_run(fake_starvector, tmp_path: Path):
    calls, holder = fake_starvector
    img = tmp_path / "in.png"
    Image.new("RGB", (32, 24), (240, 240, 240)).save(img)

    info = SV.load(
        dict(
            key="vectorise-starvector-1b",
            name="StarVector-1B",
            options=dict(model_id="starvector/starvector-1b-im2svg", max_length=2048),
        ),
        str(tmp_path),
    )
    assert info == dict(device="cpu", engine="starvector-1b", model_id="starvector/starvector-1b-im2svg")
    assert any(c.get("low_cpu_mem_usage") is False for c in calls)
    assert any(c.get("tie_weights") is True for c in calls)

    out_dir = tmp_path / "gen"
    res = SV.run(dict(image=str(img), out_dir=str(out_dir), background="white"))
    assert res["width"] == 32 and res["height"] == 24
    assert res["engine"] == "starvector-1b"
    assert res["paths"] == 2  # background rect + path
    assert res["nodes"] == 2
    assert os.path.isfile(res["out"]) and os.path.isfile(res["path"])
    assert "svg" in res and '<rect width="100%"' in res["svg"]
    assert any(c.get("generate_im2svg") == 2048 for c in calls)

    # Explicit out path and max_tokens override
    explicit_out = tmp_path / "custom.svg"
    res2 = SV.run(dict(path=str(img), out=str(explicit_out), max_tokens=512))
    assert res2["out"] == str(explicit_out)
    assert any(c.get("generate_im2svg") == 512 for c in calls)

    # Validation errors -> ParamError
    with pytest.raises(ParamError, match="unknown params"):
        SV.run(dict(image=str(img), bogus=1))
    with pytest.raises(ParamError, match="no such image"):
        SV.run(dict(image=str(tmp_path / "missing.png")))
    with pytest.raises(ParamError, match="out is an .svg"):
        SV.run(dict(image=str(img), out=str(tmp_path / "bad.txt")))
    with pytest.raises(ParamError, match="max_length must be an integer"):
        SV.run(dict(image=str(img), max_length="abc"))
    with pytest.raises(ParamError, match="max_length must be positive"):
        SV.run(dict(image=str(img), max_length=0))

    # Render failure -> RuntimeError
    holder["resvg_fail"] = True
    with pytest.raises(RuntimeError, match="does not draw"):
        SV.run(dict(image=str(img), out_dir=str(out_dir)))


def test_hf_token_and_gated_repo_error(fake_starvector, monkeypatch, tmp_path: Path):
    assert SV.hf_token({"HF_TOKEN": "tok-env"}, home=str(tmp_path)) == "tok-env"
    tok_file = tmp_path / ".cache" / "huggingface" / "token"
    tok_file.parent.mkdir(parents=True)
    tok_file.write_text("tok-file\n", encoding="utf-8")
    assert SV.hf_token({}, home=str(tmp_path)) == "tok-file"
    assert SV.hf_token({}, home=str(tmp_path / "empty")) is None

    def _gated(*_a, **_kw):
        raise OSError("403 Client Error: Cannot access gated repo bigcode/starcoderbase-1b")

    monkeypatch.setattr(sys.modules["transformers"].AutoModelForCausalLM, "from_pretrained", _gated)
    with pytest.raises(RuntimeError, match="bigcode/starcoderbase-1b"):
        SV.load(dict(key="vectorise-starvector-1b", options={}), str(tmp_path))
