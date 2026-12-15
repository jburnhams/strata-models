"""Unit tests for the specialist SVG venv-workers (workers/svgdraw_omnisvg.py, vectorise_unlimitedsvg.py, vectorise_refinesvg.py): the parts that
need no model (reading an answer, checking a request, the correction loop's heat map)."""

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
    assert cut.endswith("</svg>") and 'd="M1' not in cut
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
    assert mean_same == 0.0 and same.getpixel((0, 0)) == (0, 0, 0)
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
    assert sheet.size == (REF.PANEL * 3, REF.PANEL) and mean >= 0.0  # the red-cross panel stands in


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
    assert out["rounds"] == 1 and out["drafted"] is False and "L5 5" in out["svg"] and out["diff_before"] == [0.25]
    failed = REF.run({"image": picture, "draft_svg": SVG, "rounds": 1, "out": str(tmp_path / "b.svg")})
    assert failed["rounds"] == 0 and failed["svg"] == SVG  # a correction that drew nothing does not lose the draft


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
    assert seen["task"] == "text-to-svg" and seen["subtype"] == "icon" and seen["max_length"] == 1536
    assert out["valid"] and out["shapes"] == 2 and out["candidates"] == 2  # the fullest valid candidate
    assert 'width="200"' in out["svg"] and 'xmlns="http://www.w3.org/2000/svg"' in out["svg"]
    assert (tmp_path / "a.svg").read_text() == out["svg"]

    inf.generate_candidates = lambda *a, **k: []
    nothing = OMNI.run({"prompt": "a duck"})
    assert nothing["valid"] is False and nothing["svg"] == "" and nothing["problems"]
    with pytest.raises(ParamError, match="subtype"):
        OMNI.run({"prompt": "a duck", "subtype": "poster"})
