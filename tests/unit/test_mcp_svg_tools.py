"""The SVG MCP tools called directly (stratamodels.server.mcp_svg): scores, safe writes, comparison files, judge requests."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from stratamodels.server import mcp_svg

SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><circle cx="32" cy="32" r="20" fill="none" stroke="#000" stroke-width="4"/></svg>'


def _text(res):
    return res["content"][0]["text"]


def _ref(tmp_path: Path, name="ref.png", size=(64, 64)):
    p = tmp_path / name
    Image.new("RGB", size, "white").save(p)
    return str(p)


def test_a_reference_gives_scores_and_comparison_files_named_by_the_reference(tmp_path):
    ref_a, ref_b = _ref(tmp_path, "a.png"), _ref(tmp_path, "b.png")
    work = tmp_path / "work"
    a = _text(mcp_svg.render_and_score_svg({"svg": SVG, "reference": ref_a, "attach_preview": False}, work_dir=work))
    b = _text(mcp_svg.render_and_score_svg({"svg": SVG, "reference": ref_b, "attach_preview": False}, work_dir=work))
    assert 'ssim="' in a and 'ink_f1="' in a
    paths = lambda t: [seg.split('"')[0] for seg in t.split('role="side_by_side" path="')[1:]]
    assert paths(a) and paths(b) and paths(a) != paths(b)  # the second target did not overwrite the first's picture


def test_a_wide_reference_does_not_blow_up_the_comparison(tmp_path):
    ref = _ref(tmp_path, "strip.png", size=(20000, 1))
    out = _text(
        mcp_svg.render_and_score_svg(
            {"svg": SVG, "reference": ref, "width": 64, "height": 64, "attach_preview": False}, work_dir=tmp_path / "w"
        )
    )
    assert "side_by_side" in out and "compare_error" not in out


def test_a_failed_render_leaves_the_existing_file_alone(tmp_path, monkeypatch):
    out = tmp_path / "keep.svg"
    out.write_text(SVG, encoding="utf-8")

    def boom(*a, **k):
        raise RuntimeError("cannot render")

    monkeypatch.setattr(mcp_svg.vectorise, "render", boom)
    res = mcp_svg.render_and_score_svg({"svg": "<svg><g/></svg>", "out": str(out)}, work_dir=tmp_path / "w")
    assert res["isError"] and out.read_text(encoding="utf-8") == SVG


def test_declarations_are_refused_when_rendering_too(tmp_path):
    bad = '<!DOCTYPE svg [<!ENTITY x "y">]>' + SVG
    res = mcp_svg.render_and_score_svg({"svg": bad}, work_dir=tmp_path)
    assert res["isError"] and "DOCTYPE" in _text(res)


def test_removing_the_last_shape_keeps_a_valid_svg(tmp_path):
    f = tmp_path / "one.svg"
    f.write_text(SVG, encoding="utf-8")
    res = mcp_svg.edit_svg(
        {"path": str(f), "action": "remove", "index": 0, "attach_preview": False}, work_dir=tmp_path / "w"
    )
    assert not res.get("isError"), _text(res)
    assert f.read_text(encoding="utf-8").rstrip().endswith("</svg>")


def test_an_edit_that_does_not_render_does_not_replace_the_file(tmp_path, monkeypatch):
    f = tmp_path / "one.svg"
    f.write_text(SVG, encoding="utf-8")

    def boom(*a, **k):
        raise RuntimeError("cannot render")

    monkeypatch.setattr(mcp_svg.vectorise, "render", boom)
    res = mcp_svg.edit_svg(
        {"path": str(f), "action": "set_attr", "index": 0, "attrs": {"r": "oops"}}, work_dir=tmp_path / "w"
    )
    assert res["isError"]
    assert f.read_text(encoding="utf-8") == SVG


@pytest.mark.parametrize("task", ["sketch2svg", "edit"])
def test_judging_needs_the_target_for_sketch_and_edit(tmp_path, task):
    cand = _ref(tmp_path, "cand.png")
    params, _model, _t, _task, err = mcp_svg.build_judge_svg_request(
        {"candidate_image": cand, "task": task, "instruction": "make it red"}, work_dir=tmp_path / "w", valid_models=[]
    )
    assert err and "target_image" in err and params == {}
    params, _model, _t, _task, err = mcp_svg.build_judge_svg_request(
        {
            "candidate_image": cand,
            "target_image": _ref(tmp_path, "t.png", size=(5000, 1)),
            "task": task,
            "instruction": "make it red",
        },
        work_dir=tmp_path / "w",
        valid_models=[],
    )
    assert err is None and Image.open(params["image"]).width <= 2 * mcp_svg.MAX_COMPARE_W + 16
