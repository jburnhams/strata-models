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


@pytest.mark.parametrize(
    ("args", "msg"),
    [
        ({}, "Missing required parameter 'svg'"),
        ({"svg": "<p>nope</p>"}, "Invalid SVG"),
        ({"svg": '<svg><image href="x.png"/></svg>'}, "raster"),
        ({"svg": SVG, "reference": 3}, "'reference'"),
        ({"svg": SVG, "reference": "/nonexistent.png"}, "not found"),
        ({"svg": SVG, "width": 0}, "'width'"),
        ({"svg": SVG, "height": True}, "'height'"),
        ({"svg": SVG, "scale": 9}, "'scale'"),
        ({"svg": SVG, "out": ""}, "'out'"),
        ({"svg": SVG, "out": "/nonexistent-dir/x.svg"}, "does not exist"),
    ],
)
def test_render_refuses_bad_arguments(tmp_path, args, msg):
    res = mcp_svg.render_and_score_svg(args, work_dir=tmp_path / "w")
    assert res["isError"] and msg in _text(res)


def test_render_reads_an_svg_file_and_a_grid_and_attaches_a_preview(tmp_path):
    f = tmp_path / "in.svg"
    f.write_text(SVG, encoding="utf-8")
    res = mcp_svg.render_and_score_svg(
        {"svg": str(f), "grid": True, "scale": 2, "width": 32, "height": 32}, work_dir=tmp_path / "w"
    )
    assert not res.get("isError") and res["content"][-1]["type"] == "image" and 'grid="true"' in _text(res)
    assert mcp_svg.render_and_score_svg({"svg": str(tmp_path / "missing.svg")}, work_dir=tmp_path)["isError"]


def test_edit_svg_inspect_set_add_replace_and_refusals(tmp_path):
    f = tmp_path / "e.svg"
    f.write_text(SVG.replace("</svg>", '<rect id="r1" x="1" y="1" width="5" height="5"/></svg>'), encoding="utf-8")
    w = tmp_path / "w"

    def call(**a):
        return mcp_svg.edit_svg({"path": str(f), "attach_preview": False, **a}, work_dir=w)

    assert 'tag="rect"' in _text(call(action="inspect"))
    assert not call(action="set_attr", id="r1", attrs={"width": "9", "height": None}).get("isError")
    assert 'width="9"' in f.read_text(encoding="utf-8")
    assert not call(action="add", xml='<circle cx="5" cy="5" r="2"/>').get("isError")
    assert not call(action="replace", index=0, xml='<circle cx="9" cy="9" r="3"/>').get("isError")
    for bad, msg in (
        (dict(action="nope"), "'action'"),
        (dict(action="set_attr", index=0), "'attrs'"),
        (dict(action="set_attr", id="zzz", attrs={"a": "1"}), "not found"),
        (dict(action="set_attr", index="0", attrs={"a": "1"}), "'index'"),
        (dict(action="add"), "'xml'"),
        (dict(action="add", xml="<image/>"), "raster"),
        (dict(action="add", xml="<a"), "Invalid XML"),
        (dict(action="add", id="zzz", xml="<g/>"), "not found"),
        (dict(action="replace", index=0), "'xml'"),
        (dict(action="replace", index=0, xml="<image/>"), "raster"),
        (dict(action="replace", index=0, xml="<a"), "Invalid XML"),
    ):
        res = call(**bad)
        assert res["isError"] and msg in _text(res), bad
    assert mcp_svg.edit_svg({}, work_dir=w)["isError"]
    assert mcp_svg.edit_svg({"path": str(tmp_path / "none.svg"), "action": "inspect"}, work_dir=w)["isError"]
    bad_xml = tmp_path / "bad.svg"
    bad_xml.write_text("<svg", encoding="utf-8")
    assert mcp_svg.edit_svg({"path": str(bad_xml), "action": "inspect"}, work_dir=w)["isError"]


def test_judge_request_validation_and_result_formatting(tmp_path):
    cand, tgt = _ref(tmp_path, "c.png"), _ref(tmp_path, "t.png")
    w = tmp_path / "w"

    def build(**a):
        return mcp_svg.build_judge_svg_request(a, work_dir=w, valid_models=["m1"])

    for bad, msg in (
        ({}, "candidate_image"),
        ({"candidate_image": "/nope.png"}, "not found"),
        ({"candidate_image": cand, "target_image": ""}, "target_image"),
        ({"candidate_image": cand, "target_image": "/nope.png"}, "not found"),
        ({"candidate_image": cand, "target_image": tgt, "task": "x"}, "'task'"),
        ({"candidate_image": cand, "task": "text2svg"}, "instruction"),
        ({"candidate_image": cand, "task": "text2svg", "instruction": "a cat", "model": 3}, "'model'"),
        ({"candidate_image": cand, "task": "text2svg", "instruction": "a cat", "model": "zz"}, "Unknown model"),
        ({"candidate_image": cand, "task": "text2svg", "instruction": "a cat", "timeout": 0}, "'timeout'"),
    ):
        assert msg in (build(**bad)[4] or ""), bad
    for task in ("sketch2svg", "edit", "text2svg"):
        params, model, timeout, t, err = build(
            candidate_image=cand, target_image=tgt, task=task, instruction="x", model="m1", timeout=5
        )
        assert err is None and model == "m1" and timeout == 5.0 and t == task and "SCORE" in params["prompt"]
    ok = mcp_svg.format_judge_svg_result(
        {"id": 3, "model": "m1", "result": {"text": "SCORE: 4\nclean", "seconds": 1.5}}, task="edit"
    )
    assert 'score="4"' in _text(ok) and 'seconds="1.5"' in _text(ok)
    assert "score=" not in _text(mcp_svg.format_judge_svg_result({"id": 3, "result": {"text": "unclear"}}))
