"""Unit tests for the svg-draw runtime (stratamodels/runtimes/svgdraw.py): reply cleaning, repair, checks and the llama call."""

import pytest

from stratamodels import registry
from stratamodels.runtimes import RunError, llama, svgdraw

GOOD = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 80"><rect id="a" width="10" height="10"/><circle cx="5" cy="5" r="2"/></svg>'


def handle(**draw):
    d = {"template": svgdraw.TEMPLATE, "system": "", "max_tokens": 6000, "temperature": 0.6, "extra": {}}
    d.update(draw)
    return {"draw": d, "key": "m"}


def fake_llama(monkeypatch, text, seen=None):
    def run(h, params, probe=None, post=None):
        if seen is not None:
            seen.append((params, post))
        return dict(text=text, tokens_in=30, tokens_out=90, seconds=1.5, finish="stop", model="m")

    monkeypatch.setattr(llama, "run", run)


def test_the_thinking_and_fences_are_dropped_and_the_last_drawing_is_taken():
    reply = f"<think>maybe <svg>no</svg></think>\n```svg\n<svg><g/></svg>\n```\nbetter:\n```svg\n{GOOD}\n```"
    svg, problems = svgdraw.extract(reply)
    assert svg == GOOD and problems == []
    with pytest.raises(RunError, match="no <svg>"):
        svgdraw.extract("<think>I will draw a hen and then never close")
    with pytest.raises(RunError, match="no <svg>"):
        svgdraw.extract("Sorry, I cannot draw that.")


def test_a_drawing_cut_off_is_closed_after_its_last_whole_element():
    cut = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><rect width="1" height="1"/><path d="M0 0 L5'
    svg, problems = svgdraw.extract(cut)
    assert svg.endswith('<rect width="1" height="1"/></svg>') and "cut off" in problems[0]
    nested = '<svg viewBox="0 0 9 9"><g id="a"><rect width="1" height="1"/></g><circle cx="'
    assert svgdraw.extract(nested)[0].endswith("</g></svg>")


def test_namespace_and_viewbox_are_added_and_the_size_is_read_back():
    svg, problems = svgdraw.normalise('<svg width="300px" height="200"><rect width="5" height="5"/></svg>', 512, 512)
    assert 'xmlns="http://www.w3.org/2000/svg"' in svg and 'viewBox="0 0 300 200"' in svg
    assert problems == ["namespace added", "viewBox 0 0 300 200 added"]
    svg, _ = svgdraw.normalise("<svg><rect/></svg>", 640, 480)
    assert 'viewBox="0 0 640 480"' in svg
    assert svgdraw._size(svg, 1, 1) == (640.0, 480.0)
    assert svgdraw._size("<svg>", 7, 8) == (7, 8)


def test_active_content_raster_and_broken_xml_are_reported_as_problems():
    for bad, word in [
        (GOOD.replace("<rect", "<script>x</script><rect"), "contains script"),
        (GOOD.replace("<rect", '<image href="data:image/png;base64,AA"/><rect'), "embedded raster"),
        (GOOD.replace("<circle", "<foreignObject><p/></foreignObject><circle"), "foreignobject"),
        ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1 1"><rect></svg>', "not well-formed"),
    ]:
        _, problems = svgdraw.normalise(bad, 10, 10)
        assert any(word in p for p in problems), (word, problems)
    assert svgdraw.normalise(GOOD, 10, 10)[1] == []
    assert svgdraw.shapes_in(GOOD) == 2
    assert svgdraw.shapes_in("<svg><rect/><path/></svg") == 2  # broken XML: counted by tag


def test_run_asks_the_model_with_its_template_and_returns_a_checked_drawing(monkeypatch, tmp_path):
    seen = []
    fake_llama(monkeypatch, f"<think>plan</think>{GOOD}", seen)
    h = handle(template="Draw: {description} ({width}x{height})", system="You draw.", extra={"top_p": 0.6})
    out = svgdraw.run(
        h, {"prompt": "a hen", "width": 300, "height": 200, "palette": ["#ff0000"], "out": str(tmp_path / "a.svg")}
    )
    params, _ = seen[0]
    assert params["prompt"] == "Draw: a hen\nUse only these colours: #ff0000. (300x200)"
    assert params["system"] == "You draw." and params["max_tokens"] == 6000 and params["temperature"] == 0.6
    assert (
        out["valid"] is True
        and out["problems"] == []
        and out["shapes"] == 2
        and (out["width"], out["height"]) == (100.0, 80.0)
    )
    assert (
        out["tokens_out"] == 90 and out["out"] == str(tmp_path / "a.svg") and (tmp_path / "a.svg").read_text() == GOOD
    )


def test_extra_sampling_is_added_to_the_request_body(monkeypatch):
    seen = []
    fake_llama(monkeypatch, GOOD, seen)
    sent = []
    svgdraw.run(
        handle(extra={"top_p": 0.6, "repeat_penalty": 1.05}),
        {"description": "a hen"},
        post=lambda url, body: sent.append((url, body)),
    )
    _, post = seen[0]
    post("u", {"messages": [1]})
    assert sent == [("u", {"messages": [1], "top_p": 0.6, "repeat_penalty": 1.05})]


def test_a_reply_with_a_forbidden_part_is_not_valid(monkeypatch):
    fake_llama(monkeypatch, GOOD.replace("<rect", "<script/><rect"))
    out = svgdraw.run(handle(), {"prompt": "x"})
    assert out["valid"] is False and any("script" in p for p in out["problems"])


def test_bad_params_are_refused_in_words(monkeypatch, tmp_path):
    fake_llama(monkeypatch, GOOD)
    with pytest.raises(RunError, match="give a prompt"):
        svgdraw.run(handle(), {})
    with pytest.raises(RunError, match="unknown params: colour"):
        svgdraw.run(handle(), {"prompt": "x", "colour": "red"})
    with pytest.raises(RunError, match="does not exist"):
        svgdraw.run(handle(), {"prompt": "x", "out": str(tmp_path / "nope" / "a.svg")})


def test_load_reads_the_draw_options_and_unload_stops_the_server(monkeypatch):
    stopped = []
    monkeypatch.setattr(llama, "load", lambda model, models_dir: {"key": "k"})
    monkeypatch.setattr(llama, "unload", lambda h: stopped.append(h))
    m = registry.Model(
        key="k",
        runtime="svg-draw",
        name="n",
        roles=("svg-draw",),
        vram_gb=7.0,
        options={"template": "T {description}", "top_p": 0.5, "temperature": 0.1},
    )
    h = svgdraw.load(m, "/models")
    assert (
        h["draw"]["template"] == "T {description}"
        and h["draw"]["extra"] == {"top_p": 0.5}
        and h["draw"]["temperature"] == 0.1
    )
    assert (
        svgdraw.load(registry.Model(key="k", runtime="svg-draw", name="n", roles=("svg-draw",), vram_gb=7.0), "/m")[
            "draw"
        ]["template"]
        == svgdraw.TEMPLATE
    )
    svgdraw.unload(h)
    assert stopped == [h]
