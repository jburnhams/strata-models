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


@pytest.mark.parametrize(
    ("poison", "what"),
    [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)" viewBox="0 0 1 1"><rect width="1" height="1"/></svg>',
            "event handler",
        ),
        (GOOD.replace("<rect", '<rect onclick="x()"'), "event handler"),
        (
            GOOD.replace("<rect", '<a href="javascript:alert(1)"><rect').replace("/><circle", "/></a><circle"),
            "javascript:",
        ),
        (GOOD.replace("<rect", '<image href="https://example.com/x.png"/><rect'), "outside address"),
        (GOOD.replace("<rect", '<use xlink:href="//evil.example/s.svg#a"/><rect'), "outside address"),
        (GOOD.replace('<rect id="a"', '<rect fill="url(http://evil.example/p)" id="a"'), "paint from an outside"),
        (GOOD.replace("<rect", '<a href="data:text/html,<b>"/><rect'), "data:text/html"),
    ],
)
def test_active_and_external_content_makes_a_drawing_not_valid(monkeypatch, poison, what):
    fake_llama(monkeypatch, poison)
    out = svgdraw.run(handle(), {"prompt": "x"})
    assert out["valid"] is False
    assert any(what in p for p in out["problems"]), out["problems"]


def test_a_local_reference_and_ordinary_names_are_not_taken_for_active_content():
    ok = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><defs><g id="d"><rect width="1" height="1"/></g></defs><use href="#d"/><text>online button</text></svg>'
    assert svgdraw.normalise(ok, 9, 9)[1] == []


@pytest.mark.parametrize(
    ("cut", "expected_tail"),
    [
        ('<svg viewBox="0 0 9 9"><g id="a"><rect width="1" height="1"/></g', '<rect width="1" height="1"/></g></svg>'),
        (
            '<svg viewBox="0 0 9 9"><g><defs><rect width="1" height="1"/>',
            '<rect width="1" height="1"/></defs></g></svg>',
        ),
        (
            '<svg viewBox="0 0 9 9"><g><rect width="1" height="1"/><path d="M0 0 L',
            '<rect width="1" height="1"/></g></svg>',
        ),
        ("<svg viewBox='0 0 9 9'><rect/", "</svg>"),
    ],
)
def test_a_cut_off_drawing_is_closed_in_the_right_order_even_inside_nested_elements_and_tags(cut, expected_tail):
    svg, problems = svgdraw.extract(cut)
    assert svg.endswith(expected_tail)
    assert "cut off" in problems[0]
    assert not any("not well-formed" in p for p in svgdraw.normalise(svg, 9, 9)[1])


def test_single_quoted_sizes_are_read_and_a_missing_viewbox_is_made_from_them():
    svg, _ = svgdraw.normalise("<svg width='300' height='200'><rect width='1' height='1'/></svg>", 512, 512)
    assert 'viewBox="0 0 300 200"' in svg
    assert svgdraw._size("<svg viewBox='0 0 24 24'>", 512, 512) == (24.0, 24.0)


def test_a_cut_off_drawing_says_it_is_not_complete_and_an_empty_one_is_not_valid(monkeypatch):
    fake_llama(
        monkeypatch, '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><rect width="1" height="1"/><path d="M0'
    )
    out = svgdraw.run(handle(), {"prompt": "x"})
    assert out["complete"] is False
    assert out["valid"] is True
    assert any("cut off" in p for p in out["problems"])
    fake_llama(monkeypatch, '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"></svg>')
    empty = svgdraw.run(handle(), {"prompt": "x"})
    assert empty["valid"] is False
    assert "draws nothing" in " ".join(empty["problems"])
    assert empty["complete"] is True


def test_bad_numbers_are_run_errors_so_the_model_stays_loaded(monkeypatch):
    fake_llama(monkeypatch, GOOD)
    for key, value in (("width", "wide"), ("temperature", "hot"), ("max_tokens", [1]), ("seed", "x")):
        with pytest.raises(RunError, match=f"{key} must be a number"):
            svgdraw.run(handle(), {"prompt": "x", key: value})
    assert svgdraw.run(handle(), {"prompt": "x", "temperature": "0.5", "seed": "3", "width": "300"})["valid"] is True


def test_the_out_folder_is_checked_before_the_model_is_asked(monkeypatch, tmp_path):
    seen = []
    fake_llama(monkeypatch, GOOD, seen)
    with pytest.raises(RunError, match="does not exist"):
        svgdraw.run(handle(), {"prompt": "x", "out": str(tmp_path / "nope" / "a.svg")})
    assert seen == []


def test_the_probe_is_passed_on_and_extra_sampling_keeps_the_models_idle_timeout(monkeypatch):
    got = {}

    def run(h, params, probe=None, post=None):
        got["probe"], got["post"] = probe, post
        return dict(text=GOOD, tokens_in=1, tokens_out=1, seconds=0.1, finish="stop", model="m")

    monkeypatch.setattr(llama, "run", run)
    probe = lambda: {}
    posted = []
    monkeypatch.setattr(llama, "_post", lambda url, body, idle_s=None: posted.append((idle_s, body)) or {})
    h = handle(extra={"top_p": 0.5})
    h["idle_timeout"] = 77
    svgdraw.run(h, {"prompt": "x"}, probe=probe)
    assert got["probe"] is probe
    got["post"]("u", {"a": 1})
    assert posted == [(77.0, {"a": 1, "top_p": 0.5})]


def test_the_context_and_missing_binary_of_an_svg_draw_model_are_reported(monkeypatch, tmp_path):
    from stratamodels import settings
    from stratamodels.runtimes import available

    m = registry.Model(key="k", runtime="svg-draw", name="n", roles=("svg-draw",), vram_gb=7.0, options={"ctx": 12288})
    assert m.context == 12288
    assert registry.Model(key="k", runtime="svg-draw", name="n", roles=("svg-draw",), vram_gb=7.0).context == 8192
    monkeypatch.setattr(settings, "models_dir", lambda: str(tmp_path))
    assert any("llama-server" in x for x in available()["svg-draw"])


def test_a_valid_drawing_is_kept_in_the_data_folder_with_a_picture_of_it(tmp_path, monkeypatch):
    from stratamodels import settings

    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    fake_llama(monkeypatch, GOOD)
    out = svgdraw.run(handle(), {"prompt": "a square", "width": 40, "height": 30})
    assert out["valid"]
    assert out["out"].startswith(str(tmp_path / "svgdraw")) and out["out"].endswith(".svg")
    assert out["path"] == out["out"][:-4] + ".png"
    assert open(out["out"], encoding="utf-8").read() == out["svg"]
    fake_llama(monkeypatch, "<svg></svg>")
    empty = svgdraw.run(handle(), {"prompt": "x"})
    assert not empty["valid"] and "out" not in empty  # a drawing of nothing is not kept


def test_the_preview_is_a_picture_or_nothing(tmp_path):
    from stratamodels.runtimes import svgdraw

    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10" fill="#c00"/></svg>'
    dest = str(tmp_path / "a.png")
    assert svgdraw._preview(svg, 20, 10, dest) == dest
    from PIL import Image

    with Image.open(dest) as im:
        assert im.size == (20, 10)
    assert svgdraw._preview("<svg", 20, 10, str(tmp_path / "b.png")) is None
