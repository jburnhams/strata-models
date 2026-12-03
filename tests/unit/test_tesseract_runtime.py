"""The Tesseract runtime (role `ocr`): TSV parsing on Tesseract's own output shape, without the command. The real command on a rendered
page is in tests/integration/test_tesseract_runtime.py (unit tests run no external processes)."""

import pytest

from stratamodels.runtimes import RunError, tesseract

HEAD = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"


def row(level, block, par, line, word, box, conf, text="", page=1):
    x, y, w, h = box
    return f"{level}\t{page}\t{block}\t{par}\t{line}\t{word}\t{x}\t{y}\t{w}\t{h}\t{conf}\t{text}\n"


def test_parse_tsv_groups_words_into_lines_and_drops_empty_ones():
    tsv = (
        HEAD
        + row(1, 0, 0, 0, 0, (0, 0, 800, 1200), -1)
        + row(2, 1, 0, 0, 0, (10, 10, 200, 80), -1)
        + row(4, 1, 1, 1, 0, (10, 10, 200, 30), -1)
        + row(5, 1, 1, 1, 1, (10, 10, 90, 30), 96.5, "Punch")
        + row(5, 1, 1, 1, 2, (110, 12, 100, 28), 90.5, "and")
        + row(5, 1, 2, 1, 1, (10, 60, 60, 30), 80, "Judy")  # paragraph 2 restarts line numbers: still its own line
        + row(2, 2, 0, 0, 0, (10, 300, 400, 400), -1)
        + row(5, 2, 1, 1, 1, (10, 300, 400, 400), 95, " ")  # a picture block: an empty word, no line
        + row(2, 3, 0, 0, 0, (5, 900, 20, 20), -1)
        + row(5, 3, 1, 1, 1, (5, 900, 20, 20), -1, "~")  # conf -1 counts as 0
    )
    r = tesseract.parse_tsv(tsv)
    assert (r["width"], r["height"]) == (800, 1200)
    assert [ln["text"] for ln in r["lines"]] == ["Punch and", "Judy", "~"]
    assert r["lines"][0]["box"] == [10, 10, 200, 30] and r["lines"][0]["conf"] == 93.5 and r["lines"][0]["block"] == 1
    assert [ln["para"] for ln in r["lines"]] == [1, 2, 1]
    assert r["lines"][2]["conf"] == 0.0
    assert r["text"] == "Punch and\nJudy\n~"
    # every block the layout analysis found, the picture one too: the app sees where nothing was read
    assert r["blocks"] == [
        dict(block=1, box=[10, 10, 200, 80], kind="text"),
        dict(block=2, box=[10, 300, 400, 400], kind="picture"),
        dict(block=3, box=[5, 900, 20, 20], kind="text"),
    ]
    assert r["unread"] == []
    assert tesseract.parse_tsv(HEAD) == dict(width=0, height=0, lines=[], text="", blocks=[], unread=[])


def test_parse_tsv_refuses_more_than_one_page():
    # a multipage TIFF restarts block, paragraph and line numbers on each page: one key would merge lines from different pages
    tsv = HEAD + row(1, 0, 0, 0, 0, (0, 0, 800, 1200), -1) + row(1, 0, 0, 0, 0, (0, 0, 800, 1200), -1, page=2)
    with pytest.raises(RunError, match="one page at a time"):
        tesseract.parse_tsv(tsv)


class _Model:
    key = "tesseract-eng"
    name = "eng"

    def __init__(self, **options):
        self.options = options


def test_binary_prefers_the_option_then_the_path(monkeypatch, tmp_path):
    exe = tmp_path / "tess"
    exe.write_text("")
    assert tesseract.binary(str(exe)) == str(exe)
    monkeypatch.setattr(tesseract.shutil, "which", lambda name: f"/bin/{name}")
    assert tesseract.binary("other") == "/bin/other" and tesseract.binary() == "/bin/tesseract"
    monkeypatch.setattr(tesseract.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        tesseract.os.path, "isfile", lambda p: False
    )  # no Windows default install either, whatever this machine has
    assert tesseract.binary() is None


def test_load_names_the_version_and_options_and_refuses_a_missing_binary(monkeypatch):
    monkeypatch.setattr(tesseract, "binary", lambda option=None: None)
    with pytest.raises(RunError, match="not installed"):
        tesseract.load(_Model(), "")
    monkeypatch.setattr(tesseract, "binary", lambda option=None: "/bin/tesseract")

    class Out:
        stdout = "tesseract 5.3.0\n leptonica\n"
        stderr = ""

    monkeypatch.setattr(tesseract.subprocess, "run", lambda *a, **k: Out())
    h = tesseract.load(_Model(psm=6, tessdata="/td"), "")
    assert (h["version"], h["psm"], h["oem"], h["lang"], h["tessdata"], h["exe"]) == (
        "tesseract 5.3.0",
        6,
        1,
        "eng",
        "/td",
        "/bin/tesseract",
    )

    def boom(*a, **k):
        raise OSError("nope")

    monkeypatch.setattr(tesseract.subprocess, "run", boom)
    with pytest.raises(RunError, match="cannot run"):
        tesseract.load(_Model(), "")


def _handle():
    return dict(key="tesseract-eng", exe="/bin/tesseract", version="5.3", lang="eng", psm=3, oem=1, tessdata="/td")


def test_run_builds_the_command_reads_the_tsv_and_moves_the_pdf(monkeypatch, tmp_path):
    from PIL import Image

    pic = tmp_path / "p.png"
    Image.new("RGB", (40, 20), "white").save(pic)
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"], seen["env"] = cmd, kwargs["env"]
        base = cmd[2]
        (tmp_path / "unused").write_text("")
        with open(base + ".tsv", "w", encoding="utf8") as f:
            f.write(HEAD + row(1, 0, 0, 0, 0, (0, 0, 40, 20), -1) + row(5, 1, 1, 1, 1, (1, 1, 5, 5), 90, "Hi"))
        with open(base + ".pdf", "wb") as f:
            f.write(b"%PDF")

        class R:
            returncode = 0
            stderr = ""

        return R()

    monkeypatch.setattr(tesseract.subprocess, "run", fake_run)
    out_pdf = tmp_path / "out.pdf"
    r = tesseract.run(_handle(), {"path": str(pic), "dpi": 300, "pdf": str(out_pdf), "psm": 6, "lang": "deu"})
    assert (
        r["text"] == "Hi"
        and r["lang"] == "deu"
        and r["psm"] == 6
        and r["pdf"] == str(out_pdf)
        and out_pdf.read_bytes() == b"%PDF"
    )
    cmd = seen["cmd"]
    for flag, value in (("-l", "deu"), ("--psm", "6"), ("--dpi", "300"), ("--tessdata-dir", "/td")):
        assert cmd[cmd.index(flag) + 1] == value
    assert "--dpi" in seen["cmd"] and "--tessdata-dir" in seen["cmd"] and seen["cmd"][-2:] == ["tsv", "pdf"]
    assert seen["env"]["OMP_THREAD_LIMIT"] == "1"


def test_run_cleans_a_picture_first_and_reports_failures(monkeypatch, tmp_path):
    from PIL import Image

    pic = tmp_path / "p.png"
    Image.new("RGB", (40, 20), "white").save(pic)
    cleaned = []
    monkeypatch.setattr(
        tesseract.pageclean, "clean", lambda im, steps, dpi: (cleaned.append(steps) or im.copy(), 200.0)
    )
    sent = []

    class Fail:
        returncode = 1
        stderr = "bad things"

    monkeypatch.setattr(tesseract.subprocess, "run", lambda cmd, **k: sent.append(cmd) or Fail())
    with pytest.raises(RunError, match="bad things"):
        tesseract.run(_handle(), {"path": str(pic), "clean": "flatten"})
    # the command got the cleaned copy (not the original) and its resolution
    assert (
        cleaned == [["flatten"]] and sent[0][1].endswith("clean.png") and sent[0][sent[0].index("--dpi") + 1] == "200"
    )
    with pytest.raises(RunError, match="no such picture"):
        tesseract.run(_handle(), {"path": str(tmp_path / "missing.png")})
    with pytest.raises(RunError, match="unknown clean"):
        tesseract.run(_handle(), {"path": str(pic), "clean": "nonsense"})
    with pytest.raises(RunError, match="pdf must be"):
        tesseract.run(_handle(), {"path": str(pic), "pdf": "x.txt"})
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not a picture")
    with pytest.raises(RunError, match="not a picture"):
        tesseract.run(_handle(), {"path": str(junk), "clean": "flatten"})
    h = _handle()
    tesseract.unload(h)
    assert h == {}
