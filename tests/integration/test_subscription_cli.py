"""The agy-cli and codex-cli runtimes running a real process: a stand-in `agy` and `codex` on PATH (the real ones need a signed-in paid plan,
which CI does not have), so the command line, the workspace, the environment the CLI gets and the answer are the real path's."""

import json
import os
import stat
import sys

import pytest

from stratamodels.registry import Model
from stratamodels.runtimes import RunError, subscription

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="the stand-in CLIs are POSIX scripts with a shebang, which Windows cannot run as `agy`"
)

AGY = """#!{python}
import json, os, sys
a = sys.argv[1:]
if a[:2] == ["-p", "/usage"]:
    print(json.dumps({{"command": {{"data": {{"groups": [{{"name": "Gemini 4 Argon", "buckets": [{{"window": "5h", "remaining_fraction": {left}, "reset_time": "soon"}}]}}]}}}}}}))
    sys.exit(0)
seen = dict(argv=a, files=sorted(os.listdir(".")), keys=[k for k in ("GEMINI_API_KEY", "OPENAI_API_KEY") if k in os.environ])
open(os.environ["SEEN"], "w").write(json.dumps(seen))
print(json.dumps({{"status": "SUCCESS", "response": "x", "structured_output": {{"verdict": "X"}}, "usage": {{"input_tokens": 9, "output_tokens": 2}}}}))
"""

CODEX = """#!{python}
import json, os, sys
a = sys.argv[1:]
prompt = sys.stdin.read()
open(os.environ["SEEN"], "w").write(json.dumps(dict(argv=a, prompt=prompt, keys=[k for k in ("OPENAI_API_KEY",) if k in os.environ])))
open(a[a.index("-o") + 1], "w").write("Plain answer.")
"""

OPENCODE = """#!{python}
import json, os, sys
a = sys.argv[1:]
prompt = sys.stdin.read()
files = [a[i + 1] for i, x in enumerate(a) if x == "--file"]
open(os.environ["SEEN"], "w").write(json.dumps(dict(argv=a, prompt=prompt, files=files, keys=[k for k in ("OPENAI_API_KEY", "GEMINI_API_KEY") if k in os.environ])))
print(json.dumps({{"type": "text", "part": {{"messageID": "m1", "text": "Plain answer."}}}}))
print(json.dumps({{"type": "step_finish", "part": {{"messageID": "m1", "cost": 0, "tokens": {{"input": 9, "output": 2, "reasoning": 0, "cache": {{"read": 0, "write": 0}}}}}}}}))
"""


@pytest.fixture
def clis(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()

    def put(name, body, **fmt):
        p = bin_ / name
        p.write_text(body.format(python=sys.executable, **fmt))
        p.chmod(p.stat().st_mode | stat.S_IXUSR)

    put("agy", AGY, left=0.5)
    put("codex", CODEX)
    put("opencode", OPENCODE)
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SEEN", str(tmp_path / "seen.json"))
    monkeypatch.setenv("GEMINI_API_KEY", "g-not-for-the-cli")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-the-cli")
    subscription.forget_allowance()
    yield put, tmp_path / "seen.json"
    subscription.forget_allowance()


def model(runtime, slug, **options):
    return Model(
        key=f"{slug}-x",
        runtime=runtime,
        name=slug,
        roles=("judge-vision",),
        vram_gb=0,
        options=dict(model=slug, **options),
    )


def test_agy_answers_a_judge_job_with_its_picture_in_the_workspace(clis, tmp_path):
    _, seen = clis
    img = tmp_path / "photo.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    h = subscription.load(model("agy-cli", "gemini-4-argon-medium", effort="high"), str(tmp_path))
    r = subscription.run(h, dict(prompt="Which is better?", image=str(img), schema={"type": "object"}))
    assert (r["json"], r["tokens_in"], r["provider"], r["cost_usd"]) == ({"verdict": "X"}, 9, "agy", 0.0)
    s = json.loads(seen.read_text())
    assert s["files"] == ["img0.png", "schema.json"] and s["keys"] == []  # the plan is billed, never an API key
    argv = s["argv"]
    assert argv[argv.index("--model") + 1] == "gemini-4-argon-medium" and argv[argv.index("--effort") + 1] == "high"


def test_codex_takes_the_prompt_on_stdin_and_a_low_allowance_stops_agy(clis, tmp_path, monkeypatch):
    put, seen = clis
    h = subscription.load(model("codex-cli", "gpt-6.1-sol", min_left=0), str(tmp_path))
    r = subscription.run(h, dict(prompt="Summarise this.", system="Be brief."))
    assert r["text"] == "Plain answer." and r["provider"] == "codex"
    s = json.loads(seen.read_text())
    assert s["prompt"].startswith("Be brief.") and "Summarise this." in s["prompt"] and s["keys"] == []
    assert s["argv"][s["argv"].index("-m") + 1] == "gpt-6.1-sol"

    put("agy", AGY, left=0.05)
    seen.unlink()
    a = subscription.load(model("agy-cli", "gemini-4-argon-medium"), str(tmp_path))
    with pytest.raises(RunError, match=r"Gemini 4 Argon 5h has 5% left"):
        subscription.run(a, dict(prompt="x"))
    assert not seen.exists()  # no model call was made


def test_opencode_takes_the_prompt_on_stdin_and_attaches_the_picture(clis, tmp_path):
    _, seen = clis
    img = tmp_path / "photo.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    h = subscription.load(model("opencode-cli", "opencode/deepseek-v4.1-flash-free"), str(tmp_path))
    r = subscription.run(h, dict(prompt="Summarise this.", system="Be brief.", image=str(img)))
    assert (r["text"], r["provider"], r["tokens_in"], r["tokens_out"]) == ("Plain answer.", "opencode", 9, 2)
    s = json.loads(seen.read_text())
    assert s["prompt"].startswith("Be brief.") and "Summarise this." in s["prompt"] and s["keys"] == []
    assert s["files"] == [str(img)]
    argv = s["argv"]
    assert (
        argv[:2] == ["run", "--archived"]
        and argv[argv.index("-m") + 1] == "opencode/deepseek-v4.1-flash-free"
        and argv[argv.index("--agent") + 1] == "plan"
        # no `-` argument: opencode run has no stdin sentinel (that is codex's convention); the piped stdin is the prompt
        and "-" not in argv
    )
