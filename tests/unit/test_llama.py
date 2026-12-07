"""The llama.cpp runtime (stratamodels.runtimes.llama) without the binary: files, presets, the request, a run against a fake server, start-up
failures; and the recorded runtime that replays outputs made elsewhere."""

import json
import os
import subprocess
import sys
import types

import pytest

from stratamodels import runtimes
from stratamodels.registry import Model
from stratamodels.runtimes import RunError, llama, recorded


class FakeProc:
    def __init__(self, cmd, exits=None, **kw):
        self.cmd, self.pid, self.returncode, self._exits, self.env = cmd, 4242, None, exits, kw.get("env")

    def poll(self):
        return self._exits

    def terminate(self):
        self.returncode = 0

    def wait(self, t=None):
        return 0

    def kill(self):
        pass


@pytest.fixture
def setup(tmp_path, monkeypatch):
    b = tmp_path / "bin" / "llama" / "llama-b1"
    b.mkdir(parents=True)
    (b / "llama-server").write_text("#!/bin/sh\n")
    (tmp_path / "bin" / "llama" / "cudart-x").mkdir()
    monkeypatch.delenv("STRATAMODELS_LLAMA_BIN", raising=False)
    monkeypatch.setenv("STRATAMODELS_DATA", str(tmp_path / "data"))
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repo, path, local_dir: os.path.join(local_dir, path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(llama, "_get", lambda url, timeout=5: (200, b"{}"))
    img = tmp_path / "a.jpg"
    img.write_bytes(b"\xff\xd8jpeg")
    monkeypatch.setattr(llama, "LIVE", set())
    return tmp_path, img


def model(**o):
    return Model(
        key="vl",
        runtime="llama-server",
        name="vl",
        roles=("vision-language",),
        vram_gb=7,
        options=dict(model="org/m-GGUF:m.gguf", mmproj="org/m-GGUF:mmproj.gguf", **o),
    )


def test_load_starts_the_server_with_its_files_and_libraries(setup):
    tmp, _ = setup
    procs = []
    h = llama.load(
        model(args=["--fit", "on"]), str(tmp), popen=lambda cmd, **kw: procs.append(FakeProc(cmd, **kw)) or procs[-1]
    )
    cmd = procs[0].cmd
    assert (
        cmd[0].endswith(os.path.join("llama-b1", "llama-server"))
        and cmd[cmd.index("-m") + 1].endswith(os.path.join("llama", "org--m-GGUF", "m.gguf"))
        and "--mmproj" in cmd
        and cmd[-2:] == ["--fit", "on"]
        and cmd[cmd.index("-c") + 1] == "8192"
        and cmd.index("--cache-ram") < cmd.index("--fit")  # before the model's own args, which win
        and cmd[cmd.index("--cache-ram") + 1] == str(llama.CACHE_RAM_MB)
    )
    assert "cudart-x" in procs[0].env["LD_LIBRARY_PATH"] and h["vision"] and h["url"].startswith("http://127.0.0.1:")
    llama.unload(h)
    assert h == {}


def test_servers_still_running_are_stopped_at_exit(setup):
    tmp, _ = setup
    procs = []

    class Stubborn(FakeProc):
        def wait(self, t=None):
            if not getattr(self, "killed", False):
                raise subprocess.TimeoutExpired(self.cmd, t)

        def kill(self):
            self.killed = True

    a = llama.load(model(), str(tmp), popen=lambda cmd, **kw: procs.append(FakeProc(cmd, **kw)) or procs[-1])
    llama.load(model(), str(tmp), popen=lambda cmd, **kw: procs.append(Stubborn(cmd, **kw)) or procs[-1])
    assert set(procs) == llama.LIVE
    llama.unload(a)
    assert {procs[1]} == llama.LIVE  # an unloaded server is no longer tracked
    llama.stop_all()
    assert set() == llama.LIVE and procs[1].killed  # one that ignores terminate is killed


def test_load_refuses_what_is_missing(setup, monkeypatch):
    tmp, _ = setup
    with pytest.raises(RunError, match="names no model"):
        llama.load(
            Model(key="x", runtime="llama-server", name="x", roles=(), vram_gb=1, options={}), str(tmp), popen=FakeProc
        )
    with pytest.raises(RunError, match="exited while loading"):
        llama.load(model(), str(tmp), popen=lambda cmd, **kw: FakeProc(cmd, exits=1))
    with pytest.raises(RunError, match="no such model file"):
        llama.fetch(str(tmp / "nope.gguf"), str(tmp))
    with pytest.raises(RunError, match="repo:path"):
        llama.fetch("nope", str(tmp))
    (tmp / "llama" / "org--m-GGUF").mkdir(parents=True)
    (tmp / "llama" / "org--m-GGUF" / "have.gguf").write_text("x")
    assert llama.fetch("org/m-GGUF:have.gguf", str(tmp)).endswith("have.gguf") and llama.fetch(
        str(tmp / "a.jpg"), str(tmp)
    ) == str(tmp / "a.jpg")

    def boom(*a, **k):
        raise OSError("offline")

    good = sys.modules["huggingface_hub"].hf_hub_download
    sys.modules["huggingface_hub"].hf_hub_download = boom
    with pytest.raises(RunError, match="could not fetch"):
        llama.fetch("org/m-GGUF:other.gguf", str(tmp))
    sys.modules["huggingface_hub"].hf_hub_download = good
    monkeypatch.setattr(llama, "_get", lambda url, timeout=5: (_ for _ in ()).throw(OSError("not yet")))
    with pytest.raises(RunError, match="did not answer"):
        llama.load(model(), str(tmp), popen=FakeProc, wait_s=0)
    monkeypatch.setenv("STRATAMODELS_LLAMA_BIN", str(tmp / "none"))
    with pytest.raises(RunError, match="not installed"):
        llama.load(model(), str(tmp), popen=FakeProc)


def test_requests_presets_and_refusals(setup):
    _, img = setup
    body, schema = llama.request(dict(image=str(img), preset="photo-describe-v1", context=dict(camera="NEX-5N")))
    text = body["messages"][0]["content"][-1]["text"]
    assert (
        "NEX-5N" in text
        and "{context}" not in text
        and schema["required"][0] == "caption"
        and body["response_format"]["json_schema"]["schema"] is schema
    )
    assert body["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,") and body[
        "chat_template_kwargs"
    ] == {"enable_thinking": False}
    # a text context goes in as it is (Tesseract's numbered lines), not as a JSON string with its line breaks escaped
    body, _ = llama.request(
        dict(image=str(img), preset="page-layout-fix-v1", context="1 b1 [0,0,9,9] PUNCH\n2 b2 [0,20,9,29] 17")
    )
    assert "PUNCH\n2 b2" in body["messages"][0]["content"][-1]["text"]
    body, schema = llama.request(dict(prompt="what is it?", system="be brief", schema=False, think=True, effort="low"))
    assert (
        schema is False
        and "response_format" not in body
        and body["messages"][0]["role"] == "system"
        and body["chat_template_kwargs"]["enable_thinking"]
    )
    body, _ = llama.request(dict(prompt="a cat on a mat", system_preset="image-prompt-bfl"))
    assert (
        body["messages"][0]["role"] == "system"
        and body["messages"][0]["content"].startswith("You are the prompt upsampler")
        and body["messages"][1]["content"][-1]["text"] == "a cat on a mat"
    )
    for name in (
        "image-prompt-simple",
        "image-prompt-structured",
        "image-prompt-photographer",
        "image-prompt-fewshot",
        "image-prompt-concise",
    ):
        assert llama.request(dict(prompt="x", system_preset=name))[0]["messages"][0]["content"]
    with pytest.raises(RunError, match="not both"):
        llama.request(dict(prompt="x", system="y", system_preset="image-prompt-bfl"))
    for p, msg in [
        (dict(prompt="x", colour=1), "unknown params"),
        (dict(), "give a prompt"),
        (dict(prompt="x", preset="photo-describe-v1"), "not both"),
        (dict(preset="nope"), "no preset"),
        (dict(preset="../x"), "no preset"),
        (dict(prompt="x", image="/no/such.jpg"), "no such image"),
        (dict(prompt="x", images="a.jpg"), "list of paths"),
    ]:
        with pytest.raises(RunError, match=msg):
            llama.request(p)

    import strata_models_client as sm

    seen_runs = []
    orig_run = sm.run
    sm.run = lambda role, params, app, **kw: seen_runs.append((role, params, app, kw)) or {}
    try:
        sm.summarise([{"source": "s", "text": "t"}], "app")
        sm.summarise([{"source": "s", "text": "t"}], "app", preset="summarise-v1", effort="medium")
    finally:
        sm.run = orig_run
    assert seen_runs[0][1]["preset"] == "summarise-v3-xml" and seen_runs[0][1]["effort"] == "low"
    assert seen_runs[1][1]["preset"] == "summarise-v1" and seen_runs[1][1]["effort"] == "medium"


def test_run_parses_the_answer_and_measures_vram(setup):
    tmp, img = setup
    h = llama.load(model(), str(tmp), popen=FakeProc)
    sent = []

    def post(url, body):
        sent.append(body)
        return dict(
            choices=[dict(message=dict(content='{"caption": "a dog"}'), finish_reason="stop")],
            usage=dict(prompt_tokens=900, completion_tokens=12),
        )

    probe = lambda: dict(processes=[dict(pid=4242, used_mb=7000.0), dict(pid=1, used_mb=50.0)])
    r = llama.run(h, dict(image=str(img), prompt="describe", schema={"type": "object"}), probe=probe, post=post)
    assert (
        r["json"] == {"caption": "a dog"}
        and r["tokens_in"] == 900
        and r["finish"] == "stop"
        and sent[0]["messages"][0]["content"][1]["text"] == "describe"
    )
    bad = lambda url, body: dict(choices=[dict(message=dict(content='{"capt'))], usage={})
    with pytest.raises(RunError, match="no JSON answer: it is not valid JSON"):
        llama.run(h, dict(prompt="x", schema={"type": "object"}), probe=lambda: None, post=bad)
    cut = lambda url, body: dict(
        choices=[dict(message=dict(content=""), finish_reason="length")], usage=dict(completion_tokens=8000)
    )
    with pytest.raises(RunError, match="ran out of tokens .finish length, 8000 tokens out"):
        llama.run(h, dict(prompt="x", schema={"type": "object"}), probe=lambda: None, post=cut)
    with pytest.raises(RunError, match="empty response: it ran out of tokens .finish length, 8000 tokens out"):
        llama.run(h, dict(prompt="x"), probe=lambda: None, post=cut)
    empty_stop = lambda url, body: dict(choices=[dict(message=dict(content="  "), finish_reason="stop")], usage={})
    with pytest.raises(RunError, match="empty response .finish stop"):
        llama.run(h, dict(prompt="x"), probe=lambda: None, post=empty_stop)
    assert "json" not in llama.run(h, dict(prompt="x"), probe=lambda: None, post=bad)
    h["vision"] = False
    with pytest.raises(RunError, match="no projector"):
        llama.run(h, dict(prompt="x", image=str(img)), post=post)


def test_chat_messages_and_tools_go_through_and_calls_come_back(setup):
    tmp, _ = setup
    h = llama.load(model(), str(tmp), popen=FakeProc)
    tool = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
    msgs = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "0", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
    ]
    sent = []

    def post(url, body):
        sent.append(body)
        call = {"id": "c1", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}
        return dict(
            choices=[
                dict(
                    message=dict(content=None, tool_calls=[call, {"function": {"name": "x", "arguments": "{bad"}}]),
                    finish_reason="tool_calls",
                )
            ],
            usage={},
        )

    r = llama.run(h, dict(system="s", messages=msgs, tools=[tool], tool_choice="auto"), probe=lambda: None, post=post)
    assert sent[0]["messages"][0] == {"role": "system", "content": "s"} and sent[0]["messages"][1:] == msgs
    assert sent[0]["tools"] == [tool] and sent[0]["tool_choice"] == "auto"
    assert r["tool_calls"] == [
        {"id": "c1", "name": "read", "arguments": {"path": "a.py"}},
        {"id": "", "name": "x", "arguments": {}},
    ]
    assert r["stop_reason"] == "tool_calls" and r["text"] == ""
    with pytest.raises(RunError, match="non-empty list"):
        llama.request(dict(messages=[]))
    with pytest.raises(RunError, match="need messages"):
        llama.request(dict(prompt="x", tools=[tool]))
    with pytest.raises(RunError, match="schema or offer tools"):
        llama.request(dict(messages=msgs, schema={"type": "object"}, tools=[tool]))
    body, _ = llama.request(dict(messages=msgs, schema={"type": "object"}, system_preset="image-prompt-bfl"))
    assert (
        body["response_format"]["json_schema"]["schema"] == {"type": "object"}
        and body["messages"][0]["role"] == "system"
    )
    with pytest.raises(RunError, match="not both"):
        llama.request(dict(messages=msgs, system="s", system_preset="image-prompt-bfl"))
    # a tool-only reply is not parsed as the final JSON answer, even when a schema was asked for
    call = {"id": "c", "function": {"name": "read", "arguments": "{}"}}
    only = lambda url, b: dict(
        choices=[dict(message=dict(content="", tool_calls=[call]), finish_reason="tool_calls")], usage={}
    )
    assert (
        llama.run(h, dict(messages=msgs, schema={"type": "object"}), probe=lambda: None, post=only)["tool_calls"][0][
            "name"
        ]
        == "read"
    )


def test_recordings_go_as_input_audio_after_the_pictures(setup):
    tmp, img = setup
    wav, mp3 = tmp / "a.wav", tmp / "b.mp3"
    wav.write_bytes(b"RIFFwav")
    mp3.write_bytes(b"ID3mp3")
    body, _ = llama.request(dict(prompt="which is cleaner?", image=str(img), audios=[str(wav), str(mp3)]))
    parts = body["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["image_url", "input_audio", "input_audio", "text"]
    assert parts[1]["input_audio"]["format"] == "wav" and parts[2]["input_audio"]["format"] == "mp3"
    assert llama.request(dict(prompt="x", audio=str(wav)))[0]["messages"][0]["content"][0]["type"] == "input_audio"
    flac = tmp / "c.flac"
    flac.write_bytes(b"fLaC")
    for p, msg in [
        (dict(prompt="x", audio=str(flac)), "WAV or MP3"),
        (dict(prompt="x", audio="/no/such.wav"), "no such recording"),
        (dict(prompt="x", audios=str(wav)), "list of paths"),
    ]:
        with pytest.raises(RunError, match=msg):
            llama.request(p)

    import strata_models_client as sm

    seen_runs = []
    orig_run = sm.run
    sm.run = lambda role, params, app, **kw: seen_runs.append((role, params, app, kw)) or {}
    try:
        sm.summarise([{"source": "s", "text": "t"}], "app")
        sm.summarise([{"source": "s", "text": "t"}], "app", preset="summarise-v1", effort="medium")
    finally:
        sm.run = orig_run
    assert seen_runs[0][1]["preset"] == "summarise-v3-xml" and seen_runs[0][1]["effort"] == "low"
    assert seen_runs[1][1]["preset"] == "summarise-v1" and seen_runs[1][1]["effort"] == "medium"
    h = llama.load(model(), str(tmp), popen=FakeProc)
    h["vision"] = False
    with pytest.raises(RunError, match="hear recordings"):
        llama.run(h, dict(prompt="x", audio=str(wav)), post=lambda url, body: {})


def test_post_reports_a_refusal(monkeypatch):
    import io
    import urllib.error

    def refuse(req, timeout):
        raise urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b"image too big"))

    monkeypatch.setattr(llama.urllib.request, "urlopen", refuse)
    with pytest.raises(RunError, match="refused the request \\(400\\): image too big"):
        llama._post("http://x", {})


def test_recorded_replays_by_key(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATAMODELS_DATA", str(tmp_path))
    (tmp_path / "r.jsonl").write_text(json.dumps(dict(key="/a.jpg", output=dict(json=dict(caption="x")))) + "\n\n")
    m = Model(
        key="sonnet", runtime="recorded", name="s", roles=("vision-language",), vram_gb=0, options=dict(file="r.jsonl")
    )
    h = recorded.load(m, str(tmp_path))
    assert recorded.run(h, dict(image="/a.jpg", preset="p")) == dict(
        json=dict(caption="x"), model="sonnet", recorded=True
    )
    with pytest.raises(RunError, match="nothing recorded"):
        recorded.run(h, dict(image="/b.jpg"))
    with pytest.raises(RunError, match="give image"):
        recorded.run(h, dict())
    with pytest.raises(RunError, match="names no file"):
        recorded.load(Model(key="s", runtime="recorded", name="s", roles=(), vram_gb=0), str(tmp_path))
    with pytest.raises(RunError, match="cannot read"):
        recorded.load(
            Model(key="s", runtime="recorded", name="s", roles=(), vram_gb=0, options=dict(file="none.jsonl")),
            str(tmp_path),
        )
    recorded.unload(h)
    assert h == {}


def test_recorded_can_match_on_several_params(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATAMODELS_DATA", str(tmp_path))
    key = json.dumps(["/a.wav", [1.0, 2.5]])
    (tmp_path / "r.jsonl").write_text(json.dumps(dict(key=key, output=dict(text="hi"))) + "\n")
    m = Model(
        key="f",
        runtime="recorded",
        name="f",
        roles=("transcribe",),
        vram_gb=0,
        options=dict(file="r.jsonl", by=["path", "clip"]),
    )
    h = recorded.load(m, str(tmp_path))
    assert recorded.run(h, dict(path="/a.wav", clip=[1.0, 2.5], language="en"))["text"] == "hi"
    with pytest.raises(RunError, match="nothing recorded"):
        recorded.run(h, dict(path="/a.wav"))  # the whole file is another key than a clip of it


def test_the_scene_preset_carries_the_scene_and_keeps_guesses_apart(setup):
    _, img = setup
    body, schema = llama.request(
        dict(
            images=[str(img), str(img)],
            preset="scene-describe-v2",
            context=dict(seconds=42.5, shots=3, speech="happy birthday"),
        )
    )
    content = body["messages"][0]["content"]
    assert [c["type"] for c in content] == ["image_url", "image_url", "text"]
    assert "happy birthday" in content[-1]["text"] and "{context}" not in content[-1]["text"]
    assert schema["required"] == [
        "summary", "observed", "inferred", "setting", "people", "children", "activity", "tags", "picture",
    ]  # fmt: skip
    assert schema["properties"]["inferred"]["items"]["required"] == ["guess", "because"]
    assert body["response_format"]["json_schema"]["schema"] is schema


def test_scene_describe_v4_writes_who_before_its_summary(setup):
    # A summary written before "who" kept the named people out of it ("a woman holds a baby"); the schema is the output's
    # grammar, so "who" comes first and the summary is written from it (2026-11-29, on a real tape: 5 of 6 named, against 0 of 6).
    _, img = setup
    people = [dict(name="Anna", frames=[1])]
    body, schema = llama.request(
        dict(images=[str(img)], preset="scene-describe-v4", context=dict(seconds=9.0, people=people))
    )
    assert list(schema["properties"])[:2] == ["who", "summary"]
    assert schema["required"][:2] == ["who", "summary"]
    text = body["messages"][0]["content"][-1]["text"]
    assert "Anna" in text and 'in "summary" as well' in text


def test_chapter_name_v2_names_the_people_its_scenes_name():
    scenes = [
        dict(
            start="0:00",
            seconds=40.0,
            summary="Anna holds the baby",
            who=[dict(person="Anna", does="holds the baby")],
        )
    ]
    body, schema = llama.request(dict(preset="chapter-name-v2", context=dict(scenes=scenes)))
    text = body["messages"][0]["content"][-1]["text"]
    assert (
        "Anna" in text
        and "Never name or identify real people" not in text
        and "Write about those people by name" in text
    )
    assert schema["required"] == ["title", "summary", "inferred", "tags", "mixed"]


def test_the_chapter_preset_is_text_only_and_keeps_guesses_apart():
    scenes = [
        dict(start="0:00", seconds=40.0, summary="children open presents", tags=["christmas"], speech="look at this")
    ]
    body, schema = llama.request(dict(preset="chapter-name-v1", context=dict(scenes=scenes)))
    content = body["messages"][0]["content"]
    assert [c["type"] for c in content] == ["text"]
    assert "children open presents" in content[-1]["text"] and "{context}" not in content[-1]["text"]
    assert schema["required"] == ["title", "summary", "inferred", "tags", "mixed"]
    assert schema["properties"]["inferred"]["items"]["required"] == ["guess", "because"]
    assert body["response_format"]["json_schema"]["schema"] is schema


def test_a_model_with_its_own_build_runs_that_binary_and_fetches_every_part(setup, monkeypatch):
    tmp, _ = setup
    own = tmp / "bin" / "llama" / "b2"
    own.mkdir()
    (own / "llama-server").write_text("#!/bin/sh\n")
    got = []
    monkeypatch.setattr(llama, "fetch", lambda ref, d: got.append(ref) or "/w/" + ref.partition(":")[2])
    m = model(build="b2")
    m.options["model"] = "org/m-GGUF:q/m-00001-of-00002.gguf"
    procs = []
    llama.unload(llama.load(m, str(tmp), popen=lambda cmd, **kw: procs.append(FakeProc(cmd, **kw)) or procs[-1]))
    cmd = procs[0].cmd
    assert cmd[0] == str(own / "llama-server") and cmd[cmd.index("-m") + 1] == "/w/q/m-00001-of-00002.gguf"
    assert got[:2] == ["org/m-GGUF:q/m-00001-of-00002.gguf", "org/m-GGUF:q/m-00002-of-00002.gguf"]
    assert llama.binary(str(tmp)).endswith(os.path.join("llama-b1", "llama-server"))  # the others do not move


def test_a_missing_build_is_named(setup):
    tmp, _ = setup
    with pytest.raises(RunError, match="b9"):
        llama.load(model(build="b9"), str(tmp))


def test_a_model_with_its_own_build_is_missing_only_what_it_needs(setup, monkeypatch):
    tmp, _ = setup
    monkeypatch.setenv("STRATAMODELS_MODELS", str(tmp))
    missing = {"llama-server": [runtimes.LLAMA_BINARY]}
    assert runtimes.missing_for(model(), missing) == [runtimes.LLAMA_BINARY]
    assert runtimes.missing_for(model(build="b2"), missing) == ["llama.cpp build b2"]
    (tmp / "bin" / "llama" / "b2").mkdir()
    (tmp / "bin" / "llama" / "b2" / "llama-server").write_text("")
    assert runtimes.missing_for(model(build="b2"), missing) == []
