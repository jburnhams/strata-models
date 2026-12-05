"""The Pangram MCP runtime (runtimes/pangram.py) with the MCP client faked at its tool-call boundary."""

from types import SimpleNamespace

import pytest

from stratamodels import runtimes, spend
from stratamodels.runtimes import RunError, pangram


class FakeClient:
    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.calls = []

    def call_tool(self, name, arguments=None, **kw):
        self.calls.append((name, arguments))
        if self.error:
            raise self.error
        return self.reply


def model(**options):
    return SimpleNamespace(key="pangram-detect", options=options)


def test_registered_as_a_runtime_with_no_local_needs():
    assert runtimes.get("pangram-mcp") is pangram
    assert runtimes.NEEDS["pangram-mcp"] == ()
    assert spend.PROVIDERS["pangram"]["budgeted"] is False


def test_load_needs_a_token_file_or_says_how_to_sign_in(tmp_path):
    with pytest.raises(RunError, match="no Pangram sign-in"):
        pangram.load(model(tokens=str(tmp_path / "missing.json")), str(tmp_path))


def test_load_refuses_an_unknown_tool(tmp_path):
    with pytest.raises(RunError, match="unknown Pangram tool"):
        pangram.load(model(tool="delete_everything"), str(tmp_path), client=FakeClient())


def test_run_calls_check_for_ai_and_returns_its_answer(monkeypatch):
    client = FakeClient(reply={"content": [{"type": "text", "text": '{"ai": 0.97}'}], "isError": False})
    monkeypatch.setattr(spend, "record", lambda *a, **k: None)
    monkeypatch.setattr(spend, "reserve", lambda *a, **k: None)
    handle = pangram.load(model(model="pangram-4.1"), "", client=client)
    out = pangram.run(handle, {"text": "Some text to check."})
    assert client.calls == [("check_for_ai", {"text": "Some text to check.", "model": "pangram-4.1"})]
    assert out["json"] == {"ai": 0.97} and out["text"] == '{"ai": 0.97}' and out["cost_usd"] == 0.0


def test_run_keeps_non_json_answers_as_text(monkeypatch):
    client = FakeClient(reply={"content": [{"type": "text", "text": "Likely AI."}], "isError": False})
    monkeypatch.setattr(spend, "record", lambda *a, **k: None)
    monkeypatch.setattr(spend, "reserve", lambda *a, **k: None)
    out = pangram.run(pangram.load(model(), "", client=client), {"text": "x"})
    assert out["json"] is None and out["text"] == "Likely AI."


def test_run_rejects_bad_params_before_calling(monkeypatch):
    client = FakeClient(reply={"content": [], "isError": False})
    handle = pangram.load(model(), "", client=client)
    with pytest.raises(RunError, match="give the text"):
        pangram.run(handle, {"text": "  "})
    with pytest.raises(RunError, match="unknown params"):
        pangram.run(handle, {"text": "x", "schema": {}})
    assert client.calls == []


def test_a_failed_call_is_a_job_error_with_the_reason(monkeypatch):
    monkeypatch.setattr(spend, "record", lambda *a, **k: None)
    monkeypatch.setattr(spend, "reserve", lambda *a, **k: None)
    handle = pangram.load(model(), "", client=FakeClient(error=RuntimeError("402 no credits")))
    with pytest.raises(RunError, match="402 no credits"):
        pangram.run(handle, {"text": "x"})


def test_a_tool_error_answer_is_a_job_error(monkeypatch):
    monkeypatch.setattr(spend, "record", lambda *a, **k: None)
    monkeypatch.setattr(spend, "reserve", lambda *a, **k: None)
    client = FakeClient(reply={"content": [{"type": "text", "text": "insufficient credits"}], "isError": True})
    with pytest.raises(RunError, match="insufficient credits"):
        pangram.run(pangram.load(model(), "", client=client), {"text": "x"})


def test_load_builds_the_real_client_from_a_token_file_without_calling_out(tmp_path):
    from strata_python.mcp import McpHttpClient

    tokens = tmp_path / "tokens.json"
    tokens.write_text('{"access_token": "t", "token_type": "Bearer", "expires_at": null}')
    handle = pangram.load(model(tokens=str(tokens)), str(tmp_path))
    assert isinstance(handle["client"], McpHttpClient) and handle["client"].auth is not None
    pangram.unload(handle)
    assert handle == {}


def test_a_sign_in_is_never_attempted_by_the_service():
    with pytest.raises(RunError, match="cannot do"):
        pangram._no_sign_in("https://example.invalid/authorize")
