"""Streamed model calls (runtimes/sse.py): putting chunks back together, cancelling a quiet stream, and keeping what is usable of it."""

import io
import json
import threading
import urllib.error
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from cloudfakes import FakeAnthropic, FakeStream, claude_reply, key_file, ledger  # noqa: F401  (ledger: fixture)

from stratamodels import spend
from stratamodels.runtimes import RunError, claude, cloud, gemini, llama, meta, nim, sse


class Response:
    """What urlopen returns: server-sent `events` (dicts, or raw bytes), then `end` (an exception to raise, or the stream's close)."""

    def __init__(self, *events, end=None, content_type="text/event-stream"):
        self.headers = {"content-type": content_type}
        self.lines = [e if isinstance(e, bytes) else f"data: {json.dumps(e)}\n".encode() for e in events]
        self.end = end

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def readline(self, limit=-1):
        if self.lines:
            return self.lines.pop(0)
        if self.end is not None:
            raise self.end
        return b""

    def read(self):
        return b"".join(self.lines)


@pytest.fixture
def serve(monkeypatch):
    """urlopen answers with the next of the scripted replies; the requests are kept."""
    seen = SimpleNamespace(replies=[], calls=[])

    def urlopen(req, timeout=None):
        seen.calls.append(SimpleNamespace(url=req.full_url, body=json.loads(req.data), timeout=timeout))
        r = seen.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r

    monkeypatch.setattr(sse.urllib.request, "urlopen", urlopen)
    return seen


def delta(content=None, calls=None, finish=None):
    d = {}
    if content:
        d["content"] = content
    if calls:
        d["tool_calls"] = calls
    return {"model": "muse", "choices": [{"index": 0, "delta": d, "finish_reason": finish}]}


def call(index, args, name=None, id=None):
    fn = {"arguments": args, **({"name": name} if name else {})}
    return {"index": index, "function": fn, **({"id": id} if id else {})}


USAGE = {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 7}}


def test_openai_stream_is_put_back_together(serve):
    serve.replies.append(
        Response(
            b": keep-alive\n",
            delta("Hel"),
            delta("lo", [call(0, '{"a":', "read", "c1")]),
            delta(calls=[call(0, "1}")], finish="tool_calls"),
            USAGE,
            b"data: [DONE]\n",
        )
    )
    r = sse.openai_chat("https://x/v1", {"model": "m"}, {}, idle_s=7)
    sent = serve.calls[0]
    assert sent.body["stream"] and sent.body["stream_options"] == {"include_usage": True} and sent.timeout == 7
    msg = r["choices"][0]["message"]
    assert msg["content"] == "Hello" and "cut" not in r and r["usage"]["completion_tokens"] == 7
    assert msg["tool_calls"] == [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"a":1}'}}]


def test_openai_stream_gone_quiet_keeps_text_and_whole_tool_calls(serve):
    serve.replies.append(
        Response(delta("part", [call(0, "{}", "ls", "a"), call(1, '{"p', "read", "b")]), end=TimeoutError())
    )
    r = sse.openai_chat("https://x/v1", {}, {}, idle_s=9)
    assert r["cut"] == "no data for 9 s" and r["choices"][0]["finish_reason"] == sse.CUT_FINISH
    assert [c["id"] for c in r["choices"][0]["message"]["tool_calls"]] == ["a"]


def test_openai_stream_other_endings(serve):
    serve.replies += [
        Response(delta("x", finish="stop"), end=TimeoutError()),  # only the usage after the answer was lost
        Response(delta("x")),  # closed early
        Response(delta("x"), end=ConnectionResetError("gone")),
        Response(b"data: {broken\n"),
        Response(b'{"choices": []}', content_type="application/json"),  # an endpoint that ignores `stream`
        TimeoutError(),
        urllib.error.URLError(TimeoutError()),
    ]
    assert "cut" not in sse.openai_chat("u://h", {}, {})
    assert "without a finish reason" in sse.openai_chat("u://h", {}, {})["cut"]
    assert "gone" in sse.openai_chat("u://h", {}, {})["cut"]
    assert "broke" in sse.openai_chat("u://h", {}, {})["cut"]
    assert sse.openai_chat("u://h", {}, {}) == {"choices": []}
    for _ in range(2):
        assert sse.openai_chat("u://h", {}, {})["cut"] == "no data for 180 s"


@pytest.mark.parametrize("end", [None, ConnectionResetError("hung up"), TimeoutError()])
def test_the_total_limit_interrupts_a_blocked_read(serve, end):
    """The read is stuck until the deadline hangs the socket up, which reads as the stream's end or an error."""
    hung = threading.Event()

    class Sock:
        def shutdown(self, how):
            hung.set()

    class Stuck(Response):
        fp = SimpleNamespace(raw=SimpleNamespace(_sock=Sock()))

        def readline(self, limit=-1):
            if self.lines:
                return self.lines.pop(0)
            assert hung.wait(5)
            return super().readline()

    serve.replies.append(Stuck(delta("x"), end=end))
    r = sse.openai_chat("u://h", {}, {}, total_s=0.05)
    assert r["cut"] == "still unfinished after 0.05 s" and r["choices"][0]["message"]["content"] == "x"


def test_a_line_too_long_is_cut_and_pictures_are_not_counted_as_text(serve, monkeypatch):
    monkeypatch.setattr(sse, "MAX_LINE", 10)
    serve.replies.append(Response(b"data: " + b"x" * 20))
    assert sse.openai_chat("u://h", {}, {})["cut"] == "a line longer than 10 bytes"
    big = "A" * 4_000_000
    for part in (
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{big}"}},
        {"type": "image", "source": {"data": big}},
        {"inline_data": {"data": big}},
    ):
        tin, tout = sse.estimate({"messages": [{"content": [part, {"type": "text", "text": "hello"}]}]}, "abcdefgh")
        assert sse.IMAGE_TOKENS < tin < sse.IMAGE_TOKENS + 40 and tout == 2


def test_failures_are_raised_as_cloud_post_raises_them(serve):
    http = urllib.error.HTTPError("u://h", 429, "slow", {"retry-after": "3"}, io.BytesIO(b"slow down"))
    serve.replies += [http, urllib.error.URLError("no route"), Response({"error": {"code": 503, "message": "busy"}})]
    with pytest.raises(cloud.HttpError) as e:
        sse.openai_chat("u://h", {}, {})
    assert (e.value.status, e.value.retry_after) == (429, 3.0)
    with pytest.raises(RunError, match="could not reach"):
        sse.openai_chat("u://h", {}, {})
    with pytest.raises(cloud.HttpError) as e:
        sse.openai_chat("u://h", {}, {})
    assert e.value.status == 503


def test_gemini_stream_is_merged(serve):
    def chunk(parts, finish=None, **extra):
        c = {"content": {"parts": parts}, **({"finishReason": finish} if finish else {})}
        return {"candidates": [c], **extra}

    serve.replies += [
        Response(
            chunk([{"text": "think", "thought": True}]),
            chunk([{"text": "He"}]),
            chunk([{"text": "llo"}, {"functionCall": {"name": "f", "args": {}}}], "STOP", modelVersion="g"),
        ),
        Response(chunk([{"text": "half"}]), end=TimeoutError()),
        Response({"promptFeedback": {"blockReason": "SAFETY"}}),
        Response({"error": {"message": "x"}}),
        Response(b"{}", content_type="application/json"),
    ]
    r = sse.gemini("https://g/models/m:generateContent", {}, {})
    assert serve.calls[0].url == "https://g/models/m:streamGenerateContent?alt=sse"
    assert [p.get("text") for p in r["candidates"][0]["content"]["parts"]] == ["think", "Hello", None]
    assert r["modelVersion"] == "g" and "cut" not in r
    r = sse.gemini("u://m:generateContent", {}, {}, idle_s=4)
    assert r["cut"] == "no data for 4 s" and r["candidates"][0]["finishReason"] == sse.CUT_FINISH
    assert "candidates" not in sse.gemini("u://m:generateContent", {}, {})
    with pytest.raises(cloud.HttpError):
        sse.gemini("u://m:generateContent", {}, {})
    assert sse.gemini("u://m:generateContent", {}, {}) == {}


def test_idle_timeout_and_usable():
    assert sse.idle_timeout(None) == sse.IDLE_S and sse.idle_timeout(None, 30) == 30 and sse.idle_timeout(0, 30) == 0
    for bad in ("soon", -1, sse.TOTAL_S + 1):
        with pytest.raises(RunError, match="idle_timeout"):
            sse.idle_timeout(bad)
    assert sse.usable("", [{"id": 1}]) and sse.usable("text") and sse.usable('{"a": 1}', schema={})
    assert not sse.usable("  ") and not sse.usable('{"a":', schema={"type": "object"})


def meta_handle():
    return dict(key="muse", model="muse", price={"input": 1.0, "output": 1.0}, effort="low", url="u://meta")


@pytest.fixture
def keyed(ledger, tmp_path, monkeypatch):  # noqa: F811
    key_file(tmp_path, monkeypatch, META_MODEL_API_KEY="k", NVIDIA_API_KEY="k", GEMINI_FREE_API_KEY="k")
    spend.settings.save({"meta_budget_usd": 5.0, "claude_budget_usd": 5.0})
    return ledger


def test_meta_keeps_a_usable_partial_answer_and_retries_a_useless_one(serve, keyed):
    serve.replies.append(Response(delta("half an answer"), end=TimeoutError()))
    out = meta.run(meta_handle(), dict(prompt="hi", idle_timeout=2))
    assert out["text"] == "half an answer" and out["partial"] and out["finish"] == sse.CUT_FINISH
    assert out["tokens_out"] > 0 and serve.calls[0].timeout == 2  # tokens estimated, not zero

    serve.replies += [TimeoutError(), Response(delta("ok", finish="stop"), USAGE)]
    assert meta.run(meta_handle(), dict(prompt="hi"))["text"] == "ok" and len(serve.calls) == 3

    serve.replies += [TimeoutError(), Response(delta('{"a'), end=TimeoutError())]
    with pytest.raises(sse.Stalled, match="nothing usable"):
        meta.run(meta_handle(), dict(prompt="hi", schema={"type": "object"}))
    assert len(serve.calls) == 5  # once more, then no more


def test_nim_gemini_and_llama_stream_too(serve, keyed):
    handle = dict(key="n", model="n", url="u://nim", extra={}, idle_timeout=11)
    serve.replies += [Response(delta("some"), end=TimeoutError()), TimeoutError(), TimeoutError()]
    assert nim.run(handle, dict(prompt="x"))["partial"] and serve.calls[0].timeout == 11
    with pytest.raises(sse.Stalled):
        nim.run(handle, dict(prompt="x"))

    g = dict(key="g", model="g", price=None, keys=["gemini-free"], effort=None)
    part = {"candidates": [{"content": {"parts": [{"text": "some"}]}}]}
    serve.replies += [Response(part, end=TimeoutError()), TimeoutError(), TimeoutError()]
    assert gemini.run(g, dict(prompt="x"))["partial"]
    with pytest.raises(sse.Stalled):
        gemini.run(g, dict(prompt="x"))

    h = dict(key="l", proc=SimpleNamespace(pid=1), url="u://llama")
    serve.replies += [Response(delta("some"), end=TimeoutError()), TimeoutError(), TimeoutError()]
    out = llama.run(h, dict(prompt="x"), probe=lambda: {})
    assert out["partial"] and serve.calls[-1].timeout == sse.LOCAL_IDLE_S
    with pytest.raises(sse.Stalled):
        llama.run(h, dict(prompt="x"), probe=lambda: {})
    serve.replies.append(urllib.error.HTTPError("u://llama", 400, "bad", {}, io.BytesIO(b"too long")))
    with pytest.raises(RunError, match="llama-server refused the request \\(400\\): too long"):
        llama.run(h, dict(prompt="x"), probe=lambda: {})


class Cutting(FakeAnthropic):
    """messages.stream cut by `error` after `whole` blocks of `reply`."""

    def __init__(self, reply, error, whole=0):
        super().__init__(reply=reply)
        self.messages.stream = lambda **kw: FakeStream(reply, error, whole)


def test_claude_stream_cut_short(keyed):
    reply = claude_reply(text="half", stop=None)
    reply.content.append(SimpleNamespace(type="tool_use", id="t", name="read", input={"p": 1}))
    handle = dict(key="c", model="claude-haiku-5-5", price={"input": 1.0, "output": 1.0}, effort=None)
    messages = dict(messages=[{"role": "user", "content": "hi"}])
    # the tool block never closed: only the text stands
    out = claude.run(dict(handle, client=Cutting(reply, httpx2.ReadTimeout("quiet"), whole=2)), messages)
    assert out["text"] == "half" and out["partial"] and out["tool_calls"] == []
    out = claude.run(dict(handle, client=Cutting(reply, httpx2.RemoteProtocolError("gone"), whole=3)), messages)
    assert [c["name"] for c in out["tool_calls"]] == ["read"]
    broke = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    out = claude.run(dict(handle, client=Cutting(reply, broke, whole=1)), messages)
    assert out["partial"] and out["text"] == "half"
    reply.content = []
    with pytest.raises(sse.Stalled):
        claude.run(dict(handle, client=Cutting(reply, httpx2.ReadTimeout("quiet"))), messages)
    with pytest.raises(KeyError):  # anything but the transport's own errors is a bug, not a stall
        claude.run(dict(handle, client=Cutting(reply, KeyError("bug"))), messages)


def test_claude_ending_without_a_stop_reason_is_partial_and_the_deadline_hangs_up(keyed, monkeypatch):
    reply = claude_reply(text="half", stop=None)
    reply.content.append(SimpleNamespace(type="tool_use", id="t", name="read", input={}))
    handle = dict(key="c", model="claude-haiku-5-5", price={"input": 1.0, "output": 1.0}, effort=None)
    messages = dict(messages=[{"role": "user", "content": "hi"}], idle_timeout=0)

    class Eof(FakeStream):
        def __iter__(self):  # a clean close with the tool block still open
            yield SimpleNamespace(type="content_block_stop", index=0)
            yield SimpleNamespace(type="content_block_stop", index=1)

    client = FakeAnthropic(reply=reply)
    client.messages.stream = lambda **kw: Eof(reply)
    asked = []
    client.with_options = lambda timeout: asked.append(timeout) or client
    out = claude.run(dict(handle, client=client), messages)
    assert out["partial"] and out["text"] == "half" and asked[0].read == sse.TOTAL_S

    hung = threading.Event()
    sock = SimpleNamespace(shutdown=lambda how: hung.set())

    class Pinging(FakeStream):
        response = SimpleNamespace(extensions={"network_stream": SimpleNamespace(get_extra_info=lambda k: sock)})

        def __iter__(self):
            yield SimpleNamespace(type="message_start")
            assert hung.wait(5)

    monkeypatch.setattr(sse, "TOTAL_S", 0.05)
    reply.content.pop()
    client.messages.stream = lambda **kw: Pinging(reply)
    out = claude.run(dict(handle, client=client), dict(messages=messages["messages"]) | {"idle_timeout": 0})
    assert out["partial"] and hung.is_set()


def test_claude_unreachable_before_the_stream_began_is_an_error_not_a_stall(keyed):
    handle = dict(key="c", model="claude-haiku-5-5", price={"input": 1.0, "output": 1.0}, effort=None)
    client = FakeAnthropic(
        error=anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    )
    with pytest.raises(RunError, match="could not reach the Claude API"):
        claude.run(dict(handle, client=client), dict(prompt="x"))
