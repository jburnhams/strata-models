"""A model's thinking, returned with its answer and replayed when the client sends it back (`cloud.REASONING`, docs/reasoning.md)."""

import json
import threading
from types import SimpleNamespace

import pytest
from cloudfakes import FakeAnthropic, Post, key_file, ledger  # noqa: F401  (ledger: fixture)
from fastapi.testclient import TestClient

from stratamodels import settings
from stratamodels.registry import Model, Registry, Role
from stratamodels.runtimes import claude, cloud, gemini, groq, llama, meta, nim, opencodeapi, openrouter, sse, subq
from stratamodels.scheduler import Scheduler
from stratamodels.server.app import create_app

USER = {"role": "user", "content": "go"}
CALL = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a"}'}}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "text of a"}
TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}]
PRICE = dict(input=1.0, output=2.0)


def as_message(out):
    """The assistant message a client keeps: what the chat endpoint makes of a result."""
    calls = [
        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
        for c in out["tool_calls"]
    ]
    return {"role": "assistant", "content": out["text"], "tool_calls": calls, cloud.REASONING: out[cloud.REASONING]}


# ---- Claude


def claude_handle(*content, stop="tool_use"):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    reply = SimpleNamespace(model="claude-x", stop_reason=stop, content=list(content), usage=usage)
    m = SimpleNamespace(key="claude-x-api", options=dict(model="claude-x", price=PRICE))
    return claude.load(m, ".", client=FakeAnthropic(reply=reply))


def block(type, **fields):
    return SimpleNamespace(type=type, **fields)


THOUGHT = dict(type="thinking", thinking="look at a", signature="sig1")
HIDDEN = dict(type="redacted_thinking", data="opaque")


def test_claude_gets_its_blocks_back_in_its_own_order(ledger):  # noqa: F811
    settings.save(dict(claude_budget_usd=10.0))
    h = claude_handle(
        block(**THOUGHT),
        block("text", text="First. "),
        block(**HIDDEN),
        block("text", text="Then."),
        block("tool_use", id="c1", name="read", input={"path": "a"}),
    )
    out = claude.run(h, dict(messages=[USER], tools=TOOLS))
    history = [USER, json.loads(json.dumps(as_message(out))), RESULT]  # as a client stores it
    claude.run(h, dict(messages=history, tools=TOOLS))
    sent = h["client"].messages.created[-1]["messages"]
    assert sent[1]["content"] == [
        THOUGHT,
        {"type": "text", "text": "First. "},
        HIDDEN,
        {"type": "text", "text": "Then."},
        {"type": "tool_use", "id": "c1", "name": "read", "input": {"path": "a"}},
    ]
    # the ledger keeps the conversation and not the opaque data
    assert cloud.REASONING not in json.dumps(cloud.logged(cloud.parse(dict(messages=history))))


@pytest.mark.parametrize(
    "edit",
    [
        dict(content="Something else."),
        dict(tool_calls=[]),
        {cloud.REASONING: dict(provider="gemini", model="g", data="sig")},
        {cloud.REASONING: "nonsense"},
    ],
    ids=["text edited", "call removed", "another vendor's", "malformed"],
)
def test_claude_turn_that_is_not_what_claude_said_goes_without_thinking(edit):
    data = [THOUGHT, {"type": "text", "text": "ok"}, {"type": "tool_use", "call": 0}]
    turn = {"role": "assistant", "content": "ok", "tool_calls": [CALL]}
    turn[cloud.REASONING] = dict(provider="claude", model="claude-x", data=data)
    job = cloud.parse(dict(messages=[USER, turn]))
    assert claude._anthropic_messages(job["messages"], None, job)[0][1]["content"][0] == THOUGHT
    job = cloud.parse(dict(messages=[USER, {**turn, **edit}]))
    kinds = [b["type"] for b in claude._anthropic_messages(job["messages"], None, job)[0][1]["content"]]
    assert "thinking" not in kinds


def test_claude_answers_whose_thinking_cannot_be_returned_whole_return_none():
    text = block("text", text="ok")
    assert claude._reasoning([text]) is None  # nothing thought
    assert claude._reasoning([block("thinking", thinking="x", signature=""), text]) is None  # no signature
    assert claude._reasoning([block(**THOUGHT), block("server_tool_use", id="s"), text]) is None  # an unknown block


def test_no_cache_breakpoint_on_a_thinking_block():
    msgs = [{"role": "user", "content": []}, {"role": "assistant", "content": [dict(THOUGHT)]}]
    claude._mark_rolling_cache(msgs)
    assert msgs[1]["content"] == [THOUGHT]


# ---- Gemini


def test_gemini_text_signature_goes_back_on_the_text():
    cand = {"content": {"parts": [{"text": "hello"}, {"text": "", "thoughtSignature": "S"}]}}
    assert gemini.text_signature(cand) == "S"
    assert gemini.text_signature({"content": {"parts": [{"functionCall": {}, "thoughtSignature": "S"}]}}) is None
    turn = {"role": "assistant", "content": "hello", **cloud.reasoning_state("gemini", "g", "S")}
    contents = gemini.body(cloud.parse(dict(messages=[USER, turn, USER])))["contents"]
    assert contents[1]["parts"] == [{"text": "hello", "thoughtSignature": "S"}]
    contents = gemini.body(cloud.parse(dict(messages=[USER, {**turn, "content": ""}, USER])))["contents"]
    assert contents[1]["parts"] == [{"text": "", "thoughtSignature": "S"}]


def test_gemini_parallel_calls_go_back_as_they_came():
    """Only the first of several calls is signed. The others got the skip value, which Google says makes the model worse."""
    calls = [dict(CALL, thought_signature="S"), dict(CALL, id="c2"), dict(CALL, id="c3")]
    contents = gemini.body(cloud.parse(dict(messages=[USER, {"role": "assistant", "tool_calls": calls}])))["contents"]
    assert [p.get("thoughtSignature") for p in contents[1]["parts"]] == ["S", None, None]
    calls[0].pop("thought_signature")  # calls another model made: the check wants something on the first
    contents = gemini.body(cloud.parse(dict(messages=[USER, {"role": "assistant", "tool_calls": calls}])))["contents"]
    assert [p.get("thoughtSignature") for p in contents[1]["parts"]] == [gemini.SKIP_SIGNATURE, None, None]


# ---- the OpenAI-style vendors


def openai_reply(**message):
    msg = {"role": "assistant", "content": "", "tool_calls": [CALL], **message}
    return dict(
        model="m-served",
        choices=[dict(message=msg, finish_reason="tool_calls")],
        usage=dict(prompt_tokens=10, completion_tokens=5),
    )


DETAILS = [{"type": "reasoning.text", "text": "look at a", "signature": "s", "index": 0}]
VENDORS = [
    (opencodeapi, "OPENCODE_API_KEY", {}, {"reasoning_content": "look at a"}),
    (subq, "SUBQ_API_KEY", {"price": PRICE}, {"reasoning": "rt1.opaque"}),
    (openrouter, "OPENROUTER_API_KEY", {"price": PRICE}, {"reasoning_details": DETAILS}),
    (groq, "GROQ_API_KEY", {}, {"reasoning": "look at a"}),
]


@pytest.mark.parametrize(("rt", "name", "options", "field"), VENDORS, ids=lambda v: getattr(v, "__name__", None))
def test_an_openai_style_vendor_gets_its_field_back_and_no_one_elses(
    ledger,  # noqa: F811
    tmp_path,
    monkeypatch,
    rt,
    name,
    options,
    field,
):
    settings.save({k: 10.0 for k in settings.DEFAULTS if k.endswith("_budget_usd")})
    key_file(tmp_path, monkeypatch, **{name: "key-0123456789abcdef"})
    h = rt.load(SimpleNamespace(key="k", options=dict(model="m", **options)), "/m")
    post = Post(openai_reply(**field), openai_reply())
    out = rt.run(h, dict(messages=[USER], tools=TOOLS), post=post, sleep=lambda s: None)
    assert out[cloud.REASONING] == dict(provider=rt.PROVIDER, model="m", data=field)
    history = [USER, as_message(out), RESULT]
    second = rt.run(h, dict(messages=history, tools=TOOLS), post=post, sleep=lambda s: None)
    turn = next(m for m in post.calls[1][1]["messages"] if m["role"] == "assistant")
    assert {k: turn[k] for k in field} == field and cloud.REASONING not in turn
    assert cloud.REASONING not in second  # nothing thought, nothing returned
    # another model of the same vendor cannot use it
    other = next(m for m in rt_body(rt, {**h, "model": "m2"}, history) if m["role"] == "assistant")
    assert set(other) == {"role", "content", "tool_calls"}


def rt_body(rt, handle, history):
    module = rt if hasattr(rt, "body") else __import__("stratamodels.runtimes.openaicompat", fromlist=["body"])
    return module.body(handle, cloud.parse(dict(messages=history)))["messages"]


def test_runtimes_that_do_not_take_it_never_forward_it():
    turn = {"role": "assistant", "content": "ok", **cloud.reasoning_state("nim", "m", {"reasoning_content": "x"})}
    params = dict(messages=[USER, turn])
    h = dict(model="m", extra={}, effort=None)
    for msgs in (
        nim.body(h, cloud.parse(params))["messages"],
        meta.body(h, cloud.parse(params))["messages"],
        llama._chat_request(params)["messages"],
    ):
        assert msgs[-1] == {"role": "assistant", "content": "ok"}
    assert turn[cloud.REASONING]  # the caller's own messages are left alone


def chunk(finish=None, **delta):
    return "data", {"model": "m", "choices": [{"delta": delta, "finish_reason": finish}]}


def test_a_streamed_answers_thinking_is_put_back_together(monkeypatch):
    def stream(*chunks):
        monkeypatch.setattr(sse, "events", lambda *a: iter(chunks))
        return sse.openai_chat("https://x/v1", {}, {})["choices"][0]["message"]

    assert stream(chunk(reasoning_content="look "), chunk(reasoning_content="at a"), chunk("stop", content="ok")) == {
        "role": "assistant",
        "content": "ok",
        "reasoning_content": "look at a",
    }
    text = {"type": "reasoning.text", "index": 0}
    sealed = {"type": "reasoning.encrypted", "data": "D", "index": 1}
    msg = stream(
        chunk(reasoning="look ", reasoning_details=[{**text, "text": "look ", "signature": None}]),
        chunk(reasoning="at a", reasoning_details=[{**text, "text": "at a", "signature": "s"}]),
        chunk("stop", content="ok", reasoning_details=[sealed]),
    )
    assert msg["reasoning_details"] == [{**text, "text": "look at a", "signature": "s"}, sealed]
    assert cloud.openai_reasoning(msg) == {"reasoning_details": msg["reasoning_details"]}
    # half a thought is not sent on
    assert set(stream(chunk(reasoning_content="look "), chunk(content="ok"))) == {"role", "content"}


# ---- the chat endpoint


@pytest.mark.parametrize("streamed", [False, True])
def test_the_chat_endpoint_returns_the_field_and_takes_it_back(ledger, tmp_path, streamed):  # noqa: F811
    state = dict(provider="claude", model="claude-x", data=[THOUGHT])
    seen = []

    class Runtime:
        def load(self, model, models_dir):
            return {}

        def run(self, handle, params):
            seen.append(params["messages"])
            return {"text": "ok", "finish": "stop", "tokens_in": 1, "tokens_out": 1, cloud.REASONING: state}

        def unload(self, handle):
            return None

    reg = Registry(
        roles={"chat": Role(key="chat", model="fake-chat", description="chat")},
        models={"fake-chat": Model(key="fake-chat", runtime="fake", name="Fake", vram_gb=0.0, roles=["chat"])},
    )
    sched = Scheduler(ledger, reg, str(tmp_path), get_runtime=lambda _name: Runtime())
    client = TestClient(create_app(sched))
    done = threading.Event()

    def work():
        while not done.wait(0.01):
            sched.step()

    worker = threading.Thread(target=work)
    worker.start()
    try:
        turn = {"role": "assistant", "content": "ok", cloud.REASONING: state}
        r = client.post("/v1/chat/completions", json={"messages": [USER, turn, USER], "stream": streamed})
    finally:
        done.set()
        worker.join()
    if streamed:
        message = json.loads(r.text.split("\n\n")[0].removeprefix("data: "))["choices"][0]["delta"]
    else:
        message = r.json()["choices"][0]["message"]
    assert message[cloud.REASONING] == state
    assert seen == [[USER, turn, USER]]
