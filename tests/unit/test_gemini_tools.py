"""Gemini tool calling (runtimes/gemini.py): a chat job's messages and tools become generateContent's contents, functionDeclarations and
functionCallingConfig; a function call in the answer comes back as the Claude runtime returns one, with the thought signature kept for the next turn."""

import json

import pytest

from stratamodels.runtimes import RunError, cloud, gemini

TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _job(**params):
    return cloud.parse(dict(params))


def test_tools_become_function_declarations_with_the_schema_unchanged():
    b = gemini.body(_job(messages=[{"role": "user", "content": "Weather in Leeds?"}], tools=[TOOL]))
    decl = b["tools"][0]["functionDeclarations"][0]
    assert decl["name"] == "get_weather" and decl["description"] == "Weather for a city"
    assert decl["parametersJsonSchema"] == TOOL["function"]["parameters"]
    assert b["toolConfig"] == {"functionCallingConfig": {"mode": "AUTO"}}


def test_tool_choice_maps_to_the_function_calling_mode():
    msgs = [{"role": "user", "content": "x"}]
    assert gemini.body(_job(messages=msgs, tools=[TOOL], tool_choice="none"))["toolConfig"] == {
        "functionCallingConfig": {"mode": "NONE"}
    }
    assert gemini.body(_job(messages=msgs, tools=[TOOL], tool_choice="required"))["toolConfig"] == {
        "functionCallingConfig": {"mode": "ANY"}
    }
    named = {"type": "function", "function": {"name": "get_weather"}}
    assert gemini.body(_job(messages=msgs, tools=[TOOL], tool_choice=named))["toolConfig"] == {
        "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["get_weather"]}
    }


def test_a_full_tool_round_trip_is_written_as_gemini_turns():
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Leeds?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": json.dumps({"city": "Leeds"})},
                    "thought_signature": "sig-1",
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "11C, rain"},
    ]
    b = gemini.body(_job(messages=msgs, tools=[TOOL], system="Use metric."))
    assert b["systemInstruction"] == {"parts": [{"text": "Use metric.\n\nBe brief."}]}
    user, model, result = b["contents"]
    assert user == {"role": "user", "parts": [{"text": "Weather in Leeds?"}]}
    assert model["role"] == "model"
    assert model["parts"] == [
        {"functionCall": {"name": "get_weather", "args": {"city": "Leeds"}}, "thoughtSignature": "sig-1"}
    ]
    assert result == {
        "role": "user",
        "parts": [{"functionResponse": {"name": "get_weather", "response": {"content": "11C, rain"}}}],
    }


def test_function_calls_in_an_answer_come_back_as_claude_returns_them():
    cand = {
        "content": {
            "parts": [
                {"text": "Checking. "},
                {"functionCall": {"name": "get_weather", "args": {"city": "Leeds"}}, "thoughtSignature": "sig-2"},
                {"functionCall": {"name": "get_time", "args": {}}},
            ]
        }
    }
    calls = gemini.tool_calls(cand)
    assert calls == [
        {"id": "call_1", "name": "get_weather", "arguments": {"city": "Leeds"}, "thought_signature": "sig-2"},
        {"id": "call_2", "name": "get_time", "arguments": {}},
    ]
    assert gemini.tool_calls({}) == [] and gemini.tool_calls({"content": {}}) == []


def test_a_plain_job_is_one_user_turn_as_before():
    b = gemini.body(_job(prompt="Hello", system="Be kind"))
    assert b["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]
    assert b["systemInstruction"] == {"parts": [{"text": "Be kind"}]} and "tools" not in b


def test_a_picture_in_a_chat_message_is_inline_data():
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]}]
    part = gemini.body(_job(messages=msgs))["contents"][0]["parts"][0]
    assert part == {"inline_data": {"mime_type": "image/png", "data": "QUJD"}}


def test_same_name_results_follow_the_order_of_the_calls_not_their_arrival():
    # Gemini pairs same-name calls with results by position, so a result that arrives first must still go second
    msgs = [
        {"role": "user", "content": "Weather in Leeds and Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "w", "arguments": '{"city": "Leeds"}'}},
                {"id": "c2", "type": "function", "function": {"name": "w", "arguments": '{"city": "Paris"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "Paris: sun"},
        {"role": "tool", "tool_call_id": "c1", "content": "Leeds: rain"},
    ]
    result = gemini._contents(msgs, None)[0][2]
    got = [p["functionResponse"]["response"]["content"] for p in result["parts"]]
    assert got == ["Leeds: rain", "Paris: sun"]


def test_a_prompt_job_with_tools_is_refused_before_the_provider_is_called():
    with pytest.raises(RunError, match="chat"):
        gemini.body(_job(prompt="hi", tools=[TOOL]))


def test_a_call_another_model_made_gets_the_documented_skip_signature():
    """A `free` group can answer one turn with another model and the next with Gemini 3, which refuses an unsigned function call."""
    msgs = [
        {"role": "user", "content": "Weather in Leeds?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": json.dumps({"city": "Leeds"})},
                },
                {
                    "id": "b",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": "{}"},
                    "thought_signature": "sig-9",
                },
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "11C"},
        {"role": "tool", "tool_call_id": "b", "content": "noon"},
    ]
    parts = gemini.body(_job(messages=msgs, tools=[TOOL]))["contents"][1]["parts"]
    assert parts[0]["thoughtSignature"] == gemini.SKIP_SIGNATURE  # no signature came with it: the documented fallback
    assert parts[1]["thoughtSignature"] == "sig-9"  # one Gemini signed keeps its own
