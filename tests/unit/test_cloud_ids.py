from stratamodels.runtimes import cloud


def call(i, name="read"):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": "{}"}}


def history():
    return [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_0")]},
        {"role": "tool", "tool_call_id": "call_0", "content": "a"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_0"), call("call_1")]},
        {"role": "tool", "tool_call_id": "call_0", "content": "b"},
        {"role": "tool", "tool_call_id": "call_1", "content": "c"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_0")]},
        {"role": "tool", "tool_call_id": "call_0", "content": "d"},
    ]


def test_a_repeated_tool_call_id_is_renamed_with_its_results():
    out = cloud.unique_tool_ids(history())
    ids = [c["id"] for m in out for c in m.get("tool_calls") or []]
    assert ids == ["call_0", "call_0-1", "call_1", "call_0-2"]
    answers = [m["tool_call_id"] for m in out if m["role"] == "tool"]
    assert answers == ["call_0", "call_0-1", "call_1", "call_0-2"]
    assert history()[1] == out[1] and history()[3]["tool_calls"][0]["id"] == "call_0"  # the input is not changed


def test_a_history_without_repeats_is_returned_as_it_was():
    msgs = history()[:3]
    assert cloud.unique_tool_ids(msgs) is msgs


def test_parse_applies_it():
    job = cloud.parse(dict(messages=history()))
    assert [m["tool_call_id"] for m in job["messages"] if m["role"] == "tool"][-1] == "call_0-2"


def test_a_duplicate_inside_one_turn_pairs_each_result_with_its_own_call():
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_0"), call("call_0")]},
        {"role": "tool", "tool_call_id": "call_0", "content": "first"},
        {"role": "tool", "tool_call_id": "call_0", "content": "second"},
    ]
    out = cloud.unique_tool_ids(msgs)
    assert [c["id"] for c in out[1]["tool_calls"]] == ["call_0", "call_0-1"]
    assert [(m["tool_call_id"], m["content"]) for m in out[2:]] == [("call_0", "first"), ("call_0-1", "second")]


def test_a_new_id_never_meets_an_existing_one_and_uses_only_safe_characters():
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [call("call_0")]},
        {"role": "tool", "tool_call_id": "call_0", "content": "a"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_0"), call("call_0-1")]},
    ]
    ids = [c["id"] for m in cloud.unique_tool_ids(msgs) for c in m.get("tool_calls") or []]
    assert len(set(ids)) == 3 and all(__import__("re").fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids)
