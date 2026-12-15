"""The judge-lesson role: its preset ships, takes the spec and the lesson as {context} and answers in the schema strata-agent's lesson gate reads."""

from stratamodels.registry import Registry
from stratamodels.runtimes import llama


def test_the_preset_takes_the_context_and_names_every_field_the_gate_reads():
    text, schema = llama.preset("lesson-judge-v1")
    assert "{context}" in text
    assert schema["required"] == ["claims", "contrasts", "examples", "teaches_skill", "problems", "verdict"]
    assert schema["properties"]["claims"]["items"]["properties"]["status"]["enum"] == [
        "supported",
        "unchecked",
        "contradicted",
    ]
    assert schema["properties"]["contrasts"]["items"]["required"] == ["claim", "wrong", "really_wrong"]
    for word in ("supported", "unchecked", "contradicted", "really_wrong", "held out"):
        assert word in text


def _objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from _objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from _objects(v)


def test_the_schema_is_closed_like_its_siblings_and_every_property_is_required():
    _, schema = llama.preset("lesson-judge-v1")
    objects = list(_objects(schema))
    assert len(objects) == 4  # the answer, a claim, a wrong version, an example
    for o in objects:
        assert o["additionalProperties"] is False
        assert sorted(o["required"]) == sorted(o["properties"])  # a supported claim cannot omit its passage
    assert schema["properties"]["verdict"]["enum"] == ["pass", "review", "fail"]
    assert schema["properties"]["teaches_skill"]["type"] == "boolean"


def test_the_role_resolves_to_a_model_that_serves_it():
    m = Registry.load().resolve("judge-lesson")
    assert "judge-lesson" in m.roles


def test_v2_reads_arguable_and_silly_wrong_versions_and_v1_stays_for_replays():
    text, schema = llama.preset("lesson-judge-v2")
    item = schema["properties"]["contrasts"]["items"]
    assert item["required"] == ["claim", "wrong", "really_wrong", "arguable", "silly", "note"]
    assert sorted(item["required"]) == sorted(item["properties"])
    assert "{context}" in text
    for word in ("arguable", "silly", "only silly wrong versions"):
        assert word in text
    assert "arguable" not in llama.preset("lesson-judge-v1")[1]["properties"]["contrasts"]["items"]["properties"]
