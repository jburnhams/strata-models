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


def test_the_role_resolves_to_a_model_that_serves_it():
    m = Registry.load().resolve("judge-lesson")
    assert "judge-lesson" in m.roles
