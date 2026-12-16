"""The diagram-arms-blind builder (scripts/evals/diagram_arms_blind.py): the spec as text for the judge, and an exported folder turned into
recorded outputs the `recorded` runtime replays, keyed by the brief's title."""

import importlib.util
import json
import os

from stratamodels import settings
from stratamodels.evals import metrics as M
from stratamodels.registry import Model
from stratamodels.runtimes import recorded

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
spec = importlib.util.spec_from_file_location(
    "diagramarms", os.path.join(ROOT, "scripts", "evals", "diagram_arms_blind.py")
)
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

BRIEF = {
    "title": "The gingerbread man runs away",
    "width": 860,
    "height": 460,
    "elements": [{"id": "man", "what": "a gingerbread man running to the right"}],
    "labels": [{"text": "Run!"}, "Stop"],
    "relations": [{"a": "man", "relation": "left_of", "b": "fox"}],
    "requirements": ["The man is the biggest figure"],
    "spec": {
        "intent": "A story page.",
        "facts": ["He has buttons."],
        "checks": [{"id": "hero", "look_for": "the man runs rightward", "fail_if": "he stands still", "weight": 3}],
    },
}
SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="4" height="4"/><circle r="2"/></svg>'


def test_the_spec_is_shown_as_plain_text_with_what_a_judge_looks_for():
    text = B.spec_text(BRIEF)
    assert text.splitlines()[0] == "The gingerbread man runs away  (860 x 460)"
    for part in (
        "Intent: A story page.",
        "Fact: He has buttons.",
        "- man: a gingerbread man running to the right",
        "Labels: Run!; Stop",
        "- man left of fox",
        "- The man is the biggest figure",
        "- the man runs rightward (fails if: he stands still)",
    ):
        assert part in text


def test_an_arm_is_recorded_by_title_and_a_brief_it_did_not_draw_has_no_record(tmp_path):
    export = tmp_path / "export"
    (export / "agent+om").mkdir(parents=True)
    (export / "agent+om" / "t3-gingerbread.svg").write_text(SVG)
    (export / "agent+om" / "t3-gingerbread.png").write_bytes(b"png")
    drawings = [
        {"brief": "t3-gingerbread", "seconds": 4.5, "fidelity": 0.8},
        {"brief": "t2-missing", "seconds": 1.0, "fidelity": 0.1, "met": False},
    ]
    briefs = {"t3-gingerbread": BRIEF, "t2-missing": {**BRIEF, "title": "Missing"}}
    records = B.arm_records(str(export), "agent+om", drawings, briefs, str(tmp_path / "data"))
    assert list(records) == ["The gingerbread man runs away"]
    out = records["The gingerbread man runs away"]
    assert out["shapes"] == 2
    assert out["fidelity"] == 0.8
    assert os.path.isfile(out["out"])
    assert B.slug("agent+om") == "agent-from-om"
    assert "agent-from-om" in out["out"]


def test_recorded_outputs_replay_by_prompt_and_score_by_fidelity(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", lambda: str(tmp_path))
    (tmp_path / "evals" / "recorded").mkdir(parents=True)
    rec = {"key": "The gingerbread man runs away", "output": {"fidelity": 0.8, "shapes": 2, "svg": SVG}}
    (tmp_path / "evals" / "recorded" / "diagram-arms-agent.jsonl").write_text(json.dumps(rec) + "\n")
    model = Model(
        key="diagram-arm-agent",
        runtime="recorded",
        name="x",
        roles=["svg-draw"],
        vram_gb=0.0,
        options={"file": "evals/recorded/diagram-arms-agent.jsonl", "by": "prompt"},
    )
    handle = recorded.load(model, str(tmp_path))
    out = recorded.run(handle, {"prompt": "The gingerbread man runs away"})
    assert out["fidelity"] == 0.8
    assert M._diagram_fidelity({}, out, None) == 0.8
    assert M._diagram_fidelity({}, {"shapes": 1}, None) == 0.0
    assert M._diagram_fidelity({}, None, "no record") == 0.0
