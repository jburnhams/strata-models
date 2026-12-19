"""The diagram-arms-blind builder (scripts/evals/diagram_arms_blind.py): the spec as text for the judge, and an exported folder turned into
recorded outputs the `recorded` runtime replays, keyed by the brief's title."""

import importlib.util
import json
import os
import sys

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


def test_every_candidate_of_the_spec_has_its_model_and_the_file_the_builder_writes(tmp_path, monkeypatch):
    import tomllib

    with open(os.path.join(ROOT, "evals", "specs", "diagram-arms-blind.toml"), "rb") as f:
        eval_spec = tomllib.load(f)
    with open(os.path.join(ROOT, "src", "stratamodels", "models.toml"), "rb") as f:
        models = tomllib.load(f)["models"]
    names = [c["name"] for c in eval_spec["candidates"]]
    assert len(names) == 26
    assert eval_spec["decision"]["baseline"] in names
    # the arm labels strata-agent's `diagram-export` gives its folders (diagrams/export.py `label`)
    labels = [
        "agent",
        "agent+svgthinker-7b",
        "agent+omnisvg-4b",
        "specialist-svgthinker-7b",
        "specialist-introsvg-7b",
        "specialist-svgen-coder-7b",
        "specialist-internsvg-8b",
        "specialist-omnisvg-4b",
        "agent-haiku",
        "agent+layout-claude-haiku-5-5-api",
        "agent+layout-claude-haiku-5-5-api-svgdraw-svgthinker-7b",
        "agent+svgthinker-7b-haiku",
        "agent-overview-in-brief",
        "agent-gold-layout",
        "agent+parts-svgthinker",
        "agent+parts-agent",
        "agent+parts-full",
        "agent+gold-haiku",
        "agent+gold-svgthinker",
    ]
    starts = [
        "start-layout-sketch",
        "start-layout-svgthinker",
        "start-parts-svgthinker",
        "start-parts-agent",
        "start-parts-full",
        "start-gold-haiku",
        "start-gold-svgthinker",
    ]  # the intermediate picture of the arms that began from a layout, from parts or from a gold drawing
    assert sorted([B.slug(x) for x in labels] + starts) == sorted(names)
    for c in eval_spec["candidates"]:
        model = models[c["model"]]
        assert model["runtime"] == "recorded"
        assert model["options"] == {"file": f"evals/recorded/diagram-arms-{c['name']}.jsonl", "by": "prompt"}

    export = tmp_path / "export"
    drawings = []
    for label in labels:
        (export / label).mkdir(parents=True)
        (export / label / "t3-gingerbread.svg").write_text(SVG)
        (export / label / "t3-gingerbread.png").write_bytes(b"png")
        before = (
            [{"role": "layout", "model": "m", "sent": "s", "answer": "a"}]
            if "layout" in label or "parts" in label
            else []
        )
        started = (
            any(k in label for k in ("layout", "parts", "gold-haiku", "gold-svgthinker"))
            and label != "agent-gold-layout"
        )
        if started:
            (export / label / "t3-gingerbread.start.svg").write_text(SVG)
            (export / label / "t3-gingerbread.start.png").write_bytes(b"png")
        drawings.append(
            {
                "arm": label,
                "brief": "t3-gingerbread",
                "seconds": 1.0,
                "fidelity": 0.5,
                "start": started,
                "before": before,
            }
        )
    (export / "manifest.json").write_text(json.dumps({"briefs": {"t3-gingerbread": BRIEF}, "drawings": drawings}))
    data = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", lambda: str(data))
    monkeypatch.setattr(sys, "argv", ["diagram_arms_blind.py", "--export", str(export)])
    B.main()
    for c in eval_spec["candidates"]:
        written = data / "evals" / "recorded" / f"diagram-arms-{c['name']}.jsonl"
        assert json.loads(written.read_text().splitlines()[0])["key"] == "The gingerbread man runs away"
    assert (data / "evals" / "datasets" / "diagram-arms-blind.jsonl").is_file()
    # the layout arm carries the steps before the author's turn, and its start is a candidate of its own with no score or time
    final = json.loads((data / "evals" / "recorded" / "diagram-arms-agent-from-layout-sketch.jsonl").read_text())[
        "output"
    ]
    assert final["pipeline"][0]["role"] == "layout"
    assert final["pipeline"][-1]["role"] == "start" and os.path.isfile(
        final["pipeline"][-1]["image"]
    )  # the start picture shows under the steps
    gold = json.loads((data / "evals" / "recorded" / "diagram-arms-agent-from-gold-haiku.jsonl").read_text())["output"]
    assert [s["role"] for s in gold["pipeline"]] == [
        "start"
    ]  # no steps before it, but its start picture is still shown
    start = json.loads((data / "evals" / "recorded" / "diagram-arms-start-layout-sketch.jsonl").read_text())["output"]
    assert start["fidelity"] is None and start["seconds"] is None and "pipeline" not in start


def test_a_drawing_that_is_cut_off_or_draws_nothing_is_not_valid_and_unknown_time_is_not_instant(tmp_path):
    export = tmp_path / "export"
    (export / "agent").mkdir(parents=True)
    for stem, svg in (("a", "<svg><rect/>"), ("b", "<svg></svg>")):
        (export / "agent" / f"{stem}.svg").write_text(svg)
        (export / "agent" / f"{stem}.png").write_bytes(b"png")
    briefs = {"a": {**BRIEF, "title": "A"}, "b": {**BRIEF, "title": "B"}}
    got = B.arm_records(str(export), "agent", [{"brief": "a"}, {"brief": "b"}], briefs, str(tmp_path / "data"))
    assert got["A"]["valid"] is False
    assert got["A"]["complete"] is False
    assert got["B"]["valid"] is False
    assert got["B"]["complete"] is True
    assert got["A"]["seconds"] is None


def test_every_recorded_diagram_arm_has_a_size_group_in_the_tags_the_model_config_is_seeded_from():
    """A request for any model needs a size group, a recorded one included: the table is seeded from these tags (`modelconfig.seed`)."""
    import tomllib

    from stratamodels import routing
    from stratamodels.registry import Registry

    with open(os.path.join(ROOT, "evals", "specs", "diagram-arms-blind.toml"), "rb") as f:
        names = [c["model"] for c in tomllib.load(f)["candidates"]]
    tags = routing.model_tags(routing.Catalogue.load(), Registry.load())
    assert names
    for key in names:
        assert tags[key]["size"] == "small", key
