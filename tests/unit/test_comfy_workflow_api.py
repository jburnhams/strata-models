"""The ComfyUI UI-workflow -> API-format converter (scripts/evals/comfy_workflow_api.py): subgraph expansion, widget
slot alignment, reroute collapsing and name translation, on a synthetic workflow shaped like the LTX-2.5 one the
Colab candidates run (the real one is exercised against a live ComfyUI in the notebook's build; these tests pin the
rules the conversion rests on)."""

import importlib.util
import os

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
spec = importlib.util.spec_from_file_location("cwa", os.path.join(ROOT, "scripts", "evals", "comfy_workflow_api.py"))
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

CLASSES = {
    "Add": dict(widgets=[("a", False, None), ("seed", True, None), ("note", False, None)], sockets=["x", "out"]),
    "Mul": dict(widgets=[("k", False, None)], sockets=["x", "a", "out"]),
    "Out": dict(widgets=[("tag", False, None)], sockets=["in"]),
    # a class whose inputs the UI groups: 'values.a' in the workflow is the class's plain 'a'
    "Math": dict(widgets=[("expression", False, None)], sockets=["a", "b", "out"]),
}


def workflow():
    """One subgraph (a boundary socket input with fan-out, two boundary widget inputs, one boundary output), an
    instance of it (x wired from a top node, num and txt left as widgets), a top-level reroute, and a grouped-name
    input that must translate to the class's plain name."""
    sub = {
        "id": "SUB",
        "name": "sub",
        "inputs": [
            {"id": "i0", "name": "x", "type": "IMAGE"},
            {"id": "i1", "name": "num", "type": "INT"},
            {"id": "i2", "name": "txt", "type": "STRING"},
        ],
        "outputs": [{"id": "o0", "name": "out", "type": "IMAGE"}],
        "nodes": [
            {
                "id": 1,
                "type": "Add",
                "widgets_values": [99, 5, "fixed", "stale"],
                "inputs": [
                    {"name": "x", "link": 40},
                    {"name": "a", "link": 11, "widget": {"name": "a"}},
                    {"name": "seed", "widget": {"name": "seed"}, "link": None},
                    {"name": "out"},
                ],
            },
            {
                "id": 2,
                "type": "Mul",
                "widgets_values": [3],
                "inputs": [{"name": "x", "link": 41}, {"name": "a", "link": 12}, {"name": "out"}],
            },
        ],
        "links": [
            {"id": 11, "origin_id": -10, "origin_slot": 1, "target_id": 1, "target_slot": 1, "type": "INT"},
            {"id": 14, "origin_id": -10, "origin_slot": 2, "target_id": 1, "target_slot": 2, "type": "STRING"},
            {"id": 40, "origin_id": -10, "origin_slot": 0, "target_id": 1, "target_slot": 0, "type": "IMAGE"},
            {"id": 41, "origin_id": -10, "origin_slot": 0, "target_id": 2, "target_slot": 0, "type": "IMAGE"},
            {"id": 12, "origin_id": 1, "origin_slot": 1, "target_id": 2, "target_slot": 1, "type": "IMAGE"},
            {"id": 13, "origin_id": 2, "origin_slot": 2, "target_id": -20, "target_slot": 0, "type": "IMAGE"},
        ],
    }
    inst = {
        "id": 30,
        "type": "SUB",
        "widgets_values": [7, "hello"],
        "inputs": [
            {"name": "x", "type": "IMAGE", "link": 1},
            {"name": "num", "type": "INT", "widget": {"name": "num"}, "link": None},
            {"name": "txt", "type": "STRING", "widget": {"name": "txt"}, "link": None},
        ],
    }
    nodes = [
        {"id": 10, "type": "Add", "widgets_values": [1, 2, "fixed", "top"], "inputs": []},
        {"id": 20, "type": "Reroute", "inputs": [{"name": "", "link": 2}]},
        {"id": 21, "type": "Out", "widgets_values": ["via-reroute"], "inputs": [{"name": "in", "link": 3}]},
        {"id": 22, "type": "Out", "widgets_values": ["from-instance"], "inputs": [{"name": "in", "link": 5}]},
        {
            "id": 23,
            "type": "Math",
            "widgets_values": ["a / b"],
            "inputs": [
                {"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "link": 6},
                {"name": "b", "type": "FLOAT,INT,BOOLEAN", "link": 7},
                {"name": "out"},
            ],
        },
        {"id": 24, "type": "Out", "widgets_values": ["math-out"], "inputs": [{"name": "in", "link": 8}]},
        inst,
    ]
    links = [
        [1, 10, 1, 30, 0, "IMAGE"],  # top Add's socket 1 -> the instance's boundary x
        [2, 10, 1, 20, 0, "IMAGE"],  # top Add's socket 1 -> a reroute
        [3, 20, 0, 21, 0, "IMAGE"],  # the reroute -> Out 21
        [5, 30, 0, 22, 0, "IMAGE"],  # the instance's output -> Out 22 (rewired to the inner Mul)
        [6, 10, 1, 23, 0, "FLOAT"],  # the grouped-name input 'values.a' -> the class's plain 'a'
        [7, 10, 1, 23, 1, "FLOAT"],
        [8, 23, 2, 24, 0, "IMAGE"],
    ]
    return dict(nodes=nodes, links=links, definitions=dict(subgraphs=[sub]))


def convert():
    c = B.Converter(workflow(), CLASSES)
    c.run()
    return c.api()


def test_boundary_widgets_reach_the_inner_nodes_and_links_win_over_stale_values():
    api = convert()
    add = api["30.1"]["inputs"]  # the instance's num (7) and txt ("hello") land in the inner Add's converted inputs
    assert add["a"] == 7
    assert add["seed"] == "hello"  # a boundary injected into a converted widget input wins over the stale slot value
    assert add["note"] == "stale"  # a plain widget (never converted to an input) keeps its own value
    assert add["x"] == ["10", 1]  # the wired boundary socket: an edge, not a value


def test_a_boundary_with_fan_out_feeds_every_inner_consumer():
    api = convert()
    assert api["30.1"]["inputs"]["x"] == ["10", 1]
    assert api["30.2"]["inputs"]["x"] == ["10", 1]  # the same boundary, second consumer


def test_an_instance_output_is_rewired_to_its_inner_source():
    api = convert()
    assert api["22"]["inputs"]["in"] == ["30.2", 2]  # the link arrived at the instance, left from the Mul


def test_a_reroute_is_collapsed_to_its_source():
    api = convert()
    assert api["21"]["inputs"]["in"] == ["10", 1]


def test_a_grouped_ui_name_becomes_the_class_name():
    api = convert()
    assert api["23"]["inputs"]["a"] == ["10", 1]  # 'values.a' in the workflow, 'a' in the class
    assert api["23"]["inputs"]["expression"] == "a / b"


def test_plain_widget_values_follow_the_class_order():
    api = convert()
    assert api["10"]["inputs"]["a"] == 1 and api["10"]["inputs"]["seed"] == 2 and api["10"]["inputs"]["note"] == "top"


def test_ui_only_nodes_are_dropped():
    api = convert()
    assert "20" not in api  # the reroute
    assert all(n["class_type"] not in ("Note", "MarkdownNote") for n in api.values())
