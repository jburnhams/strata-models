"""Shared by the story eval builders (story_write.py, story_edit.py, story_judge.py, story_words.py).

The story specs, levels and loop code live in learning-research (exercises/stories/tools/story_loop.py); this loads them from a checkout:
env STORY_LOOP, default ~/code/github/learning-research/exercises/stories/tools/story_loop.py. Held-out briefs are added here."""

import importlib.util
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "client"))
LR = os.path.expanduser("~/code/github/learning-research")
LOOP = os.environ.get("STORY_LOOP", os.path.join(LR, "exercises/stories/tools/story_loop.py"))


def loop():
    spec = importlib.util.spec_from_file_location("story_loop", LOOP)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(LOOP))
    os.environ.setdefault("STORY_OUT", os.path.join(tempfile.gettempdir(), "story_loop_out"))
    spec.loader.exec_module(m)
    return m


def F(i, text, must):
    return dict(id=i, text=text, must_say=must)


HELD_OUT = {
    "kite-tree": dict(
        level="reception",
        words=["kit", "kite", "stick", "tree", "bird"],
        skills=["cause"],
        brief="Kit's kite gets stuck in a tree. A bird sits on it. Kit waves a stick and the bird flies away. The kite falls down.",
        facts=[
            F("k1", "Kit's kite is stuck in a tree.", ["tree"]),
            F("k2", "A bird sits on the kite.", ["bird"]),
            F("k3", "Kit waves a stick.", ["stick"]),
            F("k4", "The bird flies away.", ["fly", "flew", "flies"]),
            F("k5", "The kite falls down.", ["fell", "falls"]),
        ],
        mix="5 questions: a cause question (why the bird flew away), detail, gap, order, sequence of 3 cards",
    ),
    "soup-salt": dict(
        level="reception",
        words=["mina", "soup", "carrots", "salt", "spoon", "pot"],
        skills=["cause"],
        brief="Mina makes soup. She puts three carrots in the pot. She adds two spoons of salt. It is too salty, so she adds water.",
        facts=[
            F("s1", "Mina makes soup in a pot.", ["soup"]),
            F("s2", "She puts three carrots in the pot.", ["three carrots"]),
            F("s3", "She adds two spoons of salt.", ["two spoons"]),
            F("s4", "The soup is too salty.", ["salty"]),
            F("s5", "She adds water.", ["water"]),
        ],
        mix="5 questions: a counting detail (how many carrots), a cause question (why she added water), gap, order, sequence of 3 cards",
    ),
    "leaf-boat": dict(
        level="reception",
        words=["leaf", "boat", "stone", "float", "floats", "sink", "sinks", "puddle", "tom"],
        skills=["cause"],
        brief="Tom puts a leaf boat on the puddle. It floats. He puts a stone on the boat. The boat sinks, because the stone is heavy.",
        facts=[
            F("l1", "Tom puts a leaf boat on a puddle.", ["leaf"]),
            F("l2", "The leaf boat floats.", ["float"]),
            F("l3", "Tom puts a stone on the boat.", ["stone"]),
            F("l4", "The boat sinks.", ["sink"]),
            F("l5", "The stone is heavy.", ["heavy"]),
        ],
        mix="5 questions: a cause question (why the boat sank), detail, gap, order, sequence of 3 cards",
    ),
    "bus-stop": dict(
        level="year1",
        words=["bus", "driver", "stop", "ticket", "lost", "ella", "gran", "road", "wave"],
        skills=["inference"],
        brief="Ella waits at the bus stop with Gran. The bus is late. The driver says sorry and lets them on for free. Ella waves goodbye to the driver at the end.",
        facts=[
            F("b1", "Ella waits at the bus stop with Gran.", ["bus stop"]),
            F("b2", "The bus is late.", ["late"]),
            F("b3", "The driver says sorry.", ["sorry"]),
            F("b4", "The driver lets them on for free.", ["free"]),
            F("b5", "Ella waves goodbye.", ["wave"]),
        ],
        mix="5 or 6 questions: detail, an inference question (why the driver said sorry), gap, order, sequence of 4 cards",
    ),
    "sock-hunt": dict(
        level="reception",
        words=["mo", "sock", "socks", "bed", "bin", "bag", "hunt", "found", "find"],
        skills=["order"],
        brief="Mo hunts for a sock. It is not under the bed. It is not in the bin. It is in the bag.",
        facts=[
            F("h1", "Mo hunts for a sock.", ["sock"]),
            F("h2", "It is not under the bed.", ["bed"]),
            F("h3", "It is not in the bin.", ["bin"]),
            F("h4", "It is in the bag.", ["bag"]),
        ],
        mix="5 questions: where it was, where it was not, gap, order (the bed or the bin first), sequence of 3 cards",
    ),
    "moon-walk": dict(
        level="year1",
        words=["jess", "dad", "moon", "night", "walk", "torch", "owl", "hoots", "hooted", "dark"],
        skills=["cause"],
        brief="Jess and Dad go for a walk at night. It is dark, so Dad has a torch. An owl hoots in a tree. Jess looks up at the moon.",
        facts=[
            F("m1", "Jess and Dad go for a walk at night.", ["night"]),
            F("m2", "It is dark.", ["dark"]),
            F("m3", "Dad has a torch.", ["torch"]),
            F("m4", "An owl hoots in a tree.", ["owl"]),
            F("m5", "Jess looks up at the moon.", ["moon"]),
        ],
        mix="5 questions: a cause question (why Dad had a torch), detail, gap, order, sequence of 3 cards",
    ),
}


def all_specs():
    """{id: (story def, held_out)} for the 13 trial stories and the held-out briefs."""
    m = loop()
    out = {k: (v, False) for k, v in m.STORIES.items()}
    for k, v in HELD_OUT.items():
        out[k] = (v, True)
    return m, out


def ref_spec(m, st):
    """The spec as a program sees it (the model's spec plus the checks' own settings)."""
    spec = m.spec_for(st, False)
    # underscore names are the checks' own settings: stories.public_spec keeps them from every model
    spec["_required_kinds"] = ["detail", "gap", "order", "sequence"]
    spec["_story_words"] = sorted(set(st.get("words", [])))
    spec["_word_score_target"] = m.LEVELS[st["level"]]["score_target"]
    return spec
