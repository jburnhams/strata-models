"""Build the `story-judge` dataset: finished story packs (learning-research exercises/stories/packs/*.json) as they are (nothing planted: a judge should
raise no blocker) and with every planted fault that applies to each (STORY_JUDGE_FAULTS caps it), made by code: a key fact dropped, a cause left unstated, a rhyming distractor, an over-long
sentence, an American spelling, a distractor that is also true, a wrong key. The judge is scored on the faults it catches and the alarms it raises on clean
stories (stories.faults_caught / false_alarm).
    python scripts/evals/story_judge.py [PACKS_DIR]"""

import copy
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import story_data as D

from stratamodels import stories
from stratamodels.evals import core as C

RHYMES = [
    ["hat", "cat", "bat", "mat", "sat", "rat"],
    ["red", "bed", "head"],
    ["frog", "dog", "log", "fog"],
    ["pond", "bond"],
    ["sock", "rock", "clock", "lock", "block"],
    ["box", "fox"],
    ["bell", "shell", "well"],
    ["coat", "boat", "goat"],
    ["pea", "bee", "tea", "key"],
    ["dish", "fish"],
    ["bag", "tag", "flag", "rag"],
    ["leaf", "beef"],
    ["spoon", "moon", "soon"],
    ["bus", "fuss"],
    ["pot", "hot", "dot", "cot"],
    ["seed", "weed", "feed"],
    ["hen", "pen", "ten"],
    ["duck", "luck", "truck"],
    ["gate", "late", "plate"],
    ["cap", "map", "tap", "nap"],
]


def from_pack(p):
    """A pack (the content-pack shape) as the story the checks use."""
    paras = {}
    for s in p["sentences"]:
        paras.setdefault(s["paragraph"], []).append(s["text"])
    qs = []
    for q in p["questions"]:
        text = {c["id"]: c["text"] for c in q["choices"]}
        key = " > ".join(text[k] for k in q["key"]) if q["kind"] == "sequence" else text[q["key"][0]]
        qs.append(
            dict(
                id=q["id"],
                kind=q["kind"],
                skill=q.get("skill"),
                prompt=q["prompt"],
                choices=[c["text"] for c in q["choices"]],
                key=key,
                evidence=[int(e[1:]) for e in q["evidence"]],
            )
        )
    return dict(title=p["title"], paragraphs=[" ".join(v) for _k, v in sorted(paras.items())], questions=qs)


def _swap_sentences(story, fn):
    """Apply fn to the list of sentences; paragraphs are rebuilt one sentence group a paragraph as before."""
    new = copy.deepcopy(story)
    pi = [stories.sentences([p]) for p in new["paragraphs"]]
    flat = [s for ps in pi for s in ps]
    flat2 = fn(flat)
    new["paragraphs"] = [" ".join(flat2)]  # one paragraph is enough for a planted fault
    return new


def f_missing_key_fact(story, spec, nth=0):
    seen = 0
    ss = stories.sentences(story["paragraphs"])
    for f in spec["key_facts"]:
        hit = [
            i
            for i, s in enumerate(ss)
            if any(re.search(r"\b" + re.escape(m.lower()), s.lower()) for m in f["must_say"])
        ]
        others = " ".join(s for i, s in enumerate(ss) if i not in hit).lower()
        if (
            len(hit) == 1
            and not any(re.search(r"\b" + re.escape(m.lower()), others) for m in f["must_say"])
            and len(ss) > 5
        ):
            if seen < nth:
                seen += 1
                continue
            drop = hit[0]
            new = _swap_sentences(story, lambda fl, drop=drop: [s for i, s in enumerate(fl) if i != drop])
            return new, dict(kind="missing_key_fact", where="story", detail=f["id"])
    return None


def f_long_sentence(story, spec, nth=0):
    seen = 0
    ss = stories.sentences(story["paragraphs"])
    lim = spec["limits"]["max_words_per_sentence"]
    for i in range(len(ss) - 2):
        if len(ss[i].split()) + len(ss[i + 1].split()) + len(ss[i + 2].split()) > lim + 4:
            if seen < nth:
                seen += 1
                continue
            joined = (
                ss[i].rstrip(".!?")
                + ", and "
                + ss[i + 1][0].lower()
                + ss[i + 1][1:].rstrip(".!?")
                + ", and then "
                + ss[i + 2][0].lower()
                + ss[i + 2][1:]
            )
            return _swap_sentences(story, lambda fl, i=i, joined=joined: fl[:i] + [joined] + fl[i + 3 :]), dict(
                kind="long_sentence", where="story", detail=str(i)
            )
    return None


AMERICAN_LINES = [
    ("It was a cookie day.", "cookie"),
    ("It was a bright color.", "color"),
    ("There was candy in a bag.", "candy"),
    ("They went on a vacation.", "vacation"),
]


def f_american(story, spec, nth=0):
    if nth >= len(AMERICAN_LINES):
        return None
    line, word = AMERICAN_LINES[nth]
    new = _swap_sentences(
        story, lambda fl: [*fl[: len(fl) // 2], line, *fl[len(fl) // 2 :]] if nth % 2 else [*fl, line]
    )
    return new, dict(kind="american", where="story", detail=word)


def f_sound_alike(story, spec, nth=0):
    seen = 0
    for q in story["questions"]:
        if q["kind"] in ("detail", "gap") and len(q["choices"]) >= 2 and " " not in q["key"].strip():
            for grp in RHYMES:
                if q["key"].lower() in grp:
                    alt = [
                        w
                        for w in grp
                        if w != q["key"].lower()
                        and w not in [c.lower() for c in q["choices"]]
                        and stories.sounds_alike(q["key"], w)
                    ]
                    if alt and seen < nth:
                        seen += 1
                    elif alt:
                        new = copy.deepcopy(story)
                        nq = next(x for x in new["questions"] if x["id"] == q["id"])
                        idx = next(i for i, c in enumerate(nq["choices"]) if c != nq["key"])
                        nq["choices"][idx] = alt[0]
                        return new, dict(kind="sound_alike", where=q["id"], detail=alt[0])
    return None


def f_also_true(story, spec, nth=0):
    """A wrong choice made true: the story gets one more sentence that says it ("a shoebox and a tin" in the sentence that settles it, else "Snow was on them, too."), so the question
    has two right answers. The old plant put a bare story word among phrases, which is a wrong-form choice and not a second true one."""
    seen = 0
    for q in story["questions"]:
        if q["kind"] != "detail" or len(q["choices"]) < 2:
            continue
        if seen < nth:
            seen += 1
            continue
        wrong = next(c for c in q["choices"] if c != q["key"])
        low = wrong.strip().rstrip(".")
        key = q["key"].strip().rstrip(".")
        ss = stories.sentences(story["paragraphs"])
        # best: the sentence that settles the question names the key ("... a shoebox."): add the wrong choice beside it, so both are said there
        whole = re.compile(
            r"(?<![\w'])" + re.escape(key) + r"(?![\w'])", re.I
        )  # the whole phrase, not part of a longer word
        at = next((i for i in q.get("evidence", []) if 0 < i <= len(ss) and whole.search(ss[i - 1])), None)
        if at is not None and " " in key + low:
            pat = whole

            def both(fl, at=at, pat=pat, low=low):
                return [
                    pat.sub(lambda m: f"{m.group(0)} and {low}", x, count=1) if i == at else x
                    for i, x in enumerate(fl, 1)
                ]

            return _swap_sentences(story, both), dict(kind="also_true", where=q["id"], detail=wrong)
        if low.split()[0].lower() in ("a", "an", "the", "some"):
            continue  # a noun phrase cannot be said alone as a second answer: only a clause ("Snow was on them") can, so skip the plant
        sent = f"{low[0].upper() + low[1:]}, too."
        return _swap_sentences(story, lambda fl, sent=sent: fl + [sent]), dict(
            kind="also_true", where=q["id"], detail=wrong
        )
    return None


def f_wrong_key(story, spec, nth=0):
    seen = 0
    for q in story["questions"]:
        if q["kind"] == "detail" and len(q["choices"]) >= 2:
            if seen < nth:
                seen += 1
                continue
            wrong = next(c for c in q["choices"] if c != q["key"])
            new = copy.deepcopy(story)
            nq = next(x for x in new["questions"] if x["id"] == q["id"])
            nq["key"] = wrong
            return new, dict(kind="wrong_key", where=q["id"], key=wrong, qkind=q["kind"], detail=wrong)
    return None


def f_unstated_cause(story, spec, nth=0):
    seen = 0
    for q in story["questions"]:
        if q.get("skill") == "cause" and q.get("evidence"):
            e = q["evidence"][0]
            ss = stories.sentences(story["paragraphs"])
            if len(ss) > 5 and 0 < e <= len(ss):
                if seen < nth:
                    seen += 1
                    continue
                new = _swap_sentences(story, lambda fl, e=e: [s for i, s in enumerate(fl, 1) if i != e])
                return new, dict(kind="unstated_cause", where=q["id"], detail=f"sentence {e}")
    return None


FAULTS = [f_missing_key_fact, f_unstated_cause, f_sound_alike, f_long_sentence, f_american, f_also_true, f_wrong_key]

# every fault that applies to a story; set 3 for the small set (at least one: a story with none planted is its "clean" item)
MAX_FAULTS = max(1, int(os.environ.get("STORY_JUDGE_FAULTS", len(FAULTS))))

# how many faults of each kind to plant in a story: 0 is the tuning set, 1 and up are new faults of the same kinds (held out from the prompts)
VARIANTS = max(1, int(os.environ.get("STORY_JUDGE_VARIANTS", 3)))


def main(packs_dir):
    m, specs = D.all_specs()
    items = []
    for n, f in enumerate(sorted(glob.glob(os.path.join(packs_dir, "*.json")))):
        p = json.load(open(f))
        sid = p["id"]
        if sid not in specs:
            continue
        spec = D.ref_spec(m, specs[sid][0])
        story = from_pack(p)
        items.append(
            dict(
                id=f"{sid}-clean",
                input=dict(context=stories.blind_context(spec, story)),
                reference=dict(spec=spec, story=story, planted=[]),
                tags=dict(story=sid, planted="none", held_out=n % 4 == 3),
            )
        )
        made = 0
        for k in range(len(FAULTS)):
            fn = FAULTS[(n + k) % len(FAULTS)]
            planted = False
            for nth in range(VARIANTS):
                got = fn(story, spec, nth)
                if got is None:
                    continue
                new, fault = got
                # variant 0 is the set the prompts were written against; later variants are other faults of the same kinds in the same stories
                items.append(
                    dict(
                        id=f"{sid}-{fault['kind']}" + (f"-v{nth}" if nth else ""),
                        input=dict(context=stories.blind_context(spec, new)),
                        reference=dict(spec=spec, story=new, planted=[fault]),
                        tags=dict(story=sid, planted=fault["kind"], held_out=n % 4 == 3, variant=nth),
                    )
                )
                planted = True
            made += planted  # a kind counts toward the cap only when it planted something
            if made >= MAX_FAULTS:
                break
    ds = C.write_dataset(
        "story-judge",
        items,
        description="Finished stories, clean and with planted faults (a dropped key fact, an unstated cause, a rhyming or also-true distractor, a long sentence, an American word, a wrong key)",
    )
    print(
        f"{len(ds.items)} items ({sum(1 for i in ds.items if not i['reference']['planted'])} clean), version {ds.version}"
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(D.LR, "exercises/stories/packs"))
