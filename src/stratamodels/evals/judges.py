"""Model judges: a model (local, through the queue, or a cloud model through its subscription CLI) judges the same blind pairs people judge, and
its verdicts are kept beside theirs, so how far each judge agrees with people can be measured before it is trusted with more.

Judges come in kinds, by what they must read, and each kind is a registry role with its own chosen model (models.toml), as `transcribe` has:
  text     judge-text: transcripts, captions, JSON answers; sees no pictures
  vision   judge-vision: photo descriptions, generated pictures; sees the item's pictures and pictures the candidates made
  audio    judge-audio: recordings (cleaned sound, speech): hears the item's own recording, then X's and Y's, each as 16 kHz mono WAV (what
           the models hear anyway: hiss above 8 kHz is lost on them, people judge that); a local model whose mmproj hears (Qwen3-Omni,
           Gemma 4 E4B), or Gemini through agy (codex has no audio)
Which model a kind uses is decided like any model choice: by an eval, here on agreement with people (the `judges` part of the analysis).

A spec names its judges in `[[judges]]`:

    [[judges]]
    name = "vision"                   # how it appears beside the people (unique in the spec)
    kind = "vision"                   # text | vision | audio (default vision): a local judge runs on role judge-<kind>, through the queue like any job
    model = "gemma-4-12b-vl"          # optional for a local judge: a model serving that role, to trial it; default the role's chosen model
    params = { think = false }        # added to the judging job (temperature defaults to 0)

    [[judges]]
    name = "gemini-flash"
    cli = "agy"                       # a cloud model on a plan: codex (ChatGPT) | agy (Antigravity); `model` is then the CLI's model slug
    model = "gemini-3.8-flash-low"
    effort = "low"
    pairs = "judged"                  # judged (default): only pairs people judged, the ones agreement is measured on | all: every pair the Judge tab offers
                                      # | baseline: every candidate against the baseline (a scored eval with many candidates: n-1 pairs an item, not n(n-1)/2)
    reference = false                 # hide the item's reference from the judge (default shown): to measure a judge for items that have none
    limit = 20                        # at most this many pairs per run: a dear judge gets few calls, like a sampled candidate
    orders = 2                        # ask twice with X and Y swapped (default); a judge that changes its mind with the order gives a tie
    auto = true                       # the service also judges each pair a person judges, right after they do
    leave_out = ["real"]              # candidates this judge never judges (a judge shown the reference, when one candidate is the reference)
    criteria = "..."                  # what makes one answer better (default: a general rule for the task)

A verdict is an eval_judgments row like a person's, with `judge` set (the hash of everything that decides the verdict: model, role or CLI,
effort, params, criteria, orders, the prompt's version) and `detail` holding each order's answer and reason. A changed judge config is a new
judge: its old verdicts stop counting, as a person's do when an output changes. People's judgments alone decide `judged` experiments and order the
Judge tab; judges' verdicts only go into the agreement analysis (`judges` in the analysis: share agreeing with people, Cohen's kappa, position
consistency, and what each judge alone would conclude about each candidate against the baseline). In an eval decided by a scored metric
(`cer`, say) the analysis also gives each judge's agreement with the metric: on each pair it judged, the candidate whose output scored better
on that item is the right answer (a tie when equal). That is how a judge is trusted for items with no reference: hide the reference
(`reference = false`), and the judge reads the page as it would on a page nobody has typed.

Run them with `./strata-models eval judge NAME [--judge J] [--limit N]` (local judges need the service: their jobs go through its queue; cloud
judges call the official CLI from that process, which must be signed in) or POST /api/evals/{name}/judges/{judge}/run. A judge that is also a
candidate (Gemini judging Gemini's descriptions) tends to prefer its own: compare its agreement on those pairs before trusting it there."""

import hashlib
import json
import time

import numpy as np
from sqlalchemy import select

from stratamodels.db.models import EvalJudgment
from stratamodels.evals import core as C
from stratamodels.evals import stats as S

PROMPT_VERSION = 1  # bump when the prompt below changes: every judge's verdicts are then a new judge's
KINDS = ("text", "vision", "audio")
JUDGE_KEYS = {
    "name",
    "kind",
    "model",
    "role",
    "cli",
    "effort",
    "params",
    "reference",
    "criteria",
    "pairs",
    "limit",
    "orders",
    "auto",
    "timeout",
    "leave_out",
    "note",
}
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus")
HIDDEN = {  # output fields a judge never sees: they would tell the candidates apart, or say nothing about quality
    "model",
    "pipeline",
    "seconds",
    "tokens_in",
    "tokens_out",
    "peak_vram_mb",
    "finish",
    "scores",
    "scored",
    "cli",
    "cli_model",
    "run_s",
    "load_s",
}
CRITERIA = "Judge which answer does the task better: correct and faithful to the input first, then complete, then clear. Length is not quality."
SYSTEM = (
    "You judge two answers to the same task, blind: you are not told which model wrote either. Read the task and its input, then both "
    "answers, and decide which is better by the criteria given. If they are equally good (or equally bad), answer tie."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "one or two sentences: the difference that decided it"},
        "winner": {"type": "string", "enum": ["X", "Y", "tie"]},
    },
    "required": ["reason", "winner"],
    "additionalProperties": False,
}


class JudgeError(RuntimeError):
    """One verdict could not be had (a failed job, an answer that is not a verdict): left out, tried again on the next run."""


def parse_judge(d):
    if not isinstance(d, dict) or not d.get("name"):
        raise ValueError("a judge needs a name")
    if d.get("cli") and not d.get("model"):
        raise ValueError(f"judge {d['name']!r}: a cloud judge names its model (the CLI's model slug)")
    kind = str(d.get("kind") or "vision")
    if kind not in KINDS:
        raise ValueError(f"judge {d['name']!r}: kind is {', '.join(KINDS[:-1])} or {KINDS[-1]}")
    if kind == "audio" and d.get("cli") == "codex":
        raise ValueError(f"judge {d['name']!r}: codex cannot hear recordings (an audio judge in the cloud is agy)")
    extra = set(d) - JUDGE_KEYS
    if extra:
        raise ValueError(
            f"judge {d['name']!r} has unknown fields {sorted(extra)} (known: {', '.join(sorted(JUDGE_KEYS))})"
        )
    cli = str(d["cli"]) if d.get("cli") else None
    if cli and cli not in ("codex", "agy"):
        raise ValueError(f"judge {d['name']!r}: cli is codex or agy")
    pairs = str(d.get("pairs", "judged"))
    if pairs not in ("judged", "all", "baseline"):
        raise ValueError(f"judge {d['name']!r}: pairs is judged, all or baseline")
    orders = int(d.get("orders", 2))
    if orders not in (1, 2):
        raise ValueError(f"judge {d['name']!r}: orders is 1 or 2")
    limit = d.get("limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError(f"judge {d['name']!r}: limit is a number of pairs (at least 1)")
    return dict(
        name=str(d["name"]),
        kind=kind,
        model=str(d["model"]) if d.get("model") else None,
        role=None if cli else str(d.get("role") or f"judge-{kind}"),
        cli=cli,
        effort=str(d["effort"]) if d.get("effort") else None,
        params=dict(d.get("params") or {}),
        criteria=str(d.get("criteria") or CRITERIA),
        pairs=pairs,
        reference=bool(d.get("reference", True)),
        limit=limit,
        orders=orders,
        auto=bool(d.get("auto", False)),
        timeout=int(d.get("timeout", 600)),
        leave_out=[str(n) for n in d.get("leave_out") or []],
        note=str(d.get("note", "")),
    )


def resolve(engine, j):
    """The model judge j runs on: its own, else its role's chosen one in the registry (None when the registry cannot say)."""
    if j["model"] or j["cli"]:
        return j["model"]
    from stratamodels.registry import Registry

    try:
        return Registry.from_db(engine).resolve(j["role"]).key
    except (
        Exception
    ):  # RegistryError, or no registry in this database (scripts, some tests): the role stands for its model
        return None


def judge_key(j, model=None):
    """Everything that decides a judge's verdicts (not how many it is given, or when). `model`: the model it resolves to, so a new choice for a
    kind's role is a new judge, and the old one's verdicts stay its own."""
    keep = {k: j[k] for k in ("kind", "role", "cli", "effort", "params", "criteria", "orders")}
    if not j.get(
        "reference", True
    ):  # only when hidden, so every judge made before the option keeps its key and its verdicts
        keep["reference"] = False
    return C._h(C._canon(dict(keep, model=model or j["model"], v=PROMPT_VERSION)), 16)


def find(spec, name):
    j = next((j for j in spec.judges if j["name"] == name), None)
    if j is None:
        raise C.EvalError(
            f"{spec.name}: no judge {name!r} (judges: {', '.join(j['name'] for j in spec.judges) or 'none'})"
        )
    return j


# ---- what a judge is shown ---------------------------------------------------------------------------------------------------------------
def _is_image(p):
    return isinstance(p, str) and p.lower().endswith(IMAGE_EXT)


def _is_audio(p):
    return isinstance(p, str) and p.lower().endswith(AUDIO_EXT)


def _wav16(path, clip=None, cut=None):
    """A recording (or its clip) as 16 kHz mono WAV, made once into <data>/judges/audio/ (keyed by the file, its size and time, and the clip):
    every audio judge hears the same format, local or cloud."""
    import os

    from stratamodels import settings
    from stratamodels.evals import cloud

    st = os.stat(path)
    key = C._h(C._canon(dict(p=os.path.abspath(path), s=st.st_size, m=int(st.st_mtime), c=clip)), 16)
    out = os.path.join(settings.data_dir(), "judges", "audio", f"{key}.wav")
    if not os.path.isfile(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        (cut or cloud.cut_audio)(path, clip, out + ".part.wav")
        os.replace(out + ".part.wav", out)
    return out


def _item_images(item):
    inp = item.get("input") or {}
    imgs = list(inp.get("images") or []) + ([inp["image"]] if inp.get("image") else [])
    if _is_image(inp.get("path")):
        imgs.append(inp["path"])
    return [str(i) for i in imgs]


def shown(output):
    """An output as a judge reads it: its JSON answer if it has one, else its text (a transcript's segments joined), else the rest of it; never
    the fields that name the model."""
    o = C.without_pipeline(output)
    if not isinstance(o, dict):
        return json.dumps(o, ensure_ascii=False)
    if o.get("json") is not None:
        return json.dumps(o["json"], ensure_ascii=False, indent=1)
    if isinstance(o.get("text"), str):
        return o["text"]
    if isinstance(o.get("segments"), list):
        return " ".join(str(s.get("text", "")).strip() for s in o["segments"] if isinstance(s, dict)).strip()
    return json.dumps({k: v for k, v in o.items() if k not in HIDDEN}, ensure_ascii=False, indent=1)


def _video_stills(item, x, y, reference=True):
    """For a pair of videos (video-enhance), what a vision judge can see: per region both outputs have, the tape's crop (the item's reference)
    and X's and Y's at the same moments, as (caption, [pictures]) in that order; with no regions, X's and Y's whole-frame stills. Empty unless
    both outputs are videos. reference=False (a judge with `reference = false`) leaves the tape's crops out: X's and Y's only."""
    from stratamodels.evals import similarity as SIM

    if not (SIM.video_path(x) and SIM.video_path(y)):
        return []
    crops = (item.get("reference") or {}).get("crops") if reference else None
    ref = {c.get("id"): c for c in (crops or []) if isinstance(c, dict)}
    cy = {c.get("id"): c for c in (y.get("crops") or []) if isinstance(c, dict)}
    out = []
    for c in x.get("crops") or []:
        if not isinstance(c, dict) or c.get("id") not in cy:
            continue
        xs, ys = list(c.get("stills") or []), list(cy[c["id"]].get("stills") or [])
        src = list(ref.get(c["id"], {}).get("stills") or [])
        for i in range(min(len(xs), len(ys))):
            pics = ([src[i]] if i < len(src) else []) + [xs[i], ys[i]]
            out.append((f"Region {c.get('label') or c['id']}, moment {i + 1}", [str(p) for p in pics], i < len(src)))
    if not out:
        for i, (a, b) in enumerate(zip(x.get("stills") or [], y.get("stills") or [], strict=False)):
            out.append((f"Whole frame, moment {i + 1}", [str(a), str(b)], False))
    return out


def prompt(spec, j, item, x, y, cut=None):
    """(system, text, files) for one verdict: the task, the item's input (and reference, if it has one), answers X and Y, and the files: for
    a vision judge the pictures (the item's, then X's and Y's when the answers are pictures), for an audio judge the recordings (the item's,
    then X's and Y's, as 16 kHz WAV)."""
    raw = item.get("input") or {}
    vision, audio = j["kind"] == "vision", j["kind"] == "audio"
    inp = {k: v for k, v in raw.items() if k not in ("path", "image", "images", *(("clip",) if audio else ()))}
    imgs = _item_images(item) if vision else []
    if audio and _is_audio(raw.get("path")):
        imgs = [_wav16(str(raw["path"]), raw.get("clip"), cut)]
    parts = [f"Task: {spec.question}", f"Criteria: {j['criteria']}"]
    if imgs and audio:
        parts.append("Recording 1 is the input (the original recording). Listen to every recording before you judge.")
    elif imgs:
        parts.append(f"The input picture{'s are' if len(imgs) > 1 else ' is'} attached first ({len(imgs)}).")
    if inp:
        parts.append("Input:\n" + json.dumps(inp, ensure_ascii=False, indent=1))
    vid = _video_stills(item, C.without_pipeline(x), C.without_pipeline(y), j.get("reference", True)) if vision else []
    if (
        item.get("reference") and not vid and j.get("reference", True)
    ):  # a video item's reference is the tape itself, shown as pictures below, not a right answer
        parts.append(
            "Reference (what a correct answer says):\n" + json.dumps(item["reference"], ensure_ascii=False, indent=1)
        )
    if vid:  # videos: the judge reads stills of the same crops, the tape's first when there is one
        for caption, pics, has_src in vid:
            n = len(imgs)
            imgs += pics
            names = (["the tape (source, enlarged without enhancement)"] if has_src else []) + ["X", "Y"]
            parts.append(f"{caption}: " + ", ".join(f"picture {n + k + 1} is {nm}" for k, nm in enumerate(names)) + ".")
        parts.append('Which output is better? Reply with JSON: {"reason": "...", "winner": "X" | "Y" | "tie"}.')
        return SYSTEM, "\n\n".join(parts), imgs
    for label, o in (("X", x), ("Y", y)):
        p = (C.without_pipeline(o) or {}).get("path") if isinstance(o, dict) else None
        if vision and _is_image(p):
            imgs.append(str(p))
            parts.append(f"Answer {label}: the picture attached as number {len(imgs)}.")
        elif audio and _is_audio(p):
            imgs.append(_wav16(str(p), None, cut))
            parts.append(f"Answer {label}: recording {len(imgs)}.")
        else:
            parts.append(f"Answer {label}:\n{shown(o)}")
    parts.append('Which answer is better? Reply with JSON: {"reason": "...", "winner": "X" | "Y" | "tie"}.')
    return SYSTEM, "\n\n".join(parts), imgs


def verdict(answer):
    """X, Y or tie from a judge's answer ({json} or {text}); JudgeError if it gave none."""
    from stratamodels.evals.cloud import parse_json

    d = answer.get("json") if isinstance(answer, dict) else None
    if not isinstance(d, dict):
        d = parse_json((answer or {}).get("text") if isinstance(answer, dict) else None)
    w = str((d or {}).get("winner", "")).strip().lower()
    if w not in ("x", "y", "tie"):
        raise JudgeError(f"no verdict in the answer: {str(answer)[:200]}")
    return {"x": "X", "y": "Y", "tie": "tie"}[w], str((d or {}).get("reason", ""))[:400]


# ---- asking ------------------------------------------------------------------------------------------------------------------------------
class QueueAsker:
    """A local judge: a job on its role through the queue (executor as in core.run)."""

    def __init__(self, executor, parallel=1):
        # `parallel`: verdicts asked at once. A judge on a model with a batch API asks many together, so the batcher sends them as one batch
        # (half price, minutes) instead of one batch per verdict, one after another (asker_for)
        self.ex, self.parallel = executor, parallel

    def __call__(self, j, system, text, images, schema):
        params = {
            "temperature": 0,
            "max_tokens": 1024,
            **j["params"],
            "system": system,
            "prompt": text,
            "schema": schema,
        }
        if images:
            params["audios" if j["kind"] == "audio" else "images"] = images
        r = self.ex.wait(self.ex.submit(j["role"], params, j.get("resolved") or j["model"], None))
        if r["status"] != "done":
            raise JudgeError(f"judging job {r['status']}: {r.get('error') or ''}".strip())
        return r.get("result") or {}


class CliAsker:
    """A cloud judge: the vendor's own CLI on the plan (evals.cloud). A spent allowance raises cloud.QuotaError, which stops the run."""

    def __init__(self, run=None):
        self.run = run  # subprocess.run stand-in for tests

    def __call__(self, j, system, text, images, schema):
        import subprocess

        from stratamodels.evals import cloud

        kw = dict(model=j["model"], effort=j["effort"], timeout=j["timeout"])
        if self.run is not None:
            kw["run"] = self.run
        try:
            r = cloud.CLIS[j["cli"]](system, text, images, schema, **kw)
        except (cloud.CallError, subprocess.TimeoutExpired) as e:
            raise JudgeError(str(e))
        return dict(text=r["text"])


def asker_for(j, executor=None):
    if j["cli"]:
        return CliAsker()
    if executor is None:
        raise C.EvalError(f"judge {j['name']} is a local model: its jobs need the service's queue")
    test = getattr(executor, "batchable", None)
    return QueueAsker(executor, PARALLEL if test and test(j["role"], j.get("resolved") or j["model"]) else 1)


PARALLEL = 64  # verdicts asked at once by a judge whose model batches: they go out together in the batcher's next batch


# ---- which pairs -------------------------------------------------------------------------------------------------------------------------
def _rows(engine, experiment):
    with C.session(engine) as s:
        return list(
            s.scalars(select(EvalJudgment).where(EvalJudgment.experiment == experiment).order_by(EvalJudgment.id))
        )


def _pair_id(item_id, ka, kb):
    return (item_id, frozenset((ka, kb)))


def _current(spec, ds):
    return {(c.name, it["id"]): C.result_key(spec, c, it) for c in spec.candidates for it in ds.items}


def _counts(r, current):
    """Whether a judgment is of outputs that are still the candidates'."""
    return (
        bool(r.a_key and r.b_key)
        and current.get((r.a, r.item_id)) == r.a_key
        and current.get((r.b, r.item_id)) == r.b_key
    )


def todo(spec, engine, j, only=None):
    """The pairs judge j has still to judge, as (item index, a, b): pairs people judged (pairs = judged, in the order they judged them) or every
    pair the Judge tab would offer (all); never one it already judged with the outputs as they are. `only`: (item id, a, b), one pair."""
    ds, outs, _ = C.outputs_for(spec, engine)
    current = _current(spec, ds)
    index = {it["id"]: i for i, it in enumerate(ds.items)}
    rows = [r for r in _rows(engine, spec.name) if _counts(r, current)]
    jk = judge_key(j, resolve(engine, j))
    done = {_pair_id(r.item_id, r.a_key, r.b_key) for r in rows if r.judge == jk}

    def ok(i, n):
        return outs[n][i] is not None and not outs[n][i][1]

    cands = []
    if only is not None:
        iid, a, b = only
        if iid in index:
            cands = [(index[iid], a, b)]
    elif j["pairs"] == "judged":
        seen = set()
        for r in rows:
            if r.judge is None and r.item_id in index and _pair_id(r.item_id, r.a_key, r.b_key) not in seen:
                seen.add(_pair_id(r.item_id, r.a_key, r.b_key))
                cands.append((index[r.item_id], r.a, r.b))
    else:
        from stratamodels.evals import similarity as SIM

        names = [c.name for c in spec.candidates]
        for i in range(len(ds.items)):
            here = [n for n in names if ok(i, n)]
            for k, a in enumerate(here):
                for b in here[k + 1 :]:
                    if not spec.offers(a, b, j["pairs"]):
                        continue  # as the Judge tab: the named pairs, or head to head with the baseline only
                    oa, ob = C.without_pipeline(outs[a][i][0]), C.without_pipeline(outs[b][i][0])
                    if SIM.similarity(oa, ob, spec.similarity or None) < 0.9999:  # identical answers teach nothing
                        cands.append((i, a, b))
    judging = {
        c.name for c in spec.candidates if c.judge
    }  # a candidate culled from judging (`judge = false`) is in no pair, in every mode
    out = []
    for i, a, b in cands:
        iid = ds.items[i]["id"]
        if (
            a in judging
            and b in judging
            and not {a, b}
            & set(
                j.get("leave_out") or ()
            )  # a judge told to leave a candidate out (the real reply, for one that sees it as the reference)
            and a in outs
            and b in outs
            and ok(i, a)
            and ok(i, b)
            and _pair_id(iid, current[(a, iid)], current[(b, iid)]) not in done
        ):
            out.append((i, a, b))
    return ds, outs, current, out


def _first(iid, ka, kb):
    """Which output is X when asked once: fixed by the pair (reproducible) and even across pairs (no side favoured)."""
    return hashlib.sha256(f"{iid}|{min(ka, kb)}|{max(ka, kb)}".encode()).digest()[0] % 2 == 0


def judge_pair(spec, j, item, a, oa, b, ob, ask):
    """One verdict on a pair: (winner as a candidate's name or 'tie', detail). Asked in one order, or both (X and Y swapped) when orders = 2: a
    judge whose choice follows the position rather than the answer gives a tie, and detail.consistent says so."""
    asks = []
    for x, ox, y, oy in [(a, oa, b, ob), (b, ob, a, oa)][: j["orders"]]:
        system, text, images = prompt(spec, j, item, ox, oy)
        t0 = time.perf_counter()
        w, why = verdict(ask(j, system, text, images, SCHEMA))
        asks.append(
            dict(
                x=x,
                y=y,
                said=w,
                winner=x if w == "X" else y if w == "Y" else "tie",
                reason=why,
                seconds=round(time.perf_counter() - t0, 2),
            )
        )
    wins = {r["winner"] for r in asks}
    winner = asks[0]["winner"] if len(wins) == 1 else "tie"
    return winner, dict(asks=asks, consistent=len(wins) == 1 if len(asks) > 1 else None)


def run_judge(spec, engine, name, ask, limit=None, only=None, log=print):
    """Judge what judge `name` has still to judge (at most `limit`, else the judge's own limit), storing each verdict as it comes. Returns
    dict(judged, failed, left, stopped): stopped names why it stopped early (a spent plan allowance)."""
    from stratamodels.evals import cloud

    j = find(spec, name)
    j = dict(j, resolved=resolve(engine, j))
    ds, outs, current, pairs = todo(spec, engine, j, only)
    cap = limit or j["limit"]
    left = len(pairs)
    if cap:
        pairs = pairs[:cap]
    log(f"{spec.name}: judge {name}: {left} pairs to judge, {len(pairs)} now")
    jk, judged, failed, stopped = judge_key(j, j["resolved"]), 0, 0, None
    jobs = []
    for i, a, b in pairs:
        it = ds.items[i]
        ka, kb = current[(a, it["id"])], current[(b, it["id"])]
        if not _first(it["id"], ka, kb):
            a, b, ka, kb = b, a, kb, ka
        jobs.append((it, a, b, ka, kb, i))

    def verdict(t):
        it, a, b, _ka, _kb, i = t
        return judge_pair(spec, j, it, a, outs[a][i][0], b, outs[b][i][0], ask)

    width = int(getattr(ask, "parallel", 1) or 1)
    if width > 1:  # asked together (a batch); each answer, or its error, is then taken in order as below
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(width) as pool:
            futures = [pool.submit(verdict, t) for t in jobs]
            got = [f.exception() or f.result() for f in futures]
    else:
        got = None
    for n, t in enumerate(jobs, 1):
        it, a, b, ka, kb, i = t
        ra, rb = C.output_revision(spec, outs[a][i][0]), C.output_revision(spec, outs[b][i][0])
        try:
            r = verdict(t) if got is None else got[n - 1]
            if isinstance(r, BaseException):
                raise r
            winner, detail = r
        except cloud.QuotaError as e:
            stopped = f"quota: {e}"
            log(f"  quota: stopping after {n - 1} pairs; run again later. {e}")
            break
        except JudgeError as e:
            failed += 1
            log(f"  [{n}/{len(pairs)}] {it['id']} {a} v {b}: failed: {e}")
            continue
        with C.session(engine) as s:
            if not C.outputs_match_revisions(spec, s, ((ka, ra), (kb, rb))):
                log(f"  [{n}/{len(pairs)}] {it['id']} {a} v {b}: skipped (outputs replaced while judging)")
                continue
            s.add(
                EvalJudgment(
                    experiment=spec.name,
                    item_id=it["id"],
                    a=a,
                    b=b,
                    winner=winner,
                    rater=j["name"][:64],
                    at=time.time(),
                    note=(detail["asks"][0]["reason"] or None) and detail["asks"][0]["reason"][:500],
                    a_key=ka,
                    b_key=kb,
                    judge=jk,
                    detail=detail,
                )
            )
            s.commit()
        judged += 1
        log(
            f"  [{n}/{len(pairs)}] {it['id']} {a} v {b}: {winner}{'' if detail['consistent'] is not False else ' (changed with the order)'}"
        )
    return dict(judged=judged, failed=failed, left=left - judged, stopped=stopped)


# ---- agreement ---------------------------------------------------------------------------------------------------------------------------
def kappa(pairs):
    """Cohen's kappa of two raters over the same pairs ([(person's category, judge's category)]): agreement beyond what their own habits (how
    often each says tie, or the first) would give by chance. 1 = always agree, 0 = chance, below 0 = worse than chance."""
    n = len(pairs)
    if not n:
        return float("nan")
    po = sum(1 for p, q in pairs if p == q) / n
    cats = {c for pq in pairs for c in pq}
    pe = sum((sum(1 for p, _ in pairs if p == c) / n) * (sum(1 for _, q in pairs if q == c) / n) for c in cats)
    return 1.0 if pe >= 1 else (po - pe) / (1 - pe)


def _share(k, n):
    v, lo, hi = S.wilson(k, n) if n else (float("nan"),) * 3
    return dict(value=v, low=lo, high=hi, n=n, k=k)


def agreement(people, verdicts, borderline=frozenset()):
    """How far a judge agrees with people on the pairs both judged. `people`, `verdicts`: [(pair id, a, b, winner, at)] (a person may judge a
    pair more than once: their latest counts). Categories are relative to the pair (its first candidate by name wins, the second, or tie).
    `borderline`: pair ids a person marked as either answer being fine; left out of the agreement (counted in tally['borderline'])."""
    latest = {}
    for pid, a, b, w, _at in sorted(people, key=lambda r: r[4]):
        latest[pid] = (a, b, w)
    mine = {}
    for pid, a, b, w, _at in sorted(verdicts, key=lambda r: r[4]):
        mine[pid] = (a, b, w)

    def cat(a, b, w):
        return "tie" if w == "tie" else "first" if w == min(a, b) else "second"

    skipped = sum(1 for p in mine if p in latest and p in borderline)
    both = [(cat(*latest[p]), cat(*mine[p])) for p in mine if p in latest and p not in borderline]
    decided = [(p, q) for p, q in both if p != "tie" and q != "tie"]
    tally = dict(
        same_winner=sum(1 for p, q in decided if p == q),
        opposite=sum(1 for p, q in decided if p != q),
        judge_tie=sum(1 for p, q in both if q == "tie" and p != "tie"),
        person_tie=sum(1 for p, q in both if p == "tie" and q != "tie"),
        both_tie=sum(1 for p, q in both if p == q == "tie"),
        borderline=skipped,
    )
    return dict(
        n=len(both),
        agree=_share(sum(1 for p, q in both if p == q), len(both)),
        decided=_share(
            tally["same_winner"], len(decided)
        ),  # of the pairs where both picked a winner, the share where they picked the same
        kappa=kappa(both),
        tally=tally,
    )


def _ranks(strength):
    """{name: rank} from {name: strength}, 1 = strongest; equal strengths share their mean rank."""
    order = sorted(strength, key=lambda n: -strength[n])
    out, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(strength[order[j + 1]] - strength[order[i]]) < 1e-9:
            j += 1
        for n in order[i : j + 1]:
            out[n] = (i + j) / 2 + 1
        i = j + 1
    return out


def _spearman(ra, rb, names):
    if len(names) < 2:
        return float("nan")
    x = np.array([ra[n] for n in names], float)
    y = np.array([rb[n] for n in names], float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _kendall(sa, sb, names):
    """Kendall's tau-b between two strength orderings: +1 same order, -1 reversed."""
    con = dis = ta = tb = 0
    for i, m in enumerate(names):
        for n in names[i + 1 :]:
            da, db = sa[m] - sa[n], sb[m] - sb[n]
            da = 0 if abs(da) < 1e-9 else da
            db = 0 if abs(db) < 1e-9 else db
            if da == 0 and db == 0:
                continue
            if da == 0:
                ta += 1
            elif db == 0:
                tb += 1
            elif (da > 0) == (db > 0):
                con += 1
            else:
                dis += 1
    den = ((con + dis + ta) * (con + dis + tb)) ** 0.5
    return float("nan") if not den else (con - dis) / den


def ranking(people, verdicts, borderline=frozenset(), b=200, seed=0):
    """How far a judge ranks the candidates as people do, on the pairs both judged: Bradley-Terry strengths from each side's answers (a person's
    borderline pair counts as a tie for them), then Spearman's rho of the ranks with a bootstrap interval over pairs, Kendall's tau-b, and the
    mean and largest number of places a candidate moves. Coarse on purpose: a judge can differ on close calls and still order the field alike."""
    latest, mine = {}, {}
    for pid, a, b_, w, _at in sorted(people, key=lambda r: r[4]):
        latest[pid] = (a, b_, "tie" if pid in borderline else w)
    for pid, a, b_, w, _at in sorted(verdicts, key=lambda r: r[4]):
        mine[pid] = (a, b_, w)
    common = [p for p in mine if p in latest]
    names = sorted({n for p in common for n in latest[p][:2]})
    if len(names) < 2 or not common:
        return dict(
            n=len(common),
            candidates=len(names),
            spearman=None,
            low=None,
            high=None,
            kendall=None,
            mean_shift=None,
            max_shift=None,
            people=[],
            judge=[],
        )

    def fit(ps):
        sp = S.bradley_terry([latest[p] for p in ps], names)
        sj = S.bradley_terry([mine[p] for p in ps], names)
        return sp, sj

    sp, sj = fit(common)
    rp, rj = _ranks(sp), _ranks(sj)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(b):
        ps = [common[i] for i in rng.integers(0, len(common), len(common))]
        bp, bj = fit(ps)
        v = _spearman(_ranks(bp), _ranks(bj), names)
        if v == v:
            boots.append(v)
    shifts = [abs(rp[n] - rj[n]) for n in names]
    return dict(
        n=len(common),
        candidates=len(names),
        spearman=_spearman(rp, rj, names),
        low=float(np.percentile(boots, 2.5)) if boots else None,
        high=float(np.percentile(boots, 97.5)) if boots else None,
        kendall=_kendall(sp, sj, names),
        mean_shift=sum(shifts) / len(shifts),
        max_shift=max(shifts),
        people=sorted(names, key=lambda n: rp[n]),
        judge=sorted(names, key=lambda n: rj[n]),
    )


def borderline_pairs(rows):
    """Pair ids whose latest judgment by a person is marked borderline (either answer fine: `detail.borderline`)."""
    latest = {}
    for r in sorted((r for r in rows if r.judge is None), key=lambda r: r.at):
        latest[_pair_id(r.item_id, r.a_key, r.b_key)] = r
    return frozenset(p for p, r in latest.items() if isinstance(r.detail, dict) and r.detail.get("borderline"))


def _metric_truth(spec, engine, rows):
    """The primary metric's answer on each judged pair, as a person's would be: [(pair id, a, b, winner, 0)], the candidate whose output
    scored better on that item (a tie when equal). Pairs with a failed or unscored side are left out."""
    from stratamodels.evals import metrics as M

    m = M.METRICS.get(spec.primary)
    if m is None or m.score is None:
        return []
    ds, outs, _ = C.outputs_for(spec, engine)
    index = {it["id"]: i for i, it in enumerate(ds.items)}

    def value(n, i):
        o = outs.get(n, [None] * len(ds.items))[i]
        if o is None or o[1]:
            return None
        v = m.score(ds.items[i], o[0], o[1])
        if isinstance(v, tuple):
            return v[0] / v[1] if v[1] else None
        return None if v is None else float(v)

    out, seen = [], set()
    for r in rows:
        pid = _pair_id(r.item_id, r.a_key, r.b_key)
        if r.judge is None or pid in seen or r.item_id not in index:
            continue
        seen.add(pid)
        va, vb = value(r.a, index[r.item_id]), value(r.b, index[r.item_id])
        if va is None or vb is None:
            continue
        lo = (va < vb) if m.better == "lower" else (va > vb)
        out.append((pid, r.a, r.b, "tie" if abs(va - vb) < 1e-12 else r.a if lo else r.b, 0.0))
    return out


def summary(spec, engine, current, names, base):
    """The `judges` part of the analysis: per judge in the spec, its verdicts on current outputs, agreement with people, position consistency,
    and what it alone would conclude about each candidate against the baseline (core.judged_vs on its verdicts)."""
    rows = [r for r in _rows(engine, spec.name) if _counts(r, current)]
    people = [(_pair_id(r.item_id, r.a_key, r.b_key), r.a, r.b, r.winner, r.at) for r in rows if r.judge is None]
    pwin = {}
    for pid, _a, _b, w, _at in sorted(people, key=lambda r: r[4]):
        pwin[pid] = w
    border = borderline_pairs(rows)
    truth = _metric_truth(spec, engine, rows) if spec.primary != "judged" else []
    out = {}
    for j in spec.judges:
        model = resolve(engine, j)
        jk = judge_key(j, model)
        mine = [r for r in rows if r.judge == jk]
        trip = [(r.a, r.b, r.winner) for r in mine]
        cons = [
            r.detail.get("consistent")
            for r in mine
            if isinstance(r.detail, dict) and r.detail.get("consistent") is not None
        ]
        theirs = [(_pair_id(r.item_id, r.a_key, r.b_key), r.a, r.b, r.winner, r.at) for r in mine]
        ag = agreement(people, theirs, border)
        disagree = [
            dict(item_id=r.item_id, a=r.a, b=r.b, person=pwin[pid], judge=r.winner, reason=r.note or "")
            for r in mine
            for pid in [_pair_id(r.item_id, r.a_key, r.b_key)]
            if pid in pwin and pwin[pid] != r.winner and pid not in border
        ]
        out[j["name"]] = dict(
            kind=j["kind"],
            model=model or j["model"],
            via=j["cli"] or "queue",
            role=j["role"],
            key=jk,
            judged=len(mine),
            with_people=ag["n"],
            agree=ag["agree"],
            decided=ag["decided"],
            kappa=ag["kappa"],
            tally=ag["tally"],
            consistent=_share(sum(1 for c in cons if c), len(cons)),
            ranking=ranking(people, theirs, border),
            comparisons={n: C.judged_vs(trip, n, base) for n in names if n != base},
            metric=dict(
                agreement(truth, [(_pair_id(r.item_id, r.a_key, r.b_key), r.a, r.b, r.winner, r.at) for r in mine]),
                name=spec.primary,
            )
            if truth
            else None,
            disagreements=disagree[:10],
        )
    return out


def verdicts_on(engine, spec, item_id):
    """Every judgment of one item, people's and judges', newest first (the judging page shows them after a person has judged). `current`: of
    the outputs as they are now and, for a judge's, by a judge in the spec as it is now (an old model's verdict on other answers is history)."""
    with C.session(engine) as s:
        rows = list(
            s.scalars(
                select(EvalJudgment)
                .where(EvalJudgment.experiment == spec.name, EvalJudgment.item_id == item_id)
                .order_by(EvalJudgment.id.desc())
            )
        )
    item = [it for it in C.load_dataset(spec.dataset, engine=engine).items if it["id"] == item_id]
    current = {(c.name, item_id): C.result_key(spec, c, item[0]) for c in spec.candidates} if item else {}
    active = {judge_key(j, resolve(engine, j)) for j in spec.judges}
    return [
        dict(
            a=r.a,
            b=r.b,
            winner=r.winner,
            rater=r.rater,
            judge=r.judge,
            at=r.at,
            note=r.note,
            detail=r.detail,
            a_key=r.a_key,
            b_key=r.b_key,
            current=_counts(r, current) and (r.judge is None or r.judge in active),
        )
        for r in rows
    ]


def disagreements(spec, engine, name):
    """Every pair where judge `name` answered differently from a person (their latest judgment), and those a person has marked borderline,
    with what is needed to look again: the item's input, both candidates' outputs (end results only), the person's judgment row id."""
    j = find(spec, name)
    jk = judge_key(j, resolve(engine, j))
    ds = C.load_dataset(spec.dataset, engine=engine)
    current = _current(spec, ds)
    rows = [r for r in _rows(engine, spec.name) if _counts(r, current)]
    latest = {}
    for r in sorted((r for r in rows if r.judge is None), key=lambda r: r.at):
        latest[_pair_id(r.item_id, r.a_key, r.b_key)] = r
    _ds, outs, _ = C.outputs_for(spec, engine, ds)
    index = {it["id"]: i for i, it in enumerate(ds.items)}
    out, seen = [], set()
    for r in sorted((r for r in rows if r.judge == jk), key=lambda r: -r.at):
        pid = _pair_id(r.item_id, r.a_key, r.b_key)
        p = latest.get(pid)
        if p is None or pid in seen:
            continue
        seen.add(pid)
        border = bool(isinstance(p.detail, dict) and p.detail.get("borderline"))
        if p.winner == r.winner and not border:
            continue
        i = index.get(r.item_id)
        it = ds.items[i] if i is not None else {"input": {}}

        def output(n, i=i):
            o = outs.get(n, [None] * len(ds.items))[i] if i is not None else None
            return C.without_pipeline(o[0]) if o else None

        out.append(
            dict(
                item_id=r.item_id,
                input={k: v for k, v in it["input"].items() if k != "path"},
                has_media=isinstance(it["input"].get("path"), str),
                reference=it.get("reference"),
                a=p.a,
                b=p.b,
                outputs={p.a: output(p.a), p.b: output(p.b)},
                person=p.winner,
                judge=r.winner,
                reason=r.note or "",
                consistent=r.detail.get("consistent") if isinstance(r.detail, dict) else None,
                judgment_id=p.id,
                borderline=border,
            )
        )
    return out


def mark_borderline(engine, experiment, judgment_id, on=True, clock=time.time):
    """Mark (or unmark) a person's judgment as borderline: either answer is fine, so a judge that chose the other is not counted as disagreeing.
    Kept in the judgment's `detail`; the person's choice itself stays as it was (the experiment's decision still reads it)."""
    with C.session(engine) as s:
        r = s.get(EvalJudgment, judgment_id)
        if r is None or r.experiment != experiment or r.judge is not None:
            raise KeyError(judgment_id)
        d = dict(r.detail or {})
        if on:
            d.update(borderline=True, borderline_at=clock())
        else:
            d.pop("borderline", None)
            d.pop("borderline_at", None)
        r.detail = d or None
        s.commit()
        return dict(id=r.id, borderline=bool(on))
