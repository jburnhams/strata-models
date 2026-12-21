"""Experiments: what is being decided, on which items, between which candidates, judged how.

An experiment is a TOML spec (`evals/specs/<name>.toml` in this repository for generic ones, or `<data>/evals/specs/` for private ones):

    name = "transcribe-en"
    question = "Which Whisper model should serve the transcribe role for English speech?"
    role = "transcribe"
    dataset = "librispeech-clean-200"
    metrics = ["wer", "cer", "latency_s", "failed"]

    [decision]
    primary = "wer"                   # the metric the decision is made on
    baseline = "large-v3"             # the candidate in use now
    min_effect = 0.005                # a smaller improvement is not worth a change (in the metric's own units: 0.005 = half a point of WER)
    guards = { latency_s = 2.0 }      # a candidate may be at most this many times the baseline's value on these metrics

    [[candidates]]
    name = "large-v3"
    model = "whisper-large-v3"        # a registry model serving the role
    params = { language = "en" }      # added to every item's input
    options = {}                      # load options over the registry's (a variant of the model, loaded apart)

    [[candidates.stages]]             # optional: steps run before the candidate's own job, in order (a pipeline)
    role = "text"                     # e.g. a text model that turns the item's short prompt into a detailed one
    model = "qwen3.5-9b-vl"           # optional: the role's model otherwise
    params = { system_preset = "image-prompt-bfl" }
    input = "{prompt}"                # what the stage is given: a template over the item's input fields (default "{prompt}")
    send = "prompt"                   # the stage job's param that carries it (default "prompt")
    into = "prompt"                   # the next step's param that the stage's text replaces (default "prompt")
    also = ["image"]                  # optional: input fields passed to the stage as they are, beside `send` (a vision model given a text)

A pipeline candidate's output is its last job's, with every step kept under `pipeline` (role, model, what it was sent, what it answered, run
time): hidden on the Judge tab (the pair shows only the end result), shown on the Outputs tab and in the write-up. Each stage's output is cached
on its own, so two candidates that share a first step (one expansion, two image models) run it once.

A dataset is JSON lines in `<data>/evals/datasets/<name>.jsonl`, one item per line: {"id", "input": {job params, paths absolute}, "reference":
{what the metrics read}, "tags": {...}}. Its version is the hash of the file, written in every report. Datasets stay out of git: they name
private files.

Inputs: a candidate's job gets every field of the item's input; `without = ["ocr"]` leaves the named ones out (a page-layout item carries a
Tesseract reading for page-build, which a cloud reader refuses as an unknown param). It is part of the job, so of the result key.

Samples: a candidate with `items = N` runs on the dataset's first N items only (`items = "<dataset>"`: on the items of that other dataset;
`items = ["id", ...]`: on the items named),
for a model whose every call is dear (a cloud model on a plan's small allowance). The analysis pairs each candidate with the baseline on the
items both have, so a sample gets the wider intervals its size earns (and "unclear" says how many items would settle it) without shrinking the
other candidates' comparisons to its few items. Give the candidates with the biggest samples the dataset's own order (items are shuffled with
a fixed seed when a dataset is built), so the first N are a fair sample.

Both live in the database (eval_experiments + eval_candidates, eval_datasets + eval_items) once the service has seen them: the files are SEEDS,
imported when they are new or changed (a spec edited through the API, `edited`, is no longer overwritten by its file), and anything with an engine
reads the tables. Without an engine (scripts, the offline CLI) the files are read as before.

Outputs are cached in eval_results under a key of everything that decides them, so adding a candidate runs only that candidate, and a rerun of
an unchanged experiment runs nothing."""

import dataclasses
import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
import tomllib

from sqlalchemy import or_, select

from stratamodels import settings
from stratamodels.db.models import EvalCandidate, EvalDataset, EvalExperiment, EvalItem, EvalJudgment, EvalResult
from stratamodels.evals import metrics as M
from stratamodels.evals import stats as S

REPO_SPECS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "evals", "specs"
)


class EvalError(ValueError):
    """A spec or dataset that cannot be used as it is."""


from stratamodels.db import session  # noqa: E402 (kept here: evals code and tests use core.session)


def _canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _h(x, n=16):
    return hashlib.sha256(x.encode() if isinstance(x, str) else x).hexdigest()[:n]


# ---- datasets -----------------------------------------------------------------------------------------------------------------------------
def datasets_dir():
    p = os.path.join(settings.data_dir(), "evals", "datasets")
    os.makedirs(p, exist_ok=True)
    return p


@dataclasses.dataclass
class Dataset:
    name: str
    version: str
    items: list
    description: str = ""

    def to_json(self, items=False):
        d = dict(
            name=self.name,
            version=self.version,
            n=len(self.items),
            description=self.description,
            tags=sorted({k for it in self.items for k in (it.get("tags") or {})}),
        )
        if items:
            d["items"] = self.items
        return d


ITEM_KEYS = ("id", "input", "reference", "tags")
_DS_CACHE = {}


def load_dataset(name, folder=None, engine=None):
    """The dataset: from the database when an engine is given (its .jsonl, if there is one and it changed, imported first), else from the file."""
    if engine is None:
        return _file_dataset(name, folder)
    try:
        ds = _file_dataset(name, folder)
    except EvalError as e:
        if "no dataset" not in str(e):
            raise
        ds = None
    if ds is not None:
        import_dataset(engine, ds, os.path.join(folder or datasets_dir(), f"{name}.jsonl"))
    return _db_dataset(engine, name)


def import_dataset(engine, ds, source=None):
    """Store a dataset in the tables, replacing its items, unless that version is there already. Returns True when it wrote."""
    with session(engine) as s:
        row = s.get(EvalDataset, ds.name)
        if row is not None and row.version == ds.version:
            return False
        if row is None:
            row = EvalDataset(
                name=ds.name,
                version=ds.version,
                n=len(ds.items),
                updated_at=time.time(),
                description=ds.description,
                source=source,
            )
            s.add(row)
        else:
            from sqlalchemy import delete

            s.execute(delete(EvalItem).where(EvalItem.dataset == ds.name))
            row.version, row.n, row.updated_at, row.description, row.source = (
                ds.version,
                len(ds.items),
                time.time(),
                ds.description,
                source or row.source,
            )
        s.flush()
        for i, it in enumerate(ds.items):
            s.add(
                EvalItem(
                    dataset=ds.name,
                    item_id=it["id"],
                    position=i,
                    input=it["input"],
                    reference=it.get("reference"),
                    tags=it.get("tags"),
                    extra={k: v for k, v in it.items() if k not in ITEM_KEYS} or None,
                )
            )
        s.commit()
        return True


def _db_dataset(engine, name):
    with session(engine) as s:
        row = s.get(EvalDataset, name)
        if row is None:
            raise EvalError(f"no dataset {name!r} (not in the database, and no {name}.jsonl in {datasets_dir()})")
        hit = _DS_CACHE.get((id(engine), name))
        if hit and hit.version == row.version:
            return hit
        items = []
        for it in s.scalars(select(EvalItem).where(EvalItem.dataset == name).order_by(EvalItem.position)):
            d = dict(id=it.item_id, input=it.input)
            if it.reference is not None:
                d["reference"] = it.reference
            if it.tags is not None:
                d["tags"] = it.tags
            d.update(it.extra or {})
            items.append(d)
        ds = _DS_CACHE[(id(engine), name)] = Dataset(row.name, row.version, items, row.description or "")
        return ds


def _file_dataset(name, folder=None):
    path = os.path.join(folder or datasets_dir(), f"{name}.jsonl")
    try:
        raw = open(path, "rb").read()
    except FileNotFoundError:
        raise EvalError(f"no dataset {name!r} ({path})")
    items, seen, desc = [], set(), ""
    for n, line in enumerate(raw.decode("utf8").splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("#"):
            desc = (desc + " " + line.lstrip("# ").strip()).strip()
            continue
        try:
            it = json.loads(line)
        except ValueError as e:
            raise EvalError(f"{name}.jsonl line {n}: {e}")
        if not isinstance(it, dict) or "id" not in it or not isinstance(it.get("input"), dict):
            raise EvalError(f'{name}.jsonl line {n}: an item needs "id" and an "input" object')
        if str(it["id"]) in seen:
            raise EvalError(f"{name}.jsonl line {n}: id {it['id']!r} twice")
        it["id"] = str(it["id"])
        seen.add(it["id"])
        items.append(it)
    if not items:
        raise EvalError(f"dataset {name!r} has no items")
    return Dataset(name, _h(raw, 12), items, desc)


_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")


def save_dataset(engine, name, items, description="", folder=None):
    """Validate and upsert a dataset through the API (writing its .jsonl and importing into the DB)."""
    if not isinstance(name, str) or not _SAFE_NAME.match(name) or name in (".", ".."):
        raise EvalError(f"dataset name {name!r} must match [A-Za-z0-9][A-Za-z0-9._-]{{0,119}}")
    if not isinstance(items, list) or not items:
        raise EvalError(f"dataset {name!r} needs a non-empty list of items")
    clean, seen = [], set()
    for n, it in enumerate(items, 1):
        if not isinstance(it, dict) or "id" not in it or not isinstance(it.get("input"), dict):
            raise EvalError(f'item {n}: an item needs "id" and an "input" object')
        item_id = str(it["id"]).strip()
        if not item_id:
            raise EvalError(f'item {n}: "id" must be non-empty')
        if item_id in seen:
            raise EvalError(f"item {n}: id {item_id!r} twice")
        if it.get("tags") is not None and not isinstance(it.get("tags"), dict):
            raise EvalError(f'item {n}: "tags" must be an object or null')
        if it.get("reference") is not None and not isinstance(it.get("reference"), dict):
            raise EvalError(f'item {n}: "reference" must be an object or null')
        seen.add(item_id)
        clean.append({**it, "id": item_id})
    return write_dataset(name, clean, description=str(description or ""), folder=folder, engine=engine)


def output_revision(spec, out):
    """Content revision hash of an output as seen by blind judging (pipeline stripped, `[score]` view applied)."""
    return _h(_canon(without_pipeline(scored_view(spec, out))), 16)


def outputs_match_revisions(spec, ses, key_revs):
    """Return True iff every `(result_key, expected_rev)` still exists in `eval_results` with matching content."""
    keys = [k for k, _ in key_revs]
    by_k = {r.key: r for r in ses.scalars(select(EvalResult).where(EvalResult.key.in_(keys)))}
    for k, expected in key_revs:
        row = by_k.get(k)
        if row is None or row.output is None or output_revision(spec, row.output) != expected:
            return False
    return True


def record_outputs(spec, engine, candidate_name, records, dataset=None, return_affected=False):
    """Upsert externally computed outputs (e.g. multi-turn agent runs) into `eval_results` for `candidate_name`."""
    cand = next((c for c in spec.candidates if c.name == candidate_name), None)
    if cand is None:
        raise EvalError(f"no candidate {candidate_name!r} in {spec.name!r}")
    ds = dataset or load_dataset(spec.dataset, engine=engine)
    by_id = {it["id"]: it for it in ds.items}
    if not isinstance(records, list) or not records:
        raise EvalError("records must be a non-empty list")
    now = time.time()
    by_key = {}
    for n, rec in enumerate(records, 1):
        if not isinstance(rec, dict) or "item_id" not in rec:
            raise EvalError(f'record {n}: needs "item_id"')
        item_id = str(rec["item_id"])
        if item_id not in by_id:
            raise EvalError(f"record {n}: unknown item_id {item_id!r} for dataset {ds.name!r}")
        out = rec.get("output")
        err = rec.get("error")
        if out is None and not err:
            raise EvalError(f'record {n} ({item_id}): provide either "output" or "error"')
        if out is not None and not isinstance(out, dict):
            raise EvalError(f'record {n} ({item_id}): "output" must be a JSON object')
        try:
            run_s = float(rec["run_s"]) if rec.get("run_s") is not None else None
            load_s = float(rec["load_s"]) if rec.get("load_s") is not None else None
        except (TypeError, ValueError) as e:
            raise EvalError(f"record {n} ({item_id}): run_s/load_s must be numeric: {e}") from None
        k = result_key(spec, cand, by_id[item_id])
        by_key[k] = dict(
            item_id=item_id,
            output=out,
            error=str(err) if err else None,
            run_s=run_s,
            load_s=load_s,
        )
    from sqlalchemy import delete

    with session(engine) as s:
        existing = {r.key: r for r in s.scalars(select(EvalResult).where(EvalResult.key.in_(list(by_key))))}
        content_changed = {
            k
            for k, vals in by_key.items()
            if k not in existing or existing[k].output != vals["output"] or existing[k].error != vals["error"]
        }
        timing_changed = {
            k
            for k, vals in by_key.items()
            if k in existing
            and k not in content_changed
            and (existing[k].run_s != vals["run_s"] or existing[k].load_s != vals["load_s"])
        }
        if not content_changed and not timing_changed:
            summary = dict(experiment=spec.name, candidate=cand.name, recorded=len(by_key), total_items=len(ds.items))
            return (summary, []) if return_affected else summary

        touched_keys = content_changed | timing_changed
        derived_keys = set()
        affected_experiments = {spec.name}
        for other_name, other in list_specs(engine).items():
            if isinstance(other, EvalError):
                continue
            if other.dataset == spec.dataset:
                affected_experiments.add(other_name)
            try:
                ods = ds if other.dataset == spec.dataset else load_dataset(other.dataset, engine=engine)
            except EvalError:
                continue
            by_cname = {oc.name: oc for oc in other.candidates}
            for oc in other.candidates:
                if not oc.sources:
                    if any(result_key(other, oc, it) in touched_keys for it in ods.items):
                        affected_experiments.add(other_name)
                    continue
                for it in ods.items:
                    if any(
                        src in by_cname and result_key(other, by_cname[src], it) in content_changed
                        for src in oc.sources
                    ):
                        derived_keys.add(result_key(other, oc, it))
                        affected_experiments.add(other_name)

        for k in timing_changed:
            existing[k].run_s = by_key[k]["run_s"]
            existing[k].load_s = by_key[k]["load_s"]

        if content_changed:
            all_keys = list(content_changed | derived_keys)
            # Delete-and-reinsert only content-changed keys (preserving judgments/dependents on timing-only updates).
            s.execute(delete(EvalResult).where(EvalResult.key.in_(all_keys)))
            s.execute(
                delete(EvalJudgment).where(or_(EvalJudgment.a_key.in_(all_keys), EvalJudgment.b_key.in_(all_keys)))
            )
            s.flush()
            for k in content_changed:
                vals = by_key[k]
                s.add(
                    EvalResult(
                        key=k,
                        dataset=ds.name,
                        item_id=vals["item_id"],
                        role=candidate_role(spec, cand),
                        model=cand.model,
                        created_at=now,
                        output=vals["output"],
                        error=vals["error"],
                        run_s=vals["run_s"],
                        load_s=vals["load_s"],
                        job_id=None,
                    )
                )
        s.commit()
    summary = dict(experiment=spec.name, candidate=cand.name, recorded=len(by_key), total_items=len(ds.items))
    if return_affected:
        return summary, sorted(affected_experiments)
    return summary


_DS_LOCKS_GUARD = threading.Lock()
_DS_LOCKS: dict[str, threading.Lock] = {}


def _dataset_lock(name: str) -> threading.Lock:
    with _DS_LOCKS_GUARD:
        lock = _DS_LOCKS.get(name)
        if lock is None:
            lock = threading.Lock()
            _DS_LOCKS[name] = lock
        return lock


def write_dataset(name, items, description="", folder=None, engine=None):
    """Write a dataset (items as dicts) and return it loaded; `description` becomes its first, commented line. The .jsonl is written either way
    (the dataset builders in scripts/ run without the database); with an engine it goes into the tables too, else the service imports it when it
    next reads it."""
    dest_dir = folder or datasets_dir()
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, f"{name}.jsonl")
    with _dataset_lock(path):
        fd, tmp = tempfile.mkstemp(dir=dest_dir, prefix=f".{name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf8") as f:
                for line in description.splitlines():
                    f.write(f"# {line}\n")
                for it in items:
                    f.write(_canon(it) + "\n")
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return load_dataset(name, folder, engine)


def list_datasets(folder=None, engine=None):
    """Every dataset: the .jsonl files (imported when an engine is given) and those only in the database."""
    out, seen = [], set()
    for f in sorted(os.listdir(folder or datasets_dir())):
        if f.endswith(".jsonl"):
            seen.add(f[:-6])
            try:
                out.append(load_dataset(f[:-6], folder, engine).to_json())
            except EvalError as e:
                out.append(dict(name=f[:-6], error=str(e)))
    if engine is not None:
        with session(engine) as s:
            rest = [n for n in s.scalars(select(EvalDataset.name).order_by(EvalDataset.name)) if n not in seen]
        out += [_db_dataset(engine, n).to_json() for n in rest]
    return out


# ---- specs --------------------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Candidate:
    name: str
    model: str
    params: dict = dataclasses.field(default_factory=dict)
    options: dict = dataclasses.field(default_factory=dict)
    note: str = ""
    stages: list = dataclasses.field(
        default_factory=list
    )  # steps run before this candidate's job (see the module docstring)
    items: int | str | list[str] | None = (
        None  # a sample: the dataset's first N items, the items of another dataset, or a list of item ids (see "Samples" in the module docstring)
    )
    sources: list = dataclasses.field(
        default_factory=list
    )  # `from`: candidates whose outputs this one is made from (their paths are its job's `sources`), see "Made from other candidates"
    without: list = dataclasses.field(
        default_factory=list
    )  # `without = ["ocr"]`: item input fields this candidate's job is not given (a cloud reader refuses a Tesseract reading it has no use for)
    judge: bool = True  # `judge = false`: culled from blind judging once judgments put it behind
    # far put it clearly behind; its metrics, outputs and the judgments already made still count

    def to_json(self):
        d = dataclasses.asdict(self)
        if self.judge:
            d.pop("judge")
        if not self.sources:
            d.pop("sources")
        if not self.stages:
            d.pop("stages")
        if not self.without:
            d.pop("without")
        if self.items is None:
            d.pop("items")
        return d


STAGE_KEYS = {"role", "model", "params", "options", "input", "send", "into", "also", "answer", "note"}


def parse_stage(d):
    if not isinstance(d, dict) or not d.get("role"):
        raise ValueError("a stage needs a role")
    extra = set(d) - STAGE_KEYS
    if extra:
        raise ValueError(f"a stage has unknown fields {sorted(extra)} (known: {', '.join(sorted(STAGE_KEYS))})")
    out = dict(
        role=str(d["role"]),
        model=str(d["model"]) if d.get("model") else None,
        params=dict(d.get("params") or {}),
        options=dict(d.get("options") or {}),
        input=str(d.get("input", "{prompt}")),
        send=str(d.get("send", "prompt")),
        into=str(d.get("into", "prompt")),
        note=str(d.get("note", "")),
    )
    also = d.get("also")
    if also:
        # only when given: the parsed stage is part of every result key, so a key it adds to all stages would re-run every pipeline
        if not isinstance(also, list) or not all(isinstance(f, str) and f for f in also):
            raise ValueError("a stage's also is a list of input field names")
        out["also"] = list(also)
    answer = d.get("answer")
    if answer not in (None, "text", "json"):
        raise ValueError(f"a stage's answer is text or json, not {answer!r}")
    if answer == "json":  # only when given, as with also
        out["answer"] = "json"
    return out


@dataclasses.dataclass
class Spec:
    name: str
    question: str
    role: str
    dataset: str
    metrics: list
    candidates: list
    primary: str
    baseline: str
    min_effect: float = 0.0
    guards: dict = dataclasses.field(default_factory=dict)
    judge: bool = False  # offer the blind A/B judging page for this experiment
    similarity: str = (
        ""  # how outputs are compared to order judging (evals.similarity: text, image, json); '' picks from the outputs
    )
    source: str = ""
    score: dict = dataclasses.field(
        default_factory=dict
    )  # a second model that reads each output for the metrics (TTS: transcribe the audio back): {role, model?, params}
    judges: list = dataclasses.field(
        default_factory=list
    )  # model judges whose verdicts are kept beside people's (evals.judges.parse_judge): [{name, model, role | cli, ...}]
    pairs: str | list = (
        "baseline"  # a judged eval's Judge tab: "baseline" (each candidate against it), "all" (every pair: candidates that all beat the baseline ranked against each other) or a list of named pairs ([["a", "b"], ...]: the contrasts a preregistered experiment asks about, and no others)
    )

    def offers(self, a, b, mode=None):
        """Whether the Judge tab (and a model judge in `mode` "all" or "baseline") offers a against b: named pairs only when the spec lists
        them, else the baseline's pairs in a judged eval decided head to head (or a judge asked for those), else every pair."""
        if mode == "baseline" and self.baseline not in (a, b):
            return False  # a baseline-only judge stays so inside named pairs too
        if isinstance(self.pairs, list):
            return frozenset((a, b)) in {frozenset(p) for p in self.pairs}
        if self.primary == "judged" and self.pairs == "baseline":
            return self.baseline in (a, b)
        return True

    def candidate(self, name):
        c = next((c for c in self.candidates if c.name == name), None)
        if c is None:
            raise EvalError(f"{self.name}: no candidate {name!r}")
        return c

    def to_json(self):
        return dict(
            name=self.name,
            question=self.question,
            role=self.role,
            dataset=self.dataset,
            metrics=self.metrics,
            candidates=[c.to_json() for c in self.candidates],
            primary=self.primary,
            baseline=self.baseline,
            min_effect=self.min_effect,
            guards=self.guards,
            judge=self.judge,
            similarity=self.similarity,
            source=self.source,
            score=self.score,
            judges=self.judges,
            pairs=self.pairs,
        )


def _sample_size(v):
    if v is None or (isinstance(v, str) and v):
        return v
    if isinstance(
        v, list
    ):  # named items: ids of the dataset's own items (the hard clips a dear candidate is worth running on)
        if not v or not all(isinstance(x, str) and x for x in v):
            raise ValueError(f"a candidate's items list names item ids (got {v!r})")
        return list(v)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(
            f"a candidate's items is a number of items (at least 1), a dataset's name or a list of item ids (got {v!r})"
        )
    return v


def sample(c, items, engine=None):
    """The items candidate c runs on: all, the first `items`, those whose ids `items` lists, or those whose ids are in the dataset named by `items`."""
    if c.items is None:
        return items
    if isinstance(c.items, int):
        return items[: c.items]
    if isinstance(c.items, list):
        ids = set(c.items)
        return [it for it in items if it["id"] in ids]
    ids = {it["id"] for it in load_dataset(c.items, engine=engine).items}
    return [it for it in items if it["id"] in ids]


def _names(v, what):
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
        raise ValueError(f"{what} is a list of input field names, not {v!r}")
    return list(v)


def _flag(v, what):
    if not isinstance(v, bool):
        raise ValueError(f"{what} is true or false, not {v!r}")
    return v


def parse_spec(d, source=""):
    try:
        dec = d.get("decision") or {}
        cands = [
            Candidate(
                name=str(c["name"]),
                model=str(c["model"]),
                params=dict(c.get("params") or {}),
                options=dict(c.get("options") or {}),
                note=str(c.get("note", "")),
                stages=[parse_stage(x) for x in c.get("stages") or []],
                items=_sample_size(c.get("items")),
                sources=[str(x) for x in (c.get("from") or [])],
                without=_names(c.get("without"), f"candidate {c.get('name')}: without"),
                judge=_flag(c.get("judge", True), f"candidate {c.get('name')}: judge"),
            )
            for c in d["candidates"]
        ]
        for c in cands:
            if c.params.get("picture_match_mode") and c.stages:
                raise ValueError(f"candidate {c.name}: picture-match candidates cannot have stages")
        names = {c.name for c in cands}
        for c in cands:
            mode = c.params.get("picture_match_mode")
            role = str(c.params.get("picture_match_role") or "")
            if mode and (
                (mode in {"image", "combined"} and role != "image-embed")
                or (mode == "text" and role not in {"", "text-embed", "image-embed"})
            ):
                raise ValueError(
                    f"candidate {c.name}: text mode uses its selected embedding model's text tower; image/combined uses image-embed"
                )
            if mode not in {None, "text", "image", "combined"}:
                raise ValueError(f"candidate {c.name}: picture_match_mode is text, image or combined")
            bad = [n for n in c.sources if n not in names or n == c.name]
            if bad:
                raise ValueError(f"candidate {c.name}: from names no other candidate: {bad}")
            if any(next(x for x in cands if x.name == n).sources for n in c.sources):
                raise ValueError(f"candidate {c.name}: made from a candidate that is itself made from others")
        s = Spec(
            name=str(d["name"]),
            question=str(d["question"]),
            role=str(d["role"]),
            dataset=str(d["dataset"]),
            metrics=list(d["metrics"]),
            candidates=cands,
            primary=str(dec.get("primary") or d["metrics"][0]),
            baseline=str(dec.get("baseline") or cands[0].name),
            min_effect=float(dec.get("min_effect", 0.0)),
            guards={k: float(v) for k, v in (dec.get("guards") or {}).items()},
            judge=bool(d.get("judge", False)),
            similarity=str(d.get("similarity", "")),
            source=source,
            score=dict(d.get("score") or {}),
            judges=[_parse_judge(x) for x in d.get("judges") or []],
            pairs=_pairs(dec.get("pairs", "baseline")),
        )
        if isinstance(s.pairs, list):
            bad = sorted({n for p in s.pairs for n in p} - {c.name for c in cands})
            if bad:
                raise ValueError(f"[decision] pairs names no candidate: {bad}")
        if s.score and not s.score.get("role"):
            raise ValueError("[score] names no role")
        if not isinstance(s.score.get("with") or {}, dict) or not all(
            isinstance(v, str) for v in (s.score.get("with") or {}).values()
        ):
            raise ValueError('[score] with is a table of param = "item.field" (e.g. reference = "reference.audio")')
    except (KeyError, TypeError, ValueError, IndexError) as e:
        raise EvalError(f"{source or 'spec'}: {e!r}")
    unknown = [m for m in s.metrics + [s.primary] + list(s.guards) if m not in M.METRICS]
    if unknown:
        raise EvalError(f"{s.name}: unknown metrics {unknown} (known: {', '.join(M.METRICS)})")
    from stratamodels.evals import similarity as SIM

    if s.similarity and s.similarity not in SIM.KINDS:
        raise EvalError(f"{s.name}: unknown similarity {s.similarity!r} (known: {', '.join(SIM.KINDS)})")
    if s.primary == "judged":
        s.judge = True  # decided by people: the Judge tab must be on
    if s.primary not in s.metrics:
        s.metrics.insert(0, s.primary)
    for g in s.guards:
        if g not in s.metrics:
            s.metrics.append(g)
    names = [c.name for c in cands]
    if len(set(names)) != len(names):
        raise EvalError(f"{s.name}: two candidates share a name")
    if len({j["name"] for j in s.judges}) != len(s.judges):
        raise EvalError(f"{s.name}: two judges share a name")
    s.candidate(s.baseline)
    return s


def _pairs(v):
    """[decision] pairs: "baseline", "all", or a list of named pairs of two different candidates."""
    if isinstance(v, str):
        if v not in ("baseline", "all"):
            raise ValueError(f"[decision] pairs is baseline, all or a list of named pairs, not {v!r}")
        return v
    if not isinstance(v, list) or not v or not all(isinstance(p, list) and len(p) == 2 and p[0] != p[1] for p in v):
        raise ValueError(f'[decision] pairs is baseline, all or a list of named pairs ([["a", "b"], ...]), not {v!r}')
    return [[str(a), str(b)] for a, b in v]


def _parse_judge(d):
    from stratamodels.evals.judges import parse_judge

    return parse_judge(d)


def spec_folders():
    return [REPO_SPECS, os.path.join(settings.data_dir(), "evals", "specs")]


def _file_specs():
    """{name: (Spec, raw dict, hash of the file) or EvalError} of the spec files."""
    out = {}
    for folder in spec_folders():
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if f.endswith(".toml"):
                p = os.path.join(folder, f)
                try:
                    raw = open(p, "rb").read()
                    d = tomllib.loads(raw.decode("utf8"))
                    s = parse_spec(d, p)
                    out[s.name] = (s, d, _h(raw, 32))
                except (EvalError, tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
                    out[f[:-5]] = EvalError(str(e))
    return out


def save_spec(engine, d, source=None, seed_hash=None, edited=True):
    """Store an experiment (a spec as a dict, validated by parse_spec) with its candidates; returns the Spec. `edited` (the default, an edit
    through the API) stops its file from overwriting it."""
    spec = parse_spec(d, source or "")
    with session(engine) as s:
        row = s.get(EvalExperiment, spec.name)
        now = time.time()
        if row is None:
            row = EvalExperiment(
                name=spec.name,
                question=spec.question,
                role=spec.role,
                dataset=spec.dataset,
                baseline=spec.baseline,
                spec=d,
                updated_at=now,
                source=source,
                seed_hash=seed_hash,
                edited=edited,
            )
            s.add(row)
        else:
            (
                row.question,
                row.role,
                row.dataset,
                row.baseline,
                row.spec,
                row.updated_at,
                row.source,
                row.seed_hash,
                row.edited,
            ) = spec.question, spec.role, spec.dataset, spec.baseline, d, now, source or row.source, seed_hash, edited
        from sqlalchemy import delete

        s.flush()
        s.execute(delete(EvalCandidate).where(EvalCandidate.experiment == spec.name))
        for i, c in enumerate(spec.candidates):
            s.add(
                EvalCandidate(
                    experiment=spec.name,
                    name=c.name,
                    model=c.model,
                    position=i,
                    params=c.params,
                    options=c.options,
                    note=c.note,
                )
            )
        s.commit()
    return spec


def list_specs(engine=None):
    """{name: Spec, or EvalError for one that cannot be used}. With an engine: the spec files are imported (new or changed, and not edited
    here) and the experiments come from the tables."""
    files = _file_specs()
    if engine is None:
        return {n: (v if isinstance(v, EvalError) else v[0]) for n, v in files.items()}
    with session(engine) as s:
        have = {r.name: (r.seed_hash, r.edited) for r in s.scalars(select(EvalExperiment))}
    for n, v in files.items():
        if isinstance(v, EvalError):
            continue
        spec, d, h = v
        if n not in have or (have[n][0] != h and not have[n][1]):
            save_spec(engine, json.loads(_canon(d)), spec.source, h, edited=False)
    out = {n: v for n, v in files.items() if isinstance(v, EvalError)}
    with session(engine) as s:
        rows = [(r.name, r.spec, r.source) for r in s.scalars(select(EvalExperiment).order_by(EvalExperiment.name))]
    for n, d, src in rows:
        try:
            out[n] = parse_spec(d, src or "")
        except EvalError as e:
            out[n] = e
    return out


def load_spec(name, engine=None):
    s = list_specs(engine).get(name)
    if s is None:
        raise EvalError(f"no experiment {name!r}")
    if isinstance(s, EvalError):
        raise s
    return s


# ---- running ------------------------------------------------------------------------------------------------------------------------------
def expand(v):
    """A candidate's string params may name files under the service's data folder as "{data}/...", so a spec holds no machine's paths (the
    runner's voice for the cloning TTS candidates, say). Expanded when the job is made, so the result key is the same as for the full path."""
    if isinstance(v, str) and "{data}" in v:
        return v.replace("{data}", settings.data_dir())
    if isinstance(v, list):
        return [expand(x) for x in v]
    if isinstance(v, dict):
        return {k: expand(x) for k, x in v.items()}
    return v


def expand_params(params: dict) -> dict:
    """A candidate's params with "{data}" filled in (expand)."""
    return {k: expand(v) for k, v in params.items()}


def candidate_role(spec, cand):
    """The eval route; in existing persisted params, not a new EvalCandidate column."""
    return getattr(cand, "params", {}).get("picture_match_role") or spec.role


def job_params(spec, cand, item, inp=None):
    """The candidate's job: its params and the item's input (or what its stages made of it), less the fields named in `without`."""
    got = {**expand_params(cand.params), **(item["input"] if inp is None else inp)}
    got.pop("picture_match_role", None)  # routing metadata, never an embedding runtime parameter
    if cand.params.get("picture_match_mode") and inp is None:
        from stratamodels.evals import picture_match

        return picture_match.prepare_params(item, cand.params, spec.source)
    return {k: v for k, v in got.items() if k not in (getattr(cand, "without", None) or ())}


def result_key(spec, cand, item):
    """Everything that decides the output: role, model, load options, the job's params, the item (reference and tags left out: changing a label
    re-scores, it does not re-run; `batch`, how it is sent, left out too), and a pipeline's stages (their config: what they answer follows from it)."""
    params = {
        k: v for k, v in job_params(spec, cand, item).items() if k != "batch"
    }  # sent as a batch or at once: the same output
    d = dict(role=candidate_role(spec, cand), model=cand.model, options=cand.options, params=params, item=item["id"])
    if cand.stages:
        d["stages"] = cand.stages
        if (
            cand.without
        ):  # a field a stage makes is not in the params above, so leaving it out must show in the key some other way
            d["without"] = sorted(cand.without)
    if cand.sources:  # made from other candidates' outputs: a new output of any of them makes this one anew
        d["from"] = [result_key(spec, spec.candidate(n), item) for n in cand.sources]
    return _h(_canon(d), 32)


class _Missing(dict):
    def __missing__(self, k):
        raise EvalError(f"a stage input names {{{k}}}, which the item does not have")


def stage_params(stage, inp):
    """The job params of one stage, given the input so far (the item's, with earlier stages' answers in)."""
    try:
        text = stage["input"].format_map(_Missing(dict(inp)))
    except (ValueError, IndexError) as e:
        raise EvalError(f"stage input {stage['input']!r}: {e}")
    also = {f: _Missing(dict(inp))[f] for f in stage.get("also") or []}
    return {**stage["params"], **also, stage["send"]: text}


def stage_key(stage, params, item):
    return _h(
        _canon(
            dict(
                stage=True,
                role=stage["role"],
                model=stage["model"],
                options=stage["options"],
                params=params,
                item=item["id"],
            )
        ),
        32,
    )


def stage_answer(stage, output):
    """What a stage hands on: its answer as text (stage_text), or with `answer = "json"` the whole answer as JSON text, for a role whose
    answer is data rather than text (font-match's fitted words, which page-build reads)."""
    if stage.get("answer") == "json":
        if not isinstance(output, dict) or not output:
            raise EvalError(f"a stage answered no JSON: {str(output)[:200]}")
        return json.dumps(output, sort_keys=True)
    return stage_text(output)


def stage_text(output):
    """What a stage answered, as text: a text model's `text` (outer quotes and whitespace trimmed), a transcription's words."""
    if isinstance(output, str):
        t = output
    elif isinstance(output, dict) and isinstance(output.get("text"), str):
        t = output["text"]
    elif isinstance(output, dict) and output.get("segments"):
        t = " ".join(str(s.get("text", "")).strip() for s in output["segments"])
    else:
        raise EvalError(f"a stage answered no text: {str(output)[:200]}")
    t = t.strip()
    if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    if not t:
        raise EvalError("a stage answered an empty text")
    return t


def stage_keys(engine, cand, item):
    """The cache keys of a candidate's stages for one item, as far as they can be known: each from the stage before's cached answer, so the walk
    stops after a failed stage (whose key is included: forgetting it lets the stage run again)."""
    inp, out = dict(item["input"]), []
    for stage in cand.stages:
        try:
            k = stage_key(stage, stage_params(stage, inp), item)
        except EvalError:
            break
        out.append(k)
        r = cached(engine, [k]).get(k)
        if r is None or r.error:
            break
        try:
            inp[stage["into"]] = stage_answer(stage, r.output)
        except EvalError:
            break
    return out


def without_pipeline(o):
    """An output as a judge sees it: the end result only, no intermediate steps (they would tell the candidates apart)."""
    return {k: v for k, v in o.items() if k != "pipeline"} if isinstance(o, dict) and "pipeline" in o else o


def _run_stages(spec, engine, executor, todo, ds, log, batch):
    """Run the stages of the pipeline candidates in `todo` (cached on their own), level by level and grouped by model so a model loads once per
    level. Returns {result key: (final job params, pipeline trace) or (None, error)}."""
    state = {k: dict(inp=dict(it["input"]), trace=[], err=None) for c, it, k in todo if c.stages}
    if not state:
        return {}
    for level in range(max(len(c.stages) for c, _, _ in todo)):
        want = {}  # stage key -> (stage, params, item, [result keys])
        for c, it, k in todo:
            st = state.get(k)
            if st is None or st["err"] or level >= len(c.stages):
                continue
            stage = c.stages[level]
            try:
                p = stage_params(stage, st["inp"])
            except EvalError as e:
                st["err"] = f"stage {level + 1}: {e}"
                continue
            sk = stage_key(stage, p, it)
            # the job is shared by every candidate that asks for it; what each does with the answer (`answer`, `into`) is its own
            want.setdefault(sk, (stage, p, it, []))[3].append((k, stage))
        have = cached(engine, want)
        run_ = sorted(
            (sk for sk in want if sk not in have), key=lambda sk: (want[sk][0]["model"] or "", want[sk][0]["role"])
        )
        if run_:
            log(f"{spec.name}: stage {level + 1}: {len(want) - len(run_)} of {len(want)} cached, {len(run_)} to run")
        done_n = 0
        for chunk in _chunks(executor, run_, batch, lambda sk, w=want: (w[sk][0]["role"], w[sk][0]["model"])):
            ids = _send(
                executor,
                [(want[sk][0]["role"], want[sk][1], want[sk][0]["model"], want[sk][0]["options"]) for sk in chunk],
            )
            rows = []
            for sk, jid in zip(chunk, ids):
                j = executor.wait(jid)
                stage, p, it, _ = want[sk]
                rows.append(
                    EvalResult(
                        key=sk,
                        dataset=ds.name,
                        item_id=it["id"],
                        role=stage["role"],
                        model=stage["model"] or j.get("model") or "",
                        created_at=time.time(),
                        output=j.get("result") if j["status"] == "done" else None,
                        error=None if j["status"] == "done" else (j.get("error") or j["status"]),
                        run_s=j.get("run_s"),
                        load_s=j.get("load_s"),
                        job_id=j.get("id"),
                    )
                )
            save(engine, rows)
            have.update(cached(engine, chunk))
            done_n += len(chunk)
            log(f"  stage {level + 1}: {done_n} of {len(run_)} run")
        for sk, (_first, p, _it, keys) in want.items():
            r = have.get(sk)
            for k, stage in keys:
                st = state[k]
                if r is None or r.error:
                    st["err"] = (
                        f"stage {level + 1} ({stage['model'] or stage['role']}): {r.error if r is not None else 'no output'}"
                    )
                    continue
                try:
                    text = stage_answer(stage, r.output)
                except EvalError as e:
                    st["err"] = f"stage {level + 1} ({stage['model'] or stage['role']}): {e}"
                    continue
                st["trace"].append(
                    dict(
                        role=stage["role"],
                        model=(r.output or {}).get("model") or r.model,
                        params={k2: v for k2, v in p.items() if k2 != stage["send"]},
                        sent=p[stage["send"]],
                        answer=text,
                        run_s=r.run_s,
                        load_s=r.load_s,
                        tokens_out=(r.output or {}).get("tokens_out"),
                        key=sk,
                        **_stage_cost(r.output),
                    )
                )
                st["inp"][stage["into"]] = text
    return {k: ((None, st["err"]) if st["err"] else (st["inp"], st["trace"])) for k, st in state.items()}


def _stage_cost(output):
    """What a stage's answer says it cost, kept in the pipeline's trace so cost_usd adds every step: a cloud API's `cost_usd`, or the mark of a
    subscription CLI or a recording (paid in quota, not dollars)."""
    o = output if isinstance(output, dict) else {}
    c = M.own_cost(o)
    lc = M.own_list_cost(o)
    return {
        **({"cost_usd": c} if c is not None else {}),
        **(
            {"list_cost_usd": lc} if lc is not None and lc != c else {}
        ),  # only where a freebie or discount made them differ
        **{k: o[k] for k in ("cli", "recorded") if o.get(k) is not None},
    }


def _with_stage_costs(engine, outputs):
    """Pipeline outputs whose trace was saved before stages carried their cost (2026-11-14): each step's cost read from its own cached row, so
    an old run's report counts the cloud stage without running anything again."""
    missing = {
        t["key"]
        for o in outputs
        if isinstance(o, dict)
        for t in o.get("pipeline") or []
        if isinstance(t, dict) and t.get("key") and not any(k in t for k in ("cost_usd", "cli", "recorded"))
    }
    if not missing:
        return outputs
    rows = cached(engine, missing)
    fill = lambda t: {**t, **_stage_cost(rows[t["key"]].output)} if t.get("key") in rows else t
    return [
        {**o, "pipeline": [fill(t) for t in o["pipeline"]]} if isinstance(o, dict) and o.get("pipeline") else o
        for o in outputs
    ]


def cached(engine, keys):
    with session(engine) as s:
        return {r.key: r for r in s.scalars(select(EvalResult).where(EvalResult.key.in_(list(keys))))} if keys else {}


def cached_failed(engine, keys):
    """{key: failed} of the cached outputs among `keys`, without reading the outputs: a count or a to-do list needs only which are there,
    and loading every output (OCR pages, pipeline traces) made the evals list take minutes."""
    keys, out = list(keys), {}
    if not keys:
        return out
    with session(engine) as s:
        for i in range(0, len(keys), 2000):  # in chunks: SQLite allows a bounded number of parameters per statement
            q = select(EvalResult.key, EvalResult.error.is_not(None)).where(EvalResult.key.in_(keys[i : i + 2000]))
            out.update((k, bool(bad)) for k, bad in s.execute(q))
    return out


def run(spec, engine, executor, dataset=None, candidates=None, limit=None, log=print, batch=32, recover=False):
    """Run what is missing: every (candidate, item) without a cached output goes to `executor` (submit(role, params, model, options) -> job id;
    wait(job id) -> job row). Each output is saved as its job finishes. `recover`: a job that already finished with exactly the same params is
    taken from the jobs table instead of run again, and one still queued or running is waited on (the run that queued it was lost to a
    restart); off by default, so `forget` then `run`
    makes new outputs. Returns dict(ran, cached, failed), and recovered when asked to."""
    ds = dataset or load_dataset(spec.dataset, engine=engine)
    items = ds.items[:limit] if limit else ds.items
    cands = [spec.candidate(c) for c in candidates] if candidates else spec.candidates
    todo = []
    for c in cands:
        keys = {result_key(spec, c, it): it for it in sample(c, items, engine)}
        have = cached_failed(engine, keys)
        queued = {k for _, _, k in todo}
        todo += [
            (c, it, k) for k, it in keys.items() if k not in have and k not in queued
        ]  # two candidates that are the same job run it once
    total = sum(len(sample(c, items, engine)) for c in cands)
    log(f"{spec.name}: {total - len(todo)} of {total} outputs cached, {len(todo)} to run")
    failed = recovered = 0
    ran = len(todo)
    staged = _run_stages(spec, engine, executor, todo, ds, log, batch)
    broken = [(c, it, k) for c, it, k in todo if k in staged and staged[k][0] is None]
    if broken:  # a failed stage fails the candidate's output, without running its job
        save(
            engine,
            [
                EvalResult(
                    key=k,
                    dataset=ds.name,
                    item_id=it["id"],
                    role=candidate_role(spec, c),
                    model=c.model,
                    created_at=time.time(),
                    output=None,
                    error=staged[k][1],
                )
                for c, it, k in broken
            ],
        )
        failed += len(broken)
    todo = [t for t in todo if t not in broken]

    def go(todo):
        nonlocal failed, recovered
        done_n = 0
        for chunk in _chunks(executor, todo, batch, lambda t: (candidate_role(spec, t[0]), t[0].model)):
            sent = [
                (
                    with_sources(
                        spec,
                        engine,
                        c,
                        it,
                        job_params(spec, c, it, staged[k][0]) if k in staged else job_params(spec, c, it),
                    ),
                    c,
                    it,
                    k,
                )
                for c, it, k in chunk
            ]
            # a job that already ran with exactly these params (the service restarted before its run saved it) is taken from the jobs table,
            # not run again; the rest are all queued at once, so the queue stays full while this waits on them one by one
            ids = [
                recover
                and (
                    done_job(engine, candidate_role(spec, c), c.model, params, c.options)
                    or pending_job(engine, candidate_role(spec, c), c.model, params, c.options)
                )
                for params, c, it, k in sent
            ]  # recover: a finished job's output is taken; a queued or running one (left by a run a restart cut short) is waited on, not queued again
            new = [n for n, j in enumerate(ids) if not j]
            for n, jid in zip(
                new,
                _send(
                    executor,
                    [(candidate_role(spec, sent[n][1]), sent[n][0], sent[n][1].model, sent[n][1].options) for n in new],
                ),
                strict=True,
            ):
                ids[n] = jid  # the rest queued together: on a Claude model one batch
            recovered += sum(isinstance(j, dict) for j in ids)
            for (_params, c, it, k), jid in zip(sent, ids, strict=True):
                j = (
                    jid if isinstance(jid, dict) else executor.wait(jid)
                )  # wait outside the lock: the worker needs the store meanwhile
                failed += j["status"] != "done"
                save(
                    engine, [_result_row(spec, ds, c, it, k, j, staged)]
                )  # each as it comes: a restart loses only the job running then
            done_n += len(chunk)
            log(f"  {done_n} of {len(todo)} run")

    # candidates made from others' outputs run after them, once those are saved; one whose sources are missing or failed waits for a later run
    made = [t for t in todo if t[0].sources]
    go([t for t in todo if not t[0].sources])
    ready = [t for t in made if sources_of(spec, engine, t[0], t[1]) is not None]
    waiting = len(made) - len(ready)
    if waiting:
        log(f"  {waiting} wait for the outputs they are made from")
    go(ready)
    if recovered:
        log(f"  {recovered} taken from jobs that had already finished")
    out = dict(
        ran=ran - recovered - waiting,
        cached=total - ran,
        failed=failed,
        **({"recovered": recovered} if recover else {}),
        **({"waiting": waiting} if waiting else {}),
    )
    if spec.score:
        out["scored"] = score_outputs(
            spec, engine, executor, {result_key(spec, c, it): it for c in cands for it in items}, log, batch
        )
    return out


RACE_MIN = 4  # a spec with at least this many candidates and a measured primary metric races by default
RACE_FIRST = 8  # items in the first rung


def racing(spec, cands=None):
    """Whether `run` races these candidates: four or more, a primary metric measured from the outputs (people's judgments cannot race: they come
    after the run), and a baseline kept whatever happens."""
    cands = spec.candidates if cands is None else cands
    return len(cands) >= RACE_MIN and spec.primary != "judged"


def rung_sizes(n, first=RACE_FIRST):
    """Items per rung, doubling from `first` up to all n: [8, 16, 32, 50] for 50 items. One rung when the dataset is not bigger than the first."""
    sizes, k = [], min(first, n)
    while k < n:
        sizes.append(k)
        k *= 2
    return sizes + [n]


def race_order(ds, seed=0):
    """The dataset's items in a fixed pseudo-random order (by a hash of the item id and the seed), so every rung is a random sample, a rerun asks
    for the same items (their outputs are cached), and a longer run only adds items."""
    return sorted(ds.items, key=lambda it: _h(f"{seed}:{it['id']}"))


def standing(spec, engine, ds, alive, seed=None):
    """{candidate: summary of the primary metric on `ds`'s items} for the candidates still alive, over the items each has an output for."""
    ds, outs, _ = outputs_for(spec, engine, ds)
    out = {}
    for n in alive:
        on = [i for i, o in enumerate(outs[n]) if o is not None]
        if on:
            out[n] = M.summarise(spec.primary, [ds.items[i] for i in on], [outs[n][i] for i in on], seed)
    return out


def losers(spec, summaries, keep):
    """Candidates clearly behind the leader on the primary metric: their 95 % interval lies wholly on the worse side of the leader's. The
    candidates in `keep` (the baseline) stay, and so does any whose value is missing (nothing to judge it on yet)."""
    sign = 1 if M.METRICS[spec.primary].better == "higher" else -1
    ok = {n: v for n, v in summaries.items() if v["value"] == v["value"]}
    if not ok:
        return []
    lead = max(ok, key=lambda n: sign * ok[n]["value"])
    lead_edge = sign * ok[lead]["low" if sign > 0 else "high"]
    return [
        n for n, v in ok.items() if n != lead and n not in keep and sign * v["high" if sign > 0 else "low"] < lead_edge
    ]


def race(spec, engine, executor, dataset=None, candidates=None, limit=None, log=print, batch=32, recover=False, seed=0):
    """`run`, but candidates are dropped as soon as they are clearly behind: items come in random order, in rungs that double (8, 16, 32, ... all),
    every rung runs only the candidates still in, and after it a candidate whose interval on the primary metric lies wholly behind the leader's
    is out (never the baseline). So a loser costs a few items, not the whole dataset, and the survivors get all of them. Cached outputs are reused.
    Returns run's dict, with `dropped` {candidate: items it had when it was dropped}."""
    ds = dataset or load_dataset(spec.dataset, engine=engine)
    ordered = race_order(ds, seed)
    ordered = ordered[:limit] if limit else ordered
    alive = [spec.candidate(n).name for n in candidates] if candidates else [c.name for c in spec.candidates]
    total = dict(ran=0, failed=0)
    dropped = {}
    wanted = set()  # every output any rung asked for, each once: what "cached" is counted against
    sizes = rung_sizes(len(ordered))
    for r, size in enumerate(sizes):
        sub = Dataset(ds.name, ds.version, ordered[:size], ds.description)
        log(f"{spec.name}: rung {r + 1} of {len(sizes)}, {size} items, {len(alive)} candidates")
        out = run(spec, engine, executor, sub, alive, None, log, batch, recover)
        wanted |= {
            result_key(spec, spec.candidate(n), it)
            for n in alive
            for it in sample(spec.candidate(n), sub.items, engine)
        }
        for k in ("ran", "failed", "recovered", "scored"):
            if k in out and isinstance(out[k], int):
                total[k] = total.get(k, 0) + out[k]
        total.pop("waiting", None)
        if out.get("waiting"):
            total["waiting"] = out["waiting"]  # what waits now, not summed: the same outputs wait in every rung
        if r + 1 == len(sizes):
            break
        for n in losers(spec, standing(spec, engine, sub, alive), keep={spec.baseline}):
            dropped[n] = len(sample(spec.candidate(n), sub.items, engine))  # the outputs it had
            alive.remove(n)
            log(f"  {n} is clearly behind on {spec.primary}: dropped after {dropped[n]} items")
    total["cached"] = max(0, len(wanted) - total["ran"] - total.get("waiting", 0))
    total["dropped"] = dropped
    total["alive"] = alive
    return total


def score_key(spec):
    """The key a spec's [score] readings are cached under: the [score] table, and for a story score also the judge preset (stories.JUDGE_PRESET), so changing the preset re-judges instead of mixing two judges' readings."""
    if isinstance(spec.score, dict) and spec.score.get("story"):
        from stratamodels import stories

        return _h(_canon([spec.score, stories.JUDGE_PRESET]), 16)
    return _h(_canon(spec.score), 16)


SCORED = [
    0
]  # bumped each time the [score] pass writes readings: they change outputs in place (same rows, same ids), so the API's analysis memo watches this


def readings(output):
    """{score key: {result} or {error}} of an output: every [score] config's reading is kept apart (an output is shared by every experiment whose
    candidate made it, and two experiments may read it with different transcribers). A reading from before they were kept apart counts under its key."""
    out = dict((output or {}).get("scores") or {})
    old = (output or {}).get("scored")
    if isinstance(old, dict) and old.get("key") and old["key"] not in out:
        out[old["key"]] = {k: v for k, v in old.items() if k != "key"}
    return out


def item_field(item, dotted):
    """A field of an item by its dotted path ("reference.audio", "input.text"), or None."""
    v = item
    for part in str(dotted).split("."):
        v = v.get(part) if isinstance(v, dict) else None
    return v


def with_values(spec, item):
    """The item fields a [score] `with` sends, as resolved for this item ({} without `with`, or when no item is known)."""
    if item is None:
        return {}
    return {k: v for k, d in (spec.score.get("with") or {}).items() if (v := item_field(item, d)) is not None}


def score_params(spec, output, item):
    """The scoring job's params: the [score] params, path = the output's file, and each `with` param taken from the item (e.g. with =
    {reference = "reference.audio"}: the clean recording a noisy item was made from, for measures that compare with it). A param whose field
    the item lacks is left out. With `story = true` the output is a story (or a patch to one) and the job is the judge-story reading of it
    (stories.judge_params); None when there is nothing to judge."""
    if spec.score.get("story"):
        from stratamodels import stories

        extra = stories.judge_params(item or {}, output)
        return None if extra is None else {**(spec.score.get("params") or {}), **extra}
    return {**(spec.score.get("params") or {}), "path": output["path"], **with_values(spec, item or {})}


def score_outputs(spec, engine, executor, keys, log=print, batch=32):
    """The [score] pass: every stored output with a file (`path`) and no reading by the current scoring config gets one: a job on the scoring
    role with path = the output's file (score_params), whose result is kept in the output under `scores` = {score key: {result} or {error}}.
    `keys`: result keys, or {result key: item} when the [score] takes fields from the item (`with`). Returns how many ran."""
    sk = score_key(spec)
    items = keys if isinstance(keys, dict) else {}
    rows = [
        r
        for r in cached(engine, list(keys)).values()
        if r.output
        and (
            isinstance(r.output.get("path"), str)
            or (spec.score.get("story") and isinstance(r.output.get("json"), dict))
        )
        and (
            sk not in readings(r.output)
            or readings(r.output)[sk].get("with", {}) != with_values(spec, items.get(r.key))
        )  # not read, or read with item fields that have changed since (a corrected or added reference)
    ]
    if rows:
        log(f"{spec.name}: scoring {len(rows)} outputs with {spec.score['role']}")
    if spec.score.get(
        "story"
    ):  # a judge pass needs the item (its spec and, for an edit, the draft): nothing to read without one
        rows = [
            r for r in rows if items.get(r.key) is not None and score_params(spec, r.output, items[r.key]) is not None
        ]
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        ids = [
            executor.submit(
                spec.score["role"],
                score_params(spec, r.output, items.get(r.key)),
                spec.score.get("model"),
                None,
            )
            for r in chunk
        ]
        done = {r.key: executor.wait(jid) for r, jid in zip(chunk, ids)}
        with session(engine) as s:
            for r in s.scalars(select(EvalResult).where(EvalResult.key.in_(list(done)))):
                j = done[r.key]
                reading = (
                    dict(result=j.get("result")) if j["status"] == "done" else dict(error=j.get("error") or j["status"])
                )
                wv = with_values(spec, items.get(r.key))
                if wv:
                    reading["with"] = wv  # the item fields it was read with: a change reads it again
                r.output = {
                    **{k: v for k, v in r.output.items() if k != "scored"},
                    "scores": {**readings(r.output), sk: reading},
                }
            s.commit()
        SCORED[0] += 1
        log(f"  {min(i + batch, len(rows))} of {len(rows)} scored")
    return len(rows)


def scored_view(spec, output):
    """The output as the metrics see it for this spec: `scored` is the reading by this spec's [score] config (None when not read yet)."""
    if not spec.score or not isinstance(output, dict):
        return output
    return {**output, "scored": readings(output).get(score_key(spec))}


def sources_of(spec, engine, cand, item):
    """The output paths of the candidates `cand` is made from, for this item, in its `from` order; None while any is missing or failed."""
    keys = [result_key(spec, spec.candidate(n), item) for n in cand.sources]
    with session(engine) as s:
        rows = {r.key: r for r in s.scalars(select(EvalResult).where(EvalResult.key.in_(keys)))}
    paths = []
    for k in keys:
        r = rows.get(k)
        p = (r.output or {}).get("path") if r is not None and r.error is None and isinstance(r.output, dict) else None
        if not isinstance(p, str):
            return None
        paths.append(p)
    return paths


def with_sources(spec, engine, cand, item, params):
    """A made-from candidate's job params: its own, with the source outputs' paths as `sources`."""
    return {**params, "sources": sources_of(spec, engine, cand, item)} if cand.sources else params


def _result_row(spec, ds, c, it, k, j, staged):
    """The eval_results row of one finished job (a pipeline's steps kept with its end result)."""
    out, run_s = (j.get("result") if j["status"] == "done" else None), j.get("run_s")
    if k in staged:  # a pipeline: its steps kept with the end result, its time is all of theirs
        trace = staged[k][1] + [
            dict(
                role=spec.role,
                model=c.model,
                sent=staged[k][0].get(c.stages[-1]["into"]),
                run_s=run_s,
                load_s=j.get("load_s"),
            )
        ]
        if out is not None:
            out = {**out, "pipeline": trace}
        if run_s is not None:
            run_s = run_s + sum(t.get("run_s") or 0 for t in staged[k][1])
    return EvalResult(
        key=k,
        dataset=ds.name,
        item_id=it["id"],
        role=candidate_role(spec, c),
        model=c.model,
        created_at=time.time(),
        output=out,
        error=None if j["status"] == "done" else (j.get("error") or j["status"]),
        run_s=run_s,
        load_s=j.get("load_s"),
        job_id=j.get("id"),
    )


def _job_identity(params, sent=False):
    """What makes two jobs the same for picking up a run's jobs after a restart: their params as the runtime gets them, and whether a model's
    upsample step ran first. The scheduler drops `upsample` from the params it keeps and marks a job that waits for its step with `__after__`
    (a different id each time), so a sent job (`sent`: `upsample` as asked, off unless true: evals.explicit) and a kept one are read alike."""
    from stratamodels.scheduler import AFTER

    p = dict(params)
    on = bool(p.pop("upsample", False)) if sent else p.pop(AFTER, None) is not None
    return (_canon(p), on)


def done_job(engine, role, model, params, options=None):
    """A finished job of `role` on `model` whose params were exactly these (load options included, as the scheduler keeps them), with its
    result still kept (results go after a week): {id, status: done, result, run_s, load_s}, or None. Lets an eval run pick up the outputs of
    jobs that finished while the run waited, when the service restarted before the run could save them."""
    from stratamodels.db.models import Job, JobResult
    from stratamodels.scheduler import OPTIONS

    want = _job_identity({**params, **({OPTIONS: dict(options)} if options else {})}, sent=True)
    with session(engine) as s:
        rows = s.execute(
            select(Job, JobResult)
            .join(JobResult, JobResult.job_id == Job.id)
            .where(
                Job.kind == "run",
                Job.status == "done",
                Job.role == role,
                or_(Job.model == model, Job.model.startswith(f"{model}~")),
            )  # a candidate with load options ran on a variant, `model~<hash>`; the params check below (options included) picks the right one
            .order_by(Job.id.desc())
            .limit(500)
        ).all()
        for job, res in rows:
            if _job_identity(job.params or {}) == want:
                return dict(id=job.id, status="done", result=res.output, run_s=job.run_s, load_s=job.load_s)
    return None


def pending_job(engine, role, model, params, options=None):
    """The id of a queued or running job of `role` on `model` (or a variant of it) whose params were exactly these, or None: after a restart
    the queue keeps the jobs of a run that is gone, and a resumed run waits on them instead of queuing copies. (A job running when the service
    stopped is marked failed at start, so only jobs that will still run are found.)"""
    from stratamodels.db.models import Job
    from stratamodels.scheduler import OPTIONS

    want = _job_identity({**params, **({OPTIONS: dict(options)} if options else {})}, sent=True)
    with session(engine) as s:
        for job in s.scalars(
            select(Job)
            .where(
                Job.kind == "run",
                Job.status.in_(("queued", "running")),
                Job.role == role,
                or_(Job.model == model, Job.model.startswith(f"{model}~")),
            )
            .order_by(Job.id.asc())
            .limit(500)
        ):
            if _job_identity(job.params or {}) == want:
                return job.id
    return None


def save(engine, rows):
    """Store outputs; one another run stored meanwhile (two experiments sharing a candidate, run at once) is kept and this copy dropped."""
    from sqlalchemy.exc import IntegrityError

    with session(engine) as s:
        have = {r.key for r in s.scalars(select(EvalResult).where(EvalResult.key.in_([r.key for r in rows])))}
        s.add_all([r for r in rows if r.key not in have])
        try:
            s.commit()
            return
        except IntegrityError:
            s.rollback()
        for r in rows:  # the race was lost between the check and the commit: row by row
            s.add(r)
            try:
                s.commit()
            except IntegrityError:
                s.rollback()


def forget(spec, engine, candidate=None, stages=False):
    """Drop the cached outputs of an experiment (one candidate, and those made from it, or all) so they run again (after a change the key does
    not see, e.g. new weights).
    `stages`: a pipeline's stage outputs too (they are shared with other candidates that make the same first steps, so kept by default)."""
    ds = load_dataset(spec.dataset, engine=engine)
    # a candidate made from the forgotten one goes too: its output was made from the old one, and its key (built from the source's key,
    # which a rerun keeps) would otherwise keep it cached
    names = {c.name for c in spec.candidates if candidate in (None, c.name) or candidate in c.sources}
    keys = [result_key(spec, c, it) for c in spec.candidates if c.name in names for it in ds.items]
    if stages:
        keys += [
            k
            for c in spec.candidates
            if candidate in (None, c.name) and c.stages
            for it in ds.items
            for k in stage_keys(engine, c, it)
        ]
    with session(engine) as s:
        n = 0
        for r in s.scalars(select(EvalResult).where(EvalResult.key.in_(keys))):
            s.delete(r)
            n += 1
        s.commit()
        return n


def explicit(params):
    """An eval's job does only what its spec says: a model's own upsampling step (scheduler: `upsample` in its options) is off unless the
    candidate's params turn it on; a pipeline candidate names its steps itself. Not part of the result key: the job's params as stored
    never carry `upsample`, so a finished job is still found by its params."""
    return params if "upsample" in params else {**params, "upsample": False}


def _batchable(role, model):
    """Whether jobs on `model` (or the role's own) go through a batch API, read from this process's registry (models.toml or the database
    the CLI was given): the service answers the same, as it runs the same registry."""
    try:
        from stratamodels import batches, registry, runtimes

        eng = settings.engine()
        reg = registry.Registry.from_db(eng) if eng is not None else registry.Registry.load()
        m = reg.resolve(role, model)
        if m.served and batches.batch_min(runtimes.get(m.runtime), m.options) is not None:
            return True
        return batches.asks_batched(
            m, reg.models, runtimes.get
        )  # waits on one (image-kind asking Claude): the wait lane runs them together
    except Exception:
        return False


def _send(executor, jobs):
    """Queue [(role, params, model, options)] and return their ids in order: each run of jobs on the same role, model and options in one
    bulk call (one batch on a model with a batch API), one by one on an executor without submit_many (a test's stand-in)."""
    many = getattr(executor, "submit_many", None)
    if many is None:
        return [executor.submit(r, p, m, o) for r, p, m, o in jobs]
    ids, i = [], 0
    while i < len(jobs):
        r, _, m, o = jobs[i]
        j = i
        while j < len(jobs) and jobs[j][0] == r and jobs[j][2] == m and jobs[j][3] == o:
            j += 1
        ids += many(r, [p for _, p, _, _ in jobs[i:j]], m, o)
        i = j
    return ids


def _chunks(executor, todo, size, role_model):
    """`todo` cut into the lots queued together: every job on a model with a batch API in one lot (one batch, waited on together: a batch
    answers in minutes, 32 of them one after another would take an hour), the rest `size` at a time, so the GPU queue holds a chunk, not an
    eval (Jonathan, 2026-11-28: all evals batch)."""
    test = getattr(executor, "batchable", None)
    seen = {}

    def batched(t):
        rm = role_model(t)
        if rm not in seen:
            seen[rm] = bool(test and test(*rm))
        return seen[rm]

    bulk = [t for t in todo if batched(t)]
    rest = [t for t in todo if not batched(t)]
    out = [bulk] if bulk else []
    out += [rest[i : i + size] for i in range(0, len(rest), size)]
    return out


class SchedulerExecutor:
    """Runs eval jobs in this process's scheduler (the service, and tests)."""

    def __init__(self, scheduler, app="evals"):
        self.s, self.app = scheduler, app

    def submit(self, role, params, model, options):
        return self.submit_many(role, [params], model, options)[0]

    def submit_many(self, role, items, model, options):
        # low priority, in one call: on a model with a batch API the lot goes as one batch (half price; batches.py)
        return self.s.submit_many(role, [explicit(p) for p in items], self.app, "low", model, options or None)

    def batchable(self, role, model):
        try:
            return self.s.batcher.one_lot(self.s.registry.resolve(role, model, self.app))
        except Exception:  # an unknown role or model: the submit says why
            return False

    def wait(self, job_id):
        while True:
            j = self.s.wait(job_id, 60)
            if j["status"] not in ("queued", "running"):
                return j


class ClientExecutor:
    """Runs eval jobs through a running service (the CLI): they queue behind, and are run by, the one GPU worker like any app's."""

    def __init__(self, client, app="evals"):
        self.sm, self.app = client, app

    def submit(self, role, params, model, options):
        return self.submit_many(role, [params], model, options)[0]

    def submit_many(self, role, items, model, options):
        return self.sm.submit_many(role, [explicit(p) for p in items], self.app, "low", model, options or None)

    def batchable(self, role, model):
        return _batchable(role, model)

    def wait(self, job_id):
        return self.sm.wait_job(job_id)


# ---- analysis -----------------------------------------------------------------------------------------------------------------------------
def outputs_for(spec, engine, dataset=None):
    """{candidate: [(output, error) per item]} and the items (each with its run seconds under _run_s for the baseline's latency; per candidate
    in `runs`). Items not yet run by a candidate are None."""
    ds = dataset or load_dataset(spec.dataset, engine=engine)
    out, runs = {}, {}
    for c in spec.candidates:
        keys = [result_key(spec, c, it) for it in ds.items]
        have = cached(engine, keys)
        views = _with_stage_costs(engine, [have[k].output if k in have else None for k in keys]) if c.stages else None
        out[c.name] = [
            (scored_view(spec, views[i] if views is not None else have[k].output), have[k].error) if k in have else None
            for i, k in enumerate(keys)
        ]
        runs[c.name] = [dict(run_s=have[k].run_s, load_s=have[k].load_s) if k in have else None for k in keys]
    return ds, out, runs


def judgments(engine, experiment, current=None):
    """(a, b, winner) of the experiment's judgments by people (a model judge's verdicts are apart: evals.judges); with `current` ({(candidate,
    item): result key}) only those of outputs that are still the candidates' (a changed model, params or dataset, or a forgotten and regenerated
    output, makes a new key, and the old judgments stop counting)."""
    with session(engine) as s:
        rows = list(
            s.scalars(select(EvalJudgment).where(EvalJudgment.experiment == experiment, EvalJudgment.judge.is_(None)))
        )
    if current is None:
        return [(j.a, j.b, j.winner) for j in rows]
    return [
        (j.a, j.b, j.winner)
        for j in rows
        if j.a_key and j.b_key and current.get((j.a, j.item_id)) == j.a_key and current.get((j.b, j.item_id)) == j.b_key
    ]


def analyse(spec, engine, dataset=None, seed=None, progress=None):
    """Everything a report says, as data: per candidate the value and interval of every metric, the comparison with the baseline, the decision.
    `progress(step, done, total)` is told each candidate's scoring and comparison as it starts (the page shows it while it waits)."""
    tell = progress or (lambda step, done, total: None)
    ds, outs, runs = outputs_for(spec, engine, dataset)
    names = [c.name for c in spec.candidates]
    ran = [
        n for n in names if n == spec.baseline or any(o is not None for o in outs[n])
    ]  # a candidate with no output at all is not run yet: it waits
    base = spec.baseline
    on_base = [i for i in range(len(ds.items)) if outs[base][i] is not None]
    # Each candidate is compared with the baseline on the items BOTH have (paired), not only on the items every candidate has: a candidate run on a
    # sample (`items = N`, e.g. a cloud model with a small allowance) gets wider intervals from its fewer items, and does not shrink the others'.
    shared = {n: on_base if n == base else [i for i in on_base if outs[n][i] is not None] for n in names}

    def its(n, on=None):
        return [dict(ds.items[i], _run_s=(runs[n][i] or {}).get("run_s")) for i in shared[on or n]]

    def oo(n, on=None):
        return [outs[n][i] for i in shared[on or n]]

    res = dict(
        experiment=spec.to_json(),
        dataset=dict(
            ds.to_json(),
            compared=len(on_base),
            every=sum(1 for i in on_base if all(outs[n][i] is not None for n in ran)),
            not_run=[n for n in names if n not in ran],
        ),
        candidates={},
        comparisons={},
        metrics={m: M.METRICS[m].to_json() for m in spec.metrics},
    )
    steps = 2 * len(names)
    for k, n in enumerate(names):
        tell(f"scoring {n} ({', '.join(m for m in spec.metrics if m != 'judged')})", k, steps)
        done = sum(o is not None for o in outs[n])
        loads = [r["load_s"] for r in runs[n] if r and r.get("load_s")]
        res["candidates"][n] = dict(
            done=done,
            compared=len(shared[n]) if n in ran else 0,
            sample=spec.candidate(n).items,
            failed=sum(1 for o in outs[n] if o and o[1]),
            load_s=max(loads) if loads else None,
            metrics={m: M.summarise(m, its(n), oo(n), seed) for m in spec.metrics if m != "judged"}
            if shared[n] and n in ran
            else {},
        )
    current = {(c.name, it["id"]): result_key(spec, c, it) for c in spec.candidates for it in ds.items}
    j = judgments(engine, spec.name, current)
    jcomp = {n: judged_vs(j, n, spec.baseline) for n in names if n != spec.baseline}
    if "judged" in spec.metrics:
        for n in names:
            res["candidates"][n]["metrics"]["judged"] = judged_share(j, n)
    pvals = []
    for k, n in enumerate(names):
        if n == base or not shared[n] or n not in ran:
            continue
        tell(f"comparing {n} with {base}", len(names) + k, steps)
        items = [ds.items[i] for i in shared[n]]
        res["comparisons"][n] = {
            m: dict(M.compare(m, items, oo(base, n), oo(n), seed), items=len(items))
            for m in spec.metrics
            if m not in ("latency_s", "judged")
        }  # latency: each side's own run time, below
        if "latency_s" in spec.metrics:
            a = [M.METRICS["latency_s"].score(it, *o) for it, o in zip(its(base, n), oo(base, n))]
            b = [M.METRICS["latency_s"].score(it, *o) for it, o in zip(its(n), oo(n))]
            r = S.paired_diff(
                [x if x is not None else float("nan") for x in a],
                [y if y is not None else float("nan") for y in b],
                seed=seed,
            )
            r["improves"] = None if r["n"] == 0 else (True if r["high"] < 0 else False if r["low"] > 0 else None)
            res["comparisons"][n]["latency_s"] = r
        if "judged" in spec.metrics:
            res["comparisons"][n]["judged"] = jcomp.get(n) or judged_vs([], n, base)
        pvals.append((n, res["comparisons"][n][spec.primary]["p"]))
    for (n, _), adj in zip(pvals, S.holm([p for _, p in pvals])):
        res["comparisons"][n][spec.primary]["p_holm"] = adj
    for n in res[
        "comparisons"
    ]:  # the guards hold a candidate to the baseline on the same items, so a sample is held to a like value
        res["candidates"][n]["baseline_on_items"] = {
            g: M.summarise(g, its(base, n), oo(base, n), seed)["value"] for g in spec.guards
        }
    res["decision"] = decide(spec, res, lambda n: ([ds.items[i] for i in shared[n]], oo(base, n), oo(n)), base)
    if j:
        res["judgments"] = dict(
            n=len(j), strength={k: list(v) for k, v in S.bradley_terry_ci(j, names, b=500, seed=seed).items()}
        )
    if spec.judges:
        from stratamodels.evals import judges as J

        res["judges"] = J.summary(spec, engine, current, names, base)
    return res


def _tally(j, n, against=None):
    """(wins, losses, ties) of candidate n in judgments j, against one other candidate or any."""
    w = l = t = 0
    for a, b, win in j:
        if n not in (a, b) or a == b or (against is not None and against not in (a, b)):
            continue
        if win == n:
            w += 1
        elif win == "tie":
            t += 1
        else:
            l += 1
    return w, l, t


def judged_share(j, n):
    """Share of all its judged pairs a candidate won (ties half), with its Wilson interval."""
    w, l, t = _tally(j, n)
    k = w + l + t
    v, lo, hi = S.wilson(w + t / 2, k) if k else (float("nan"),) * 3
    return dict(value=v, low=lo, high=hi, n=k)


def judged_vs(j, n, base):
    """Head to head with the baseline: the share of their pairs n won (ties half) minus one half, its Wilson interval, a two-sided sign test on
    the decided pairs; improves when the whole interval is above one half."""
    import math

    w, l, t = _tally(j, n, base)
    k = w + l + t
    if not k:
        return dict(
            n=0, wins=0, losses=0, ties=0, diff=float("nan"), low=float("nan"), high=float("nan"), p=1.0, improves=None
        )
    v, lo, hi = S.wilson(w + t / 2, k)
    d = w + l
    p = min(1.0, 2 * sum(math.comb(d, i) for i in range(0, min(w, l) + 1)) / 2**d) if d else 1.0
    return dict(
        n=k,
        wins=w,
        losses=l,
        ties=t,
        mean_a=1 - v,
        mean_b=v,
        diff=v - 0.5,
        low=lo - 0.5,
        high=hi - 0.5,
        p=p,
        improves=True if lo > 0.5 else False if hi < 0.5 else None,
    )


def decide(spec, res, pair, base):
    """Per candidate: 'adopt' (better on the primary metric beyond min_effect with the interval clear of 0, and within every guard), 'reject'
    (worse, or a guard broken), or 'unclear' with the items an answer would need. The overall recommendation is the adoptable candidate with the
    biggest improvement, else keep the baseline."""
    m = M.METRICS[spec.primary]
    sign = -1 if m.better == "lower" else 1
    out = {}
    for n, comp in res["comparisons"].items():
        c = comp[spec.primary]
        gain = sign * c["diff"] if c["n"] else float("nan")
        broken = []
        for g, limit in spec.guards.items():
            bv = (res["candidates"][n].get("baseline_on_items") or {}).get(
                g, res["candidates"][base]["metrics"][g]["value"]
            )
            cv = res["candidates"][n]["metrics"][g]["value"]
            if bv is None or cv is None or bv != bv or cv != cv:
                continue  # no observations on one side: nothing to hold the guard to
            ratio = f"{cv / bv:.2f}x" if bv else f"{cv:g} against 0"
            if M.METRICS[g].better == "lower" and cv > limit * bv + 1e-12:
                broken.append(f"{g} {ratio} the baseline (limit {limit:g}x)")  # a baseline of 0 failures allows none
            if M.METRICS[g].better == "higher" and cv < bv / limit - 1e-12:
                broken.append(f"{g} {ratio} the baseline (limit 1/{limit:g})")
        if broken:
            verdict, why = "reject", "; ".join(broken)
        elif c["improves"] is True and gain >= spec.min_effect:
            verdict, why = (
                "adopt",
                f"{spec.primary} better by {_fmt(m, gain)} (95 % interval {_fmt(m, min(sign * c['low'], sign * c['high']))} to {_fmt(m, max(sign * c['low'], sign * c['high']))})",
            )
        elif c["improves"] is True:
            verdict, why = (
                "reject",
                f"better by only {_fmt(m, gain)}, under the {_fmt(m, spec.min_effect)} worth a change",
            )
        elif c["improves"] is False:
            verdict, why = "reject", f"{spec.primary} worse by {_fmt(m, -gain)}"
        else:
            need = None
            if m.shape == "judged" and spec.min_effect:
                need = math.ceil(
                    (0.98 / spec.min_effect) ** 2
                )  # pairs with the baseline for a 95 % interval of +-min_effect
            elif m.shape != "dataset" and spec.min_effect:
                items, base_oo, cand_oo = pair(n)  # the items this candidate shares with the baseline
                d = [
                    (
                        lambda x, y: (
                            None
                            if x is None or y is None
                            else (y[0] / max(y[1], 1) - x[0] / max(x[1], 1))
                            if m.shape == "ratio"
                            else float(y) - float(x)
                        )
                    )(m.score(it, *a), m.score(it, *b))
                    for it, a, b in zip(items, base_oo, cand_oo)
                ]
                need = S.items_needed(d, spec.min_effect)
            unit = "judged pairs with the baseline" if m.shape == "judged" else "items"
            verdict, why = (
                "unclear",
                f"difference {_fmt(m, gain)} on {c['n']} items, interval includes no change"
                + (f"; about {need} {unit} would show a {_fmt(m, spec.min_effect)} difference" if need else ""),
            )
        out[n] = dict(verdict=verdict, why=why, gain=gain)
    best = max((n for n, v in out.items() if v["verdict"] == "adopt"), key=lambda n: out[n]["gain"], default=None)
    return dict(per_candidate=out, recommendation=best or base, change=best is not None)


def _fmt(m, v):
    if v is None or v != v:
        return "n/a"
    return f"{v * 100:.2f} points" if m.unit == "%" else f"{v:.3f}{' ' + m.unit if m.unit else ''}"
