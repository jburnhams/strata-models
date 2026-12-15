"""The registry: which model serves each role, and every model the service knows. The service reads it from its tables (models, roles,
model_roles, preferences: `Registry.from_db`); `models.toml` (in this package, with the data folder's `models.toml` merged over it table by table)
is the SEED: `seed()` adds what is new and updates rows from the file while nobody has edited them here (from the web app, the API or the CLI),
so a model added to the file in a pull request still arrives, and a choice made here is not undone by the next start.
A model whose runtime is not one this service implements is still listed ("known, not served here yet"): the Models page shows which apps
still load it themselves, which is the to-do list for moving them over."""

import dataclasses
import hashlib
import json
import os
import time
import tomllib

from stratamodels import runtimes, settings

BUILTIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.toml")


class RegistryError(ValueError):
    """The registry file is wrong, or a job asked for a role or model that does not exist."""


_LLAMA_DEFAULT_CTX = {
    "llama-server": 8192,
    "llama-embed": 2048,
    "svg-draw": 8192,
}  # what runtimes/llama.py and llamaembed.py load with when `ctx` is not set


@dataclasses.dataclass(frozen=True)
class Model:
    key: str
    runtime: str
    name: str
    roles: tuple
    vram_gb: float
    licence: str = ""
    source: str = ""
    used_by: tuple = ()
    options: dict = dataclasses.field(default_factory=dict)
    context_tokens: int | None = (
        None  # how many tokens the model reads at once, where known (an agent compacts its history before it fills)
    )
    capabilities: tuple = ()  # what the model can do that a role may need (`json-schema`, ...): roles with `needs` are matched against it

    @property
    def context(self):
        """The context size in tokens, or None when it is not known: the catalogue's `context_tokens`, else what a llama.cpp model is loaded with
        (its `ctx`, or its runtime's default, changed by a `-c` / `--ctx-size` in its own `args`, which come last on the command line)."""
        if self.context_tokens:
            return self.context_tokens
        default = _LLAMA_DEFAULT_CTX.get(self.runtime)
        if default is None:
            return None
        ctx = self.options.get("ctx", default)
        args = [str(a) for a in self.options.get("args") or ()]
        for i, a in enumerate(args):
            if a in ("-c", "--ctx-size") and i + 1 < len(args) and args[i + 1].isdigit():
                ctx = int(args[i + 1])
            elif a.startswith("--ctx-size=") and a.split("=", 1)[1].isdigit():
                ctx = int(a.split("=", 1)[1])
        return int(ctx) if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0 else None

    @property
    def served(self):
        return self.runtime in runtimes.RUNTIMES

    @property
    def settings_hash(self):
        """A short hash of what decides this model's output besides the job's params: its runtime, file and load options. A job keeps it
        (`jobs.settings_hash`) and the registry shows it per role, so an app's cache made under other settings of the same key is made again."""
        return settings_hash(self.runtime, self.name, self.options)

    def to_json(self):
        return dict(
            key=self.key,
            runtime=self.runtime,
            name=self.name,
            roles=list(self.roles),
            vram_gb=self.vram_gb,
            licence=self.licence,
            source=self.source,
            used_by=list(self.used_by),
            options=self.options,
            context_tokens=self.context_tokens,
            capabilities=list(self.capabilities),
            context=self.context,
            settings_hash=self.settings_hash,
            served=self.served,
        )


@dataclasses.dataclass(frozen=True)
class Role:
    """A job kind. `model` is the first pick. A role with `needs` is MATCHED: every model with those capabilities (and, where its context is known,
    at least `min_context` tokens) may serve it, so a new role needs no edit on each model. A `pinned` role names the one model that serves
    it with no list and no capability match (the role is that model: speech-restore). Pinning bars nobody: a model that lists the role (an eval
    candidate) still serves it, and the pinned model still serves any other role it lists or matches; it only stops capability matching adding more."""

    key: str
    description: str
    model: str
    needs: tuple = ()
    min_context: int | None = None
    pinned: bool = False

    def to_json(self):
        return dict(
            key=self.key,
            description=self.description,
            model=self.model,
            needs=list(self.needs),
            min_context=self.min_context,
            pinned=self.pinned,
        )

    def missing(self, model):
        """What `model` lacks to serve this matched role: capability names and, where its context is known and too small, `context >= N`."""
        out = [c for c in self.needs if c not in model.capabilities]
        ctx = model.context
        if self.min_context and ctx is not None and ctx < self.min_context:
            out.append(f"context >= {self.min_context}")
        return out


def settings_hash(runtime, name, options):
    """12 hex digits of sha256 over the runtime, the model file and the load options (key order does not count)."""
    return hashlib.sha256(
        json.dumps(dict(runtime=runtime, name=name, options=options or {}), sort_keys=True, default=str).encode()
    ).hexdigest()[:12]


def _merge(base, extra):
    out = {k: dict(v) for k, v in base.items()}
    for k, v in extra.items():
        out[k] = {**out.get(k, {}), **v}
    return out


def _read(path):
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as e:
        raise RegistryError(f"{path}: {e}")


@dataclasses.dataclass(frozen=True)
class Preference:
    app: str
    role: str
    model: str | None = None
    params: dict = dataclasses.field(default_factory=dict)
    note: str = ""

    def to_json(self):
        return dataclasses.asdict(self)


class Registry:
    def __init__(self, roles, models, preferences=None, lenient=False):
        """Derive which models serve each role (a model's own `roles` list, the roles it matches by capability, the roles pinned to it) and check
        that every role's first pick serves it. A bad role raises, or with `lenient` (the tables, which another branch's rows can leave
        inconsistent) is left out and named in `problems`, so one bad row does not stop the service."""
        models = self._with_needs(
            roles, models
        )  # roles the catalogue grants from offer traits (routing.grant_needs), before this file's own matching
        self.problems = []
        self.problem_keys = []  # the role of each problem, so a before/after comparison is by role, not by the message's text
        derived = {}
        for k, m in models.items():
            serves = list(
                m.roles
            )  # a model's own list still counts, pinned role or not: evals run other candidates under a pinned role
            for r in roles.values():
                if r.key in serves:
                    continue
                if (r.pinned and r.model == k) or (r.needs and not r.pinned and not r.missing(m)):
                    serves.append(r.key)
            derived[k] = dataclasses.replace(m, roles=tuple(serves)) if tuple(serves) != tuple(m.roles) else m
        self.models, self.preferences = derived, dict(preferences or {})
        self.roles = {}
        for k, r in roles.items():
            problem = self._problem(r)
            if problem is None:
                self.roles[k] = r
            elif lenient:
                self.problems.append(problem)
                self.problem_keys.append(k)
            else:
                raise RegistryError(problem)

    def _problem(self, r):
        """Why role `r` cannot be served by its first pick, or None."""
        m = self.models.get(r.model)
        if m is None:
            return f"role {r.key!r} names model {r.model!r}, which is not in the registry"
        if r.key in m.roles:
            return None
        if r.needs and not r.pinned and r.missing(m):
            return f"role {r.key!r} names model {r.model!r}, which lacks what it needs: {', '.join(r.missing(m))}"
        return f"role {r.key!r} names model {r.model!r}, whose roles are {list(m.roles)}: it does not list that role"

    @staticmethod
    def _with_needs(roles, models):
        """A model whose catalogue offer meets what a role needs serves that role without naming it (routing.grant_needs)."""
        from stratamodels import routing

        try:
            cat = routing.Catalogue.load()
        except routing.CatalogueError:
            return models
        return routing.grant_needs(cat, roles, models) if cat.role_needs else models

    @classmethod
    def from_dict(cls, d):
        models = {}
        for k, m in (d.get("models") or {}).items():
            try:
                models[k] = Model(
                    key=k,
                    runtime=str(m["runtime"]),
                    name=str(m.get("name", k)),
                    roles=tuple(m.get("roles") or ()),
                    vram_gb=float(m.get("vram_gb", 1.0)),
                    licence=str(m.get("licence", "")),
                    source=str(m.get("source", "")),
                    used_by=tuple(m.get("used_by") or ()),
                    options=dict(m.get("options") or {}),
                    context_tokens=_context_tokens(m.get("context_tokens")),
                    capabilities=tuple(str(c) for c in m.get("capabilities") or ()),
                )
            except (KeyError, TypeError, ValueError) as e:
                raise RegistryError(f"model {k!r}: {e!r}")
        roles = {}
        for k, r in (d.get("roles") or {}).items():
            if "model" not in r:
                raise RegistryError(f"role {k!r} names no model")
            try:
                roles[k] = Role(
                    key=k,
                    description=str(r.get("description", "")),
                    model=str(r["model"]),
                    needs=tuple(str(c) for c in r.get("needs") or ()),
                    min_context=_context_tokens(r.get("min_context")),
                    pinned=bool(r.get("pinned", False)),
                )
            except (TypeError, ValueError) as e:
                raise RegistryError(f"role {k!r}: {e!r}")
        return cls(roles, models)

    @classmethod
    def load(cls, builtin=BUILTIN, override=None):
        """The built-in registry with the data folder's `models.toml` merged over it."""
        base = _read(builtin)
        extra = _read(override or os.path.join(settings.data_dir(), "models.toml"))
        return cls.from_dict(
            dict(
                roles=_merge(base.get("roles") or {}, extra.get("roles") or {}),
                models=_merge(base.get("models") or {}, extra.get("models") or {}),
            )
        )

    def preference(self, app, role):
        return self.preferences.get((app, role))

    def resolve(self, role, model=None, app=None):
        """The model a job for `role` runs on: `model` if it is listed under that role, else the app's preferred one, else the role's own. Raises
        RegistryError otherwise."""
        if role not in self.roles:
            raise RegistryError(f"no role {role!r} (known: {', '.join(sorted(self.roles))})")
        pref = self.preference(app, role) if app else None
        key = model or (pref and pref.model) or self.roles[role].model
        m = self.models.get(key) or self.models.get(key.split("~")[0])
        if m is not None and m.key != key and "~" in key:
            m = None  # a variant that is not registered (yet) is not its base model
        if m is None or role not in m.roles:
            r = self.roles[role]
            if m is not None and r.needs and not r.pinned and r.missing(m):
                raise RegistryError(f"model {key!r} cannot serve role {role!r}: it lacks {', '.join(r.missing(m))}")
            raise RegistryError(f"model {key!r} does not serve role {role!r}")
        if not m.served:
            raise RegistryError(
                f"model {key!r} ({m.runtime}) is known but not served here yet; the apps listed load it themselves"
            )
        return m

    def variant(self, key, options):
        """`key` with some load options changed (an eval candidate: det_size 1024, int8): a model of its own, `key~<hash>`, loaded and freed apart
        from the original. Registered on first use; listed on the Models page while it exists."""
        import hashlib
        import json

        base = self.models.get(key)
        if base is None:
            raise RegistryError(f"no model {key!r}")
        if not options:
            return base
        merged = {**base.options, **options}
        vkey = f"{base.key}~{hashlib.sha256(json.dumps(merged, sort_keys=True).encode()).hexdigest()[:8]}"
        if vkey not in self.models:
            # A variant that loads with another `ctx` is not the catalogue's size: the catalogue's figure is dropped, the loaded one reported.
            keep = None if "ctx" in options else base.context_tokens
            self.models[vkey] = dataclasses.replace(
                base, key=vkey, options=merged, used_by=("evals",), context_tokens=keep
            )
        return self.models[vkey]

    def to_json(self):
        return dict(
            roles=[
                dict(r.to_json(), settings_hash=m.settings_hash if (m := self.models.get(r.model)) else None)
                for r in self.roles.values()
            ],
            models=[m.to_json() for m in self.models.values()],
            preferences=[p.to_json() for p in self.preferences.values()],
            problems=list(
                self.problems
            ),  # roles left out because no model can serve them (a stale row): visible, not silent
        )

    @classmethod
    def from_db(cls, engine, keep=None):
        """The registry in the database; `keep` (the registry this replaces) hands over its variants (`key~hash`, built at run time, never stored).
        A role the rows leave unservable is left out and named in `problems`, so a stale row does not stop the service."""
        from stratamodels.db import session

        with session(engine) as s:
            reg = _read_rows(s)
        if keep is not None:
            reg.models.update({k: v for k, v in keep.models.items() if "~" in k and k.split("~")[0] in reg.models})
        return reg


def _read_rows(s):
    """The registry the rows of session `s` make (lenient: what cannot be served is in `problems`)."""
    from sqlalchemy import select

    from stratamodels.db.models import ModelRole, ModelRow, RoleRow
    from stratamodels.db.models import Preference as P

    serves = {}
    for mr in s.scalars(select(ModelRole).order_by(ModelRole.model, ModelRole.position, ModelRole.role)):
        serves.setdefault(mr.model, []).append(mr.role)
    models = {
        r.key: Model(
            key=r.key,
            runtime=r.runtime,
            name=r.name,
            roles=tuple(serves.get(r.key, ())),
            vram_gb=float(r.vram_gb),
            licence=r.licence,
            source=r.source,
            used_by=tuple(r.used_by or ()),
            options=dict(r.options or {}),
            context_tokens=r.context_tokens,
            capabilities=tuple(r.capabilities or ()),
        )
        for r in s.scalars(select(ModelRow).order_by(ModelRow.key))
    }
    roles = {
        r.key: Role(
            key=r.key,
            description=r.description,
            model=r.model,
            needs=tuple(r.needs or ()),
            min_context=r.min_context,
            pinned=bool(r.pinned),
        )
        for r in s.scalars(select(RoleRow).order_by(RoleRow.key))
    }
    prefs = {
        (p.app, p.role): Preference(
            app=p.app, role=p.role, model=p.model, params=dict(p.params or {}), note=p.note or ""
        )
        for p in s.scalars(select(P).order_by(P.app, P.role))
    }
    return Registry(roles, models, prefs, lenient=True)


# ---- the tables -------------------------------------------------------------------------------------------------------------------------------
def _hash(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:32]


def _context_tokens(v):
    """A context size as a whole number of tokens, or None when it is not known (absent, null, empty or 0). Anything else that is not a
    positive whole number (a bool, a fraction, a negative) is refused."""
    if v is None or v == "" or (not isinstance(v, bool) and v == 0):
        return None
    if isinstance(v, bool) or (isinstance(v, float) and not v.is_integer()):
        raise ValueError(f"context_tokens {v!r} is not a whole number of tokens")
    n = int(v)
    if n < 0:
        raise ValueError(f"context_tokens {v!r} is negative")
    return n


def _model_fields(k, m):
    m = Model(
        key=k,
        runtime=str(m["runtime"]),
        name=str(m.get("name", k)),
        roles=tuple(m.get("roles") or ()),
        vram_gb=float(m.get("vram_gb", 1.0)),
        licence=str(m.get("licence", "")),
        source=str(m.get("source", "")),
        used_by=tuple(m.get("used_by") or ()),
        options=dict(m.get("options") or {}),
        context_tokens=_context_tokens(m.get("context_tokens")),
        capabilities=tuple(str(c) for c in m.get("capabilities") or ()),
    )
    return dict(
        runtime=m.runtime,
        name=m.name,
        vram_gb=m.vram_gb,
        licence=m.licence,
        source=m.source,
        used_by=list(m.used_by),
        options=m.options,
        context_tokens=m.context_tokens,
        capabilities=list(m.capabilities),
    ), list(m.roles)


def _set_roles(s, key, roles):
    from sqlalchemy import delete

    from stratamodels.db.models import ModelRole

    s.execute(delete(ModelRole).where(ModelRole.model == key))
    for i, r in enumerate(dict.fromkeys(roles)):
        s.add(ModelRole(model=key, role=str(r), position=i))


def file_dict(builtin=BUILTIN, override=None):
    """models.toml with the data folder's merged over it, as one dict (roles, models)."""
    base = _read(builtin)
    extra = _read(override or os.path.join(settings.data_dir(), "models.toml"))
    return dict(
        roles=_merge(base.get("roles") or {}, extra.get("roles") or {}),
        models=_merge(base.get("models") or {}, extra.get("models") or {}),
    )


# Runtimes that were replaced: (new runtime, options to add). An edited database row keeps its edits but must not keep a runtime the service no
# longer has, or its role would stop being served.
RENAMED_RUNTIMES = {"faster-whisper": ("venv-worker", {"worker": "whisper", "venv": "whisper"})}


def _migrate_runtime(row, now):
    new = RENAMED_RUNTIMES.get(row.runtime)
    if new is None:
        return False
    row.runtime = new[0]
    row.options = {**new[1], **(row.options or {})}
    row.updated_at = now
    return True


def seed(engine, builtin=BUILTIN, override=None, clock=time.time, log=None):
    """Bring models.toml into the tables: entries not in the database are added; an entry whose text changed since it was last imported updates
    its row, unless the row was edited here (then the database's choice stands, and the skip is reported). Returns {added, updated, kept}."""
    from sqlalchemy import select

    from stratamodels.db import session
    from stratamodels.db.models import ModelRow, RoleRow

    d = file_dict(builtin, override)
    Registry.from_dict(d)  # a broken file is refused before anything is written
    out = dict(added=[], updated=[], kept=[], problems=[])
    now = clock()
    with session(engine) as s:
        before = set(_read_rows(s).problem_keys)  # what was already broken is not this seed's doing
        for k, m in d["models"].items():
            h = _hash(m)
            fields, roles = _model_fields(k, m)
            row = s.get(ModelRow, k)
            if row is None:
                s.add(ModelRow(key=k, updated_at=now, seed_hash=h, **fields))
                s.flush()
                _set_roles(s, k, roles)
                out["added"].append(f"model {k}")
            elif row.seed_hash != h:
                if row.edited:
                    if _migrate_runtime(
                        row, now
                    ):  # a runtime that is gone: an edited row still moves to its successor, its edits kept
                        out["updated"].append(f"model {k} (runtime {row.runtime})")
                        continue
                    out["kept"].append(f"model {k}")
                    continue
                for f, v in fields.items():
                    setattr(row, f, v)
                row.seed_hash, row.updated_at = h, now
                _set_roles(s, k, roles)
                out["updated"].append(f"model {k}")
        s.flush()
        for k, r in d["roles"].items():
            h = _hash(r)
            row = s.get(RoleRow, k)
            if row is None:
                s.add(
                    RoleRow(
                        key=k,
                        model=str(r["model"]),
                        description=str(r.get("description", "")),
                        updated_at=now,
                        seed_hash=h,
                        needs=[str(c) for c in r.get("needs") or ()],
                        min_context=_context_tokens(r.get("min_context")),
                        pinned=bool(r.get("pinned", False)),
                    )
                )
                out["added"].append(f"role {k}")
            elif row.seed_hash != h:
                if row.edited:
                    out["kept"].append(f"role {k}")
                    continue
                row.model, row.description, row.seed_hash, row.updated_at = (
                    str(r["model"]),
                    str(r.get("description", "")),
                    h,
                    now,
                )
                row.needs = [str(c) for c in r.get("needs") or ()]
                row.min_context = _context_tokens(r.get("min_context"))
                row.pinned = bool(r.get("pinned", False))
                out["updated"].append(f"role {k}")
        s.flush()
        reg = _read_rows(s)  # file and database each valid can still merge into a broken registry
        problems = reg.problems
        edited = {r.key for r in s.scalars(select(RoleRow)) if r.edited}
        hurt = [p for p, k in zip(problems, reg.problem_keys, strict=True) if k not in before and k in edited]
        if hurt:  # a choice made here would be broken: refuse, as before
            s.rollback()
            raise RegistryError(
                f"models.toml not imported (nothing written): with the rows edited here it would leave the registry inconsistent: {hurt[0]}"
            )
        out["problems"] = (
            problems  # a role no model can serve (a row left by another branch): reported, not allowed to stop the rest
        )
        s.commit()
    if log and out["problems"]:
        log(f"registry seed: roles no model can serve (left out): {out['problems']}")
    if log and (out["added"] or out["updated"] or out["kept"]):
        log(
            f"registry seed: added {len(out['added'])}, updated {len(out['updated'])}, kept as edited here {out['kept'] or 'none'}"
        )
    return out


def _edit(engine, fn):
    """Run an edit and refuse it (nothing written) if it leaves a role on a model that is missing or does not serve it."""
    from sqlalchemy.exc import IntegrityError

    from stratamodels.db import session

    with session(engine) as s:
        before = set(_read_rows(s).problem_keys)  # a stale row that was already there must not stop an unrelated edit
        try:
            fn(s)
            s.flush()
        except IntegrityError as e:
            s.rollback()
            raise RegistryError(
                f"refused: a role or preference would name a model that is not in the registry ({e.orig})"
            )
        try:
            _check(s, before)
        except RegistryError:
            s.rollback()
            raise
        s.commit()
    return Registry.from_db(engine)


def _check(s, before=()):
    """Raise RegistryError if the rows in this session leave a role on a model that is missing or cannot serve it, other than the problems
    that `before` (read ahead of the edit) already named."""
    reg = _read_rows(s)
    new = [p for p, k in zip(reg.problems, reg.problem_keys, strict=True) if k not in before]
    if new:
        raise RegistryError(new[0])


def set_role(engine, key, model=None, description=None, needs=None, min_context=None, pinned=None, clock=time.time):
    """Choose the model for a role (or create the role) and, optionally, what it needs (`needs`: capability names; `min_context`: tokens, 0 clears
    it; `pinned`); the row stops following models.toml."""
    from stratamodels.db.models import RoleRow

    def fn(s):
        row = s.get(RoleRow, key)
        if row is None:
            if not model:
                raise RegistryError(f"a new role {key!r} needs a model")
            s.add(
                RoleRow(
                    key=key,
                    model=model,
                    description=description or "",
                    updated_at=clock(),
                    edited=True,
                    needs=[str(c) for c in needs or ()],
                    min_context=_context_tokens(min_context),
                    pinned=bool(pinned),
                )
            )
            return
        if model is not None:
            row.model = model
        if description is not None:
            row.description = description
        if needs is not None:
            row.needs = [str(c) for c in needs]
        if min_context is not None:
            row.min_context = _context_tokens(min_context)
        if pinned is not None:
            row.pinned = bool(pinned)
        row.edited, row.updated_at = True, clock()

    try:
        return _edit(engine, fn)
    except ValueError as e:  # a negative or fractional min_context: a client's mistake (400), not a crash
        if isinstance(e, RegistryError):
            raise
        raise RegistryError(f"role {key!r}: {e}")


MODEL_FIELDS = (
    "runtime",
    "name",
    "vram_gb",
    "licence",
    "source",
    "used_by",
    "options",
    "context_tokens",
    "capabilities",
)


def save_model(engine, key, roles=None, clock=time.time, **fields):
    """Add a model or change some of its fields (and, with `roles`, the roles it may serve); the row stops following models.toml."""
    from stratamodels.db.models import ModelRow

    bad = set(fields) - set(MODEL_FIELDS)
    if bad:
        raise RegistryError(f"unknown model fields {sorted(bad)}")
    if "~" in key:
        raise RegistryError("a key with ~ is a variant, built at run time")

    def fn(s):
        row = s.get(ModelRow, key)
        if row is None:
            if "runtime" not in fields:
                raise RegistryError(f"a new model {key!r} needs a runtime")
            f, _ = _model_fields(key, dict(fields))
            s.add(ModelRow(key=key, updated_at=clock(), edited=True, **f))
            s.flush()
        else:
            cur = {f: getattr(row, f) for f in MODEL_FIELDS}
            f, _ = _model_fields(key, {**cur, **fields})
            for k, v in f.items():
                setattr(row, k, v)
            row.edited, row.updated_at = True, clock()
        if roles is not None:
            _set_roles(s, key, list(roles))

    try:
        return _edit(engine, fn)
    except (KeyError, TypeError, ValueError) as e:
        if isinstance(e, RegistryError):
            raise
        raise RegistryError(f"model {key!r}: {e!r}")


def follow_seed(engine, kind, key):
    """Let a model or role follow models.toml again (its edits are replaced at the next seed)."""
    from stratamodels.db import session
    from stratamodels.db.models import ModelRow, RoleRow

    with session(engine) as s:
        row = s.get(ModelRow if kind == "model" else RoleRow, key)
        if row is None:
            raise RegistryError(f"no {kind} {key!r}")
        row.edited, row.seed_hash = False, None
        s.commit()


def set_preference(engine, app, role, model=None, params=None, note=None, clock=time.time):
    """An app's own model and default params for a role (both None: remove the preference)."""
    from sqlalchemy import select

    from stratamodels.db import session
    from stratamodels.db.models import Preference as P

    reg = Registry.from_db(engine)
    if role not in reg.roles:
        raise RegistryError(f"no role {role!r}")
    if model is not None:
        reg.resolve(role, model)
    if params is not None and not isinstance(params, dict):
        raise RegistryError("params is an object")
    with session(engine) as s:
        row = s.scalar(select(P).where(P.app == app, P.role == role))
        if model is None and not params:
            if row is not None:
                s.delete(row)
        elif row is None:
            s.add(P(app=app, role=role, model=model, params=params or None, note=note, updated_at=clock()))
        else:
            row.model, row.params, row.note, row.updated_at = model, params or None, note, clock()
        s.commit()
    return Registry.from_db(engine)
