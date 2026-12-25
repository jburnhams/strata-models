"""The service's settings: rows of the `settings` table once the service has its database (`bind(engine)`, done by Store.connect); before that,
and for a run without the database (`serve --memory`, the CLI's offline commands, tests), one JSON file, `~/.strata-models/settings.json` (the
folder can be moved with STRATAMODELS_HOME). The first bind copies that file's values into an empty table, once (a marker row records it).

  data_dir        where the service keeps its own files (registry override, logs). Default: `data/` in this repository (gitignored).
  models_dir      where model weights are downloaded and read from, shared by every runtime. Default: `~/models`.
  vram_reserve_gb VRAM left for the desktop and for processes outside the service, on top of what they already use. Default: 1.0.
  gpu_jobs        GPU jobs that may run at once (on different models, when they fit in the budget together). Default: 2. 1 is one at a time.
  cpu_jobs        jobs for zero-VRAM models (recorded outputs, CPU models, cloud CLIs) that may run at once, beside the GPU's. Default: 4.
  whole_card_gb   a model or lease that needs more than this runs with the whole card to itself, the reserve ignored (to try models too big
                  to budget for, at their own risk). Default: 10.0.
  keep_ready_gb   GPU memory that may hold the models most often wanted, loaded while nothing is queued (keepready.py); 0: none
  idle_unload_min minutes after its last job that a loaded model is unloaded, whatever it runs on, giving back its GPU memory and RAM (the next
                  job loads it again, 3 to 10 s for most). Default: 30. 0 keeps models until the room is needed.
  faces_min_score the face store's bar on the detector's score: faces under it are kept but never searched, grouped, suggested or proposed.
                  Default: 0.7 (below it toddlers' and blurred faces matched the wrong person: docs/progress.md, faces propose).
  faces_min_px    the same bar on size: the shorter side of a face's box, in its picture's pixels. Default: 40 (ArcFace aligns faces to
                  112 px; smaller ones are mostly crowd and background). 0 turns either bar off.
  claude_budget_usd, gemini_budget_usd, meta_budget_usd, subq_budget_usd, liquid_budget_usd, openrouter_budget_usd, cloudflare_budget_usd   what a cloud API key may spend per period (spend.py); a call whose worst case does not fit what is
                  left is refused. Default: 0 (nothing runs until a budget is set).
  claude_rollover, gemini_rollover, meta_rollover, subq_rollover, liquid_rollover, openrouter_rollover, cloudflare_rollover       YYYY-MM-DD: a day the budget starts again, repeated monthly on that day of the month. Unset: the
                  budget is one pot that only goes down. (NVIDIA NIM is free and only rate-limited: no budget.)
  cloudflare_free_neurons   the Neurons Cloudflare Workers AI gives free each UTC day (default 10,000, about $0.11; both Workers plans). They are used
                  first; a call past them needs cloudflare_budget_usd (spend.py). 0: no free allowance counted.

Environment variables override the file: STRATAMODELS_DATA, STRATAMODELS_MODELS, STRATAMODELS_VRAM_RESERVE_GB, STRATAMODELS_GPU_JOBS,
STRATAMODELS_CPU_JOBS, STRATAMODELS_WHOLE_CARD_GB, STRATAMODELS_IDLE_UNLOAD_MIN, STRATAMODELS_KEEP_READY_GB, STRATAMODELS_FACES_MIN_SCORE, STRATAMODELS_FACES_MIN_PX. The database is chosen by strata_python.db:
STRATA_DB_URL, else STRATAMODELS_DATABASE_URL, else schema `stratamodels` of the shared database named in STRATA_DB_DATABASE over the local
socket (a real Postgres only with STRATA_DB_LIVE=1, set in the service unit)."""

import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULTS = dict(
    data_dir=os.path.join(REPO, "data"),
    models_dir=os.path.join("~", "models"),
    vram_reserve_gb="1.0",
    gpu_jobs="2",
    cpu_jobs="4",
    whole_card_gb="10.0",
    idle_unload_min="30",
    keep_ready_gb="8",
    faces_min_score="0.7",
    faces_min_px="40",
    claude_budget_usd="0",
    claude_rollover="",
    gemini_budget_usd="0",
    gemini_rollover="",
    meta_budget_usd="0",
    meta_rollover="",
    subq_budget_usd="0",
    subq_rollover="",
    liquid_budget_usd="0",
    liquid_rollover="",
    cloudflare_budget_usd="0",
    cloudflare_rollover="",
    cloudflare_free_neurons="10000",
    openrouter_budget_usd="0",
    openrouter_rollover="",
)
ENV = dict(
    data_dir="STRATAMODELS_DATA",
    models_dir="STRATAMODELS_MODELS",
    vram_reserve_gb="STRATAMODELS_VRAM_RESERVE_GB",
    gpu_jobs="STRATAMODELS_GPU_JOBS",
    cpu_jobs="STRATAMODELS_CPU_JOBS",
    whole_card_gb="STRATAMODELS_WHOLE_CARD_GB",
    idle_unload_min="STRATAMODELS_IDLE_UNLOAD_MIN",
    keep_ready_gb="STRATAMODELS_KEEP_READY_GB",
    faces_min_score="STRATAMODELS_FACES_MIN_SCORE",
    faces_min_px="STRATAMODELS_FACES_MIN_PX",
    claude_budget_usd="STRATAMODELS_CLAUDE_BUDGET_USD",
    claude_rollover="STRATAMODELS_CLAUDE_ROLLOVER",
    gemini_budget_usd="STRATAMODELS_GEMINI_BUDGET_USD",
    gemini_rollover="STRATAMODELS_GEMINI_ROLLOVER",
    meta_budget_usd="STRATAMODELS_META_BUDGET_USD",
    meta_rollover="STRATAMODELS_META_ROLLOVER",
    subq_budget_usd="STRATAMODELS_SUBQ_BUDGET_USD",
    subq_rollover="STRATAMODELS_SUBQ_ROLLOVER",
    liquid_budget_usd="STRATAMODELS_LIQUID_BUDGET_USD",
    liquid_rollover="STRATAMODELS_LIQUID_ROLLOVER",
    cloudflare_budget_usd="STRATAMODELS_CLOUDFLARE_BUDGET_USD",
    cloudflare_rollover="STRATAMODELS_CLOUDFLARE_ROLLOVER",
    cloudflare_free_neurons="STRATAMODELS_CLOUDFLARE_FREE_NEURONS",
    openrouter_budget_usd="STRATAMODELS_OPENROUTER_BUDGET_USD",
    openrouter_rollover="STRATAMODELS_OPENROUTER_ROLLOVER",
)
BUDGETED = ("claude", "gemini", "meta", "subq", "liquid", "openrouter", "cloudflare")  # the keys that cost money
KNOWN = tuple(DEFAULTS)


def home():
    return os.environ.get("STRATAMODELS_HOME") or os.path.join(os.path.expanduser("~"), ".strata-models")


def _path():
    return os.path.join(home(), "settings.json")


_engine = None
IMPORTED = "_imported"  # a row (not a setting) marking that the file was copied in


_rows = None  # (read at, rows): the table read again at most every TTL_S, and at once after a save here
TTL_S = 5.0  # a change saved by another process (the CLI's `settings set`) shows within this


def bind(engine):
    """Keep the settings in this database from now on (None: back to the file). Copies the file's settings in when the table is empty."""
    global _engine, _rows
    _engine, _rows = None, None
    if engine is None:
        return
    from sqlalchemy import func, select
    from sqlalchemy.orm import Session

    from stratamodels.db.models import Setting

    with Session(engine) as s:
        if (
            s.get(Setting, IMPORTED) is None
        ):  # the file is copied in once: settings reset to their defaults later stay reset
            import time

            if not s.scalar(
                select(func.count()).select_from(Setting)
            ):  # a table with rows from before this marker was imported already
                for k, v in _file().items():
                    if k in KNOWN:
                        s.add(Setting(key=k, value=str(v), updated_at=time.time()))
            s.add(Setting(key=IMPORTED, value=_path(), updated_at=time.time()))
            s.commit()
    _engine = engine


def engine():
    """The database the settings are bound to (the service's own), or None when they live in the file."""
    return _engine


def _db_rows():
    """The table's settings, kept for TTL_S: data_dir() is asked for per eval item ("{data}" params, datasets_dir), and a read of the table each
    time was 500 of the evals list's 640 queries (2026-11-24)."""
    global _rows
    import time

    hit = _rows
    if hit is not None and time.monotonic() - hit[0] < TTL_S:
        return dict(hit[1])
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from stratamodels.db.models import Setting

    with _lock(), Session(_engine) as s:
        rows = {r.key: r.value for r in s.scalars(select(Setting)) if r.key != IMPORTED}
    _rows = (time.monotonic(), rows)
    return dict(rows)


def _lock():
    import contextlib

    return (
        getattr(_engine, "stratamodels_lock", None) or contextlib.nullcontext()
    )  # the in-memory store shares one connection: take its lock


def load():
    if _engine is not None:
        return _db_rows()
    return _file()


def _file():
    try:
        with open(_path(), encoding="utf8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    return d if isinstance(d, dict) else {}


def save(changes):
    """Merge `changes` (known keys only) into the settings file; returns the saved settings. A None value removes the setting (back to its default)."""
    d = load()
    for k, v in changes.items():
        if k not in KNOWN:
            raise KeyError(f"unknown setting {k!r}")
        if k in ("vram_reserve_gb", "whole_card_gb", "keep_ready_gb") and v is not None:
            _gb(k, v)  # refuse a bad number before it is written
        if k == "idle_unload_min" and v is not None:
            _minutes(k, v)
        if k == "faces_min_score" and v is not None:
            v = _score(k, v)
        if k == "faces_min_px" and v is not None:
            v = _px(k, v)
        if k in ("gpu_jobs", "cpu_jobs") and v is not None:
            v = _slots(k, v)
        if k == "cloudflare_free_neurons" and v is not None:
            v = _neurons(k, v)
        if k.endswith("_budget_usd") and v is not None:
            v = _usd(k, v)
        if k.endswith("_rollover") and v is not None:
            v = _date(k, v) or None  # "" clears it
        if v is None:
            d.pop(k, None)
        else:
            d[k] = str(v)
    if _engine is not None:
        import time

        from sqlalchemy.orm import Session

        from stratamodels.db.models import Setting

        with _lock(), Session(_engine) as s:
            for k in changes:
                row = s.get(Setting, k)
                if k not in d:
                    if row is not None:
                        s.delete(row)
                elif row is None:
                    s.add(Setting(key=k, value=d[k], updated_at=time.time()))
                else:
                    row.value, row.updated_at = d[k], time.time()
            s.commit()
        global _rows
        _rows = None
        return d
    os.makedirs(home(), exist_ok=True)
    tmp = _path() + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(d, f, indent=1)
    os.replace(tmp, _path())
    return d


def _raw(key):
    return os.environ.get(ENV[key]) or load().get(key) or DEFAULTS[key]


def _folder(key):
    p = os.path.abspath(os.path.expanduser(_raw(key)))
    os.makedirs(p, exist_ok=True)
    return p


def data_dir():
    """The folder that holds the service's own files (created when asked for)."""
    return _folder("data_dir")


def models_dir():
    """The one folder every runtime downloads weights into (created when asked for)."""
    return _folder("models_dir")


def _gb(key, v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number of GB, not {v!r}")
    if not 0 <= f <= 64:
        raise ValueError(f"{key} must be between 0 and 64")
    return f


def _gb_setting(key):
    try:
        return _gb(key, _raw(key))
    except ValueError:
        return float(DEFAULTS[key])


def vram_reserve_gb():
    """GB of VRAM the service never fills, so the desktop keeps working."""
    return _gb_setting("vram_reserve_gb")


def whole_card_gb():
    """GB above which a model or lease gets the whole card to itself instead of a share of the budget."""
    return _gb_setting("whole_card_gb")


def _minutes(key, v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number of minutes, not {v!r}")
    if not 0 <= f <= 1440:
        raise ValueError(f"{key} must be between 0 and 1440")
    return f


def idle_unload_min():
    """Minutes after its last job that a loaded model is unloaded (0: never, only when the room is needed)."""
    try:
        return _minutes("idle_unload_min", _raw("idle_unload_min"))
    except ValueError:
        return float(DEFAULTS["idle_unload_min"])


def keep_ready_gb():
    """GB of the card that may hold the models kept ready (0: none)."""
    return _gb_setting("keep_ready_gb")


def _score(key, v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a detector score from 0 to 1, not {v!r}")
    if not 0 <= f <= 1:
        raise ValueError(f"{key} must be between 0 and 1")
    return f


def _px(key, v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number of pixels, not {v!r}")
    if not 0 <= f <= 1000:
        raise ValueError(f"{key} must be between 0 and 1000")
    return f


def _neurons(key, v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number of neurons, not {v!r}")
    if not 0 <= f <= 1e9:
        raise ValueError(f"{key} must be between 0 and 1,000,000,000")
    return int(f)


def free_neurons(provider):
    """The Neurons a provider gives free each UTC day (Cloudflare Workers AI: 10,000 on the Free and the Paid plan); 0 turns the free allowance off."""
    try:
        return _neurons(f"{provider}_free_neurons", _raw(f"{provider}_free_neurons"))
    except (ValueError, KeyError):
        return 0


def faces_min_score():
    """The face store's bar on the detector's score (0: none)."""
    try:
        return _score("faces_min_score", _raw("faces_min_score"))
    except ValueError:
        return float(DEFAULTS["faces_min_score"])


def faces_min_px():
    """The face store's bar on a face's shorter side, in its picture's pixels (0: none)."""
    try:
        return _px("faces_min_px", _raw("faces_min_px"))
    except ValueError:
        return float(DEFAULTS["faces_min_px"])


def _slots(key, v):
    try:
        n = int(str(v).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a whole number of jobs, not {v!r}")
    if not 1 <= n <= 16:
        raise ValueError(f"{key} must be between 1 and 16")
    return n


def jobs(key):
    """How many jobs of a lane (`gpu_jobs` or `cpu_jobs`) the scheduler runs at once."""
    try:
        return _slots(key, _raw(key))
    except ValueError:
        return int(DEFAULTS[key])


def _usd(key, v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number of US dollars, not {v!r}")
    if not 0 <= f <= 100000:
        raise ValueError(f"{key} must be between 0 and 100000")
    return f


def _date(key, v):
    import datetime

    v = str(v).strip()
    if not v:
        return ""
    try:
        return datetime.date.fromisoformat(v).isoformat()
    except ValueError:
        raise ValueError(f"{key} must be a date, YYYY-MM-DD, not {v!r}")


def budget(provider):
    """(USD a key may spend per period, its rollover date YYYY-MM-DD or None)."""
    try:
        usd = _usd(f"{provider}_budget_usd", _raw(f"{provider}_budget_usd"))
    except ValueError:
        usd = 0.0
    try:
        day = _date(f"{provider}_rollover", _raw(f"{provider}_rollover")) or None
    except ValueError:
        day = None
    return usd, day


def all_settings():
    return dict(
        data_dir=data_dir(),
        models_dir=models_dir(),
        vram_reserve_gb=vram_reserve_gb(),
        gpu_jobs=jobs("gpu_jobs"),
        cpu_jobs=jobs("cpu_jobs"),
        whole_card_gb=whole_card_gb(),
        idle_unload_min=idle_unload_min(),
        keep_ready_gb=keep_ready_gb(),
        faces_min_score=faces_min_score(),
        faces_min_px=faces_min_px(),
        **{k: v for p in BUDGETED for k, v in zip((f"{p}_budget_usd", f"{p}_rollover"), budget(p))},
        cloudflare_free_neurons=free_neurons("cloudflare"),
    )
