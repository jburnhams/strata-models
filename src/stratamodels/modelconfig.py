"""The Model config table: each model's size group, its priority within it, and the capabilities it takes, which routing's model groups read (routing.group_members,
scheduler groups). Seeded from catalogue.toml (routing.model_tags) and then kept in the database, where the Model config page edits them.

A row the catalogue seeds follows the catalogue until someone edits it on the page (`edited`); an edited row is never overwritten by a seed.
Jonathan, 2026-12-07: the sizes and capabilities are stored, viewed and changed in the database, not only in the code."""

import time

import sqlalchemy as sa

from stratamodels import routing
from stratamodels.db import session
from stratamodels.db.models import ModelConfig, ModelRow

CAPABILITIES = ("tools", "images", "audio")
SIZES = routing.SIZES  # a model has any of these (several at once: routing.groups_of), or none
MAX_PRIORITY = 9999


class ConfigError(ValueError):
    """A size, capability or priority the table does not take."""


def seed(engine, catalogue, registry, clock=time.time):
    """Add a row for each registry model that has none, and refresh the rows the catalogue still owns (not edited here). Returns the number of
    rows written."""
    tags = routing.model_tags(catalogue, registry)
    written = 0
    with session(engine) as s:
        rows = {r.key: r for r in s.scalars(sa.select(ModelConfig))}
        for key in registry.models:
            if "~" in key or key not in tags:
                continue
            t = tags[key]
            row = rows.get(key)
            if row is None:
                s.add(
                    ModelConfig(
                        key=key,
                        size=t["size"],
                        capabilities=list(t["capabilities"]),
                        priority=t["priority"],
                        updated_at=clock(),
                        edited=False,
                    )
                )
                written += 1
            elif not row.edited and (
                row.size != t["size"]
                or sorted(row.capabilities) != sorted(t["capabilities"])
                or row.priority != t["priority"]
            ):
                row.size, row.capabilities, row.updated_at = t["size"], list(t["capabilities"]), clock()
                row.priority = t["priority"]
                written += 1
        s.commit()
    return written


def load(engine):
    """{model key: {"size", "capabilities", "priority"}} for every row: the overrides routing reads (a priority of None: the catalogue's)."""
    return {k: {f: r[f] for f in ("size", "capabilities", "priority")} for k, r in rows(engine).items()}


def rows(engine):
    """{model key: {"size", "capabilities", "priority", "edited"}} for every row (the page reads whether a row was edited)."""
    with session(engine) as s:
        return {
            r.key: {
                "size": r.size,
                "capabilities": list(r.capabilities),
                "priority": r.priority,
                "edited": bool(r.edited),
            }
            for r in s.scalars(sa.select(ModelConfig))
        }


def size_of(engine, key):
    """The groups a model's row names (a comma-separated tag), or "" when it has none or no row."""
    with session(engine) as s:
        row = s.get(ModelConfig, key.split("~")[0])  # a variant (key~hash) is its base model
        return row.size if row is not None else ""


def save(engine, key, size, capabilities, priority=None, clock=time.time):
    """Set a model's size, capabilities and priority in the group (edited: a later seed leaves them alone; a priority of None follows the
    catalogue's). Raises ConfigError for a value the table does not take, and LookupError for a model the registry does not have."""
    size = routing.tag_of(size)  # a list of groups or the comma-separated tag; the groups keep their order
    bad_sizes = [g for g in routing.groups_of(size) if g not in routing.SIZES]
    if bad_sizes:
        raise ConfigError(f"a group is one of {', '.join(repr(x) for x in routing.SIZES)}, not {bad_sizes[0]!r}")
    bad = sorted(set(capabilities) - set(CAPABILITIES))
    if bad:
        raise ConfigError(f"capabilities are {', '.join(CAPABILITIES)}, not {', '.join(bad)}")
    if priority is not None and not 1 <= priority <= MAX_PRIORITY:
        raise ConfigError(f"priority is between 1 and {MAX_PRIORITY}, not {priority}")
    with session(engine) as s:
        if s.get(ModelRow, key) is None:
            raise LookupError(f"no model {key!r}")
        row = s.get(ModelConfig, key)
        if row is None:
            row = ModelConfig(key=key, updated_at=clock())
            s.add(row)
        row.size, row.capabilities, row.priority = size, sorted(set(capabilities)), priority
        row.updated_at, row.edited = clock(), True
        s.commit()
        return {
            "key": key,
            "size": row.size,
            "capabilities": list(row.capabilities),
            "priority": row.priority,
            "edited": True,
        }
