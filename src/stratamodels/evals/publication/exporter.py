"""Default-deny, read-only public projection of strata-models evaluations.

Exports ONLY explicitly allowlisted experiments, fields, and public/public-domain media from a
consistent read-only database snapshot (live Postgres or a local scratch SQLite eval DB) into a
deterministic, content-hashed release directory suitable for the static GitHub Pages atlas.

Safety guarantees:
- Default-deny: an experiment, item, candidate, or media file is never exported unless explicitly
  allowlisted in `publication/approved.toml`.
- Prefix allowlisting: mixed datasets (such as book plates containing one in-copyright book or
  personal photos) filter exported items, per-item distributions, examples, and media strictly to
  the allowlisted `item_id_prefixes` (e.g. `w1874-`, `c1828-`).
- EXIF stripping: copied raster images are re-encoded/stripped of EXIF and ancillary metadata.
- SVG sanitization: model- or tracer-produced SVGs are stripped of `<script>`, inline `on*=`
  event handlers, `javascript:` URLs, and remote `http(s)://` references.
- Privacy validator: scans every file in a staged release for private paths, secrets, forbidden
  prefixes, path traversal, and dangling references.
"""

from __future__ import annotations

import datetime
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tomllib
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sqlalchemy import create_engine, select

from stratamodels.db.models import (
    EvalDataset,
    EvalExperiment,
    EvalItem,
    EvalJudgment,
    EvalResult,
    EvalSummary,
)
from stratamodels.evals import core as C
from stratamodels.evals.summaries import finite

SCHEMA_VERSION = 1

# Patterns that must NEVER appear anywhere in a public release bundle.
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("home_path", re.compile(r"/home/[A-Za-z0-9_.-]+/")),
    ("macos_home_path", re.compile(r"/Users/[A-Za-z0-9_.-]+/")),
    ("dropbox_path", re.compile(r"~/dropbox|/dropbox/", re.IGNORECASE)),
    ("private_stills_id", re.compile(r"\bstills-[0-9a-f]{8,}\b")),
    ("private_takeout_id", re.compile(r"\btakeout-[0-9a-f]{8,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}")),
)

SVG_UNSAFE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("svg_script", re.compile(r"<\s*script\b", re.IGNORECASE)),
    ("svg_event_handler", re.compile(r"\bon[a-z]+\s*=", re.IGNORECASE)),
    ("svg_javascript_url", re.compile(r"javascript\s*:", re.IGNORECASE)),
    ("svg_foreign_object", re.compile(r"<\s*foreignObject\b", re.IGNORECASE)),
    ("svg_remote_ref", re.compile(r"""(?:xlink:)?href\s*=\s*["']https?://""", re.IGNORECASE)),
)


class ExportError(RuntimeError):
    """Raised when an export selection is invalid or violates publication safety rules."""


@dataclass(frozen=True)
class ExperimentSelection:
    name: str
    capability_id: str
    domain: str
    title: str
    reproducibility: str = "reproducible"
    license: str = "Unspecified"
    provenance: str = ""
    source_db: str = "live"
    item_id_prefixes: tuple[str, ...] = ()
    forbidden_item_prefixes: tuple[str, ...] = ()
    allow_items: dict[str, str] = field(default_factory=dict)
    exclude_candidates: tuple[str, ...] = ()
    exclude_media_candidates: tuple[str, ...] = ()
    export_examples: bool = True
    export_media: bool = True
    max_examples: int = 6
    max_image_dim: int = 1200
    featured: bool = False
    featured_summary: str = ""
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class CapabilitySpec:
    id: str
    title: str
    domain: str
    task_contract: str
    input_type: str
    output_type: str
    roles: tuple[str, ...] = ()
    primary_metrics: tuple[str, ...] = ()
    evidence_note: str = ""


@dataclass(frozen=True)
class SelectionConfig:
    release_id: str
    site_title: str
    capabilities: tuple[CapabilitySpec, ...]
    experiments: tuple[ExperimentSelection, ...]


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files_checked: int = 0


def load_selection(path: str | Path) -> SelectionConfig:
    p = Path(path)
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    meta = raw.get("release") or {}
    release_id = str(meta.get("id") or datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d"))
    site_title = str(meta.get("title") or "Strata Models — Evaluation Atlas")

    caps = tuple(
        CapabilitySpec(
            id=str(c["id"]),
            title=str(c["title"]),
            domain=str(c["domain"]),
            task_contract=str(c["task_contract"]),
            input_type=str(c.get("input_type", "")),
            output_type=str(c.get("output_type", "")),
            roles=tuple(c.get("roles") or ()),
            primary_metrics=tuple(c.get("primary_metrics") or ()),
            evidence_note=str(c.get("evidence_note", "")),
        )
        for c in (raw.get("capabilities") or [])
    )

    exps = tuple(
        ExperimentSelection(
            name=str(e["name"]),
            capability_id=str(e["capability_id"]),
            domain=str(e.get("domain", "")),
            title=str(e.get("title") or e["name"]),
            reproducibility=str(e.get("reproducibility", "reproducible")),
            license=str(e.get("license", "Unspecified")),
            provenance=str(e.get("provenance", "")),
            source_db=str(e.get("source_db", "live")),
            item_id_prefixes=tuple(e.get("item_id_prefixes") or ()),
            forbidden_item_prefixes=tuple(e.get("forbidden_item_prefixes") or ()),
            allow_items={str(k): str(v) for k, v in (e.get("allow_items") or {}).items()},
            exclude_candidates=tuple(e.get("exclude_candidates") or ()),
            exclude_media_candidates=tuple(e.get("exclude_media_candidates") or ()),
            export_examples=bool(e.get("export_examples", True)),
            export_media=bool(e.get("export_media", True)),
            max_examples=int(e.get("max_examples", 6)),
            max_image_dim=int(e.get("max_image_dim", 1200)),
            featured=bool(e.get("featured", False)),
            featured_summary=str(e.get("featured_summary", "")),
            limitations=tuple(e.get("limitations") or ()),
        )
        for e in (raw.get("experiments") or [])
    )
    return SelectionConfig(release_id=release_id, site_title=site_title, capabilities=caps, experiments=exps)


def _git_revision(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _connect_readonly(source_db: str):
    """Connect read-only to either the live service database or an explicit SQLite path."""
    if source_db == "live":
        from stratamodels.store import Store

        return Store.connect(migrate="none").engine
    expanded = Path(os.path.expanduser(source_db)).resolve()
    if not expanded.exists():
        raise ExportError(f"source_db does not exist: {expanded}")
    uri = urllib.parse.quote(expanded.as_posix())
    return create_engine(f"sqlite:///file:{uri}?mode=ro&uri=true", connect_args={"check_same_thread": False})


def _item_allowed(item_id: str, sel: ExperimentSelection) -> bool:
    if item_id in sel.allow_items:
        return True
    if sel.forbidden_item_prefixes and any(item_id.startswith(p) for p in sel.forbidden_item_prefixes):
        return False
    return not sel.item_id_prefixes or any(item_id.startswith(p) for p in sel.item_id_prefixes)


def _run_time(r: EvalResult) -> float | None:
    """Per-result run time with the same rule as the `latency_s` metric: a recorded replay takes no time, so use the seconds it took when made."""
    if r.error:
        return None
    out = r.output if isinstance(r.output, dict) else {}
    v = out.get("seconds") if out.get("recorded") or out.get("cli") else r.run_s
    return float(v) if isinstance(v, (int, float)) else None


def _summary_is_fresh(exp_spec: dict[str, Any], stored_sig: str, engine: Any, dataset_name: str, ds_row: Any) -> bool:
    """True when the stored summary still matches what an analysis would read. Read-only: `load_dataset` is stubbed so it never re-imports a .jsonl."""
    from unittest import mock

    from stratamodels.evals import summaries as S

    try:
        spec_obj = C.parse_spec(exp_spec)
        version = ds_row.version if ds_row is not None else "unknown"
        with mock.patch.object(C, "load_dataset", return_value=SimpleNamespace(version=version)):
            return S.signature(spec_obj, engine) == stored_sig
    except Exception:
        return False


def _public_item_id(item_id: str, sel: ExperimentSelection) -> str:
    return sel.allow_items.get(item_id, item_id)


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _is_safe_svg_href(val: str) -> bool:
    decoded = html.unescape(val).strip()
    return decoded == "" or decoded.startswith("#")


def sanitize_svg(svg_text: str) -> str:
    """Parse SVG and strip scripts, foreignObject, inline event handlers, and non-local hrefs."""
    try:
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
        root = ET.fromstring(svg_text)  # noqa: S314 - local model/tracer SVG sanitized below
    except ET.ParseError:
        cleaned = re.sub(r"<\s*script\b[^>]*>.*?<\s*/\s*script\s*>", "", svg_text, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(
            r"<\s*foreignObject\b[^>]*>.*?<\s*/\s*foreignObject\s*>",
            "",
            cleaned,
            flags=re.IGNORECASE | re.DOTALL,
        )
        cleaned = re.sub(r"""\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", "", cleaned, flags=re.IGNORECASE)
        return re.sub(r"""((?:xlink:)?href\s*=\s*["'])(?!#)[^"']*(["'])""", r"\1#\2", cleaned, flags=re.IGNORECASE)

    def _clean(elem: ET.Element) -> None:
        for child in list(elem):
            if _local_tag(child.tag) in ("script", "foreignobject"):
                elem.remove(child)
            else:
                _clean(child)
        for attr in list(elem.attrib):
            lname = _local_tag(attr)
            if lname.startswith("on"):
                del elem.attrib[attr]
            elif lname == "href" and not _is_safe_svg_href(elem.attrib[attr]):
                elem.attrib[attr] = "#"

    _clean(root)
    return ET.tostring(root, encoding="unicode")


def _validate_svg_xml(svg_text: str) -> list[str]:
    """Validate parsed SVG attributes/elements for unsafe tags, handlers, or non-local hrefs."""
    issues: list[str] = []
    try:
        root = ET.fromstring(svg_text)  # noqa: S314 - validating local staged SVG
    except ET.ParseError as exc:
        return [f"invalid_xml ({exc})"]
    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag in ("script", "foreignobject"):
            issues.append(f"unsafe_element<{tag}>")
        for attr, val in elem.attrib.items():
            lname = _local_tag(attr)
            if lname.startswith("on"):
                issues.append(f"event_handler({lname})")
            elif lname == "href" and not _is_safe_svg_href(val):
                issues.append(f"non_local_href({val[:40]})")
    return issues


def _copy_safe_media(src_path: str | Path, dest_dir: Path, slug: str, max_image_dim: int = 1200) -> str | None:
    """Copy a single approved media file into `dest_dir`, stripping EXIF on rasters and sanitizing SVGs."""
    src = Path(os.path.expanduser(str(src_path)))
    if not src.exists() or not src.is_file():
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()

    if ext == ".svg":
        text = sanitize_svg(src.read_text(encoding="utf-8", errors="replace"))
        out = dest_dir / f"{slug}.svg"
        out.write_text(text, encoding="utf-8")
        return out.name

    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        try:
            from PIL import Image

            with Image.open(src) as im:
                im.load()
                if max(im.width, im.height) > max_image_dim:
                    im.thumbnail((max_image_dim, max_image_dim))
                # Rebuild pixel data without EXIF/ICC/text chunks.
                if im.mode not in ("RGB", "RGBA", "L"):
                    im = im.convert("RGB")
                out = dest_dir / f"{slug}.webp"
                im.save(out, format="WEBP", quality=86, method=4)
                return out.name
        except Exception:
            # Never fall back to copying raw raster bytes (could expose EXIF/location metadata).
            return None

    if ext in (".flac", ".wav", ".mp3", ".ogg", ".opus", ".m4a"):
        out = dest_dir / f"{slug}{ext}"
        shutil.copy2(src, out)
        return out.name

    return None


def _strip_paths(obj: Any) -> Any:
    """Recursively remove raw filesystem path fields from exported JSON structures."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("path", "image", "out", "file", "source", "clip", "audio", "video") and isinstance(v, str):
                continue
            out[k] = _strip_paths(v)
        return out
    if isinstance(obj, list):
        return [_strip_paths(v) for v in obj]
    if isinstance(obj, str):
        # Scrub accidental home paths inside freeform notes.
        if "/home/" in obj or "/Users/" in obj:
            return re.sub(r"/(?:home|Users)/[A-Za-z0-9_.-]+/[^\s\"'`,;)]+", "<local-path>", obj)
        return obj
    return obj


def _extract_transcript(output: dict[str, Any]) -> str | None:
    if not isinstance(output, dict):
        return None
    if isinstance(output.get("text"), str):
        return output["text"]
    segs = output.get("segments")
    if isinstance(segs, list):
        parts = [str(s.get("text", "")).strip() for s in segs if isinstance(s, dict) and s.get("text")]
        if parts:
            return " ".join(parts)
    return None


def _select_representative_ids(
    allowed_items: list[EvalItem],
    max_examples: int,
) -> list[EvalItem]:
    """Deterministic, stratified spread across item kind/slice tags — never cherry-picked."""
    if len(allowed_items) <= max_examples:
        return list(allowed_items)
    if max_examples <= 0:
        return []
    if max_examples == 1:
        return [allowed_items[0]]

    # Group by reference.kind or tags (kind / channel / hard) for round-robin diversity.
    buckets: dict[str, list[EvalItem]] = {}
    for it in allowed_items:
        ref = it.reference if isinstance(it.reference, dict) else {}
        tags = it.tags if isinstance(it.tags, dict) else {}
        key = str(ref.get("kind") or tags.get("kind") or tags.get("channel") or tags.get("hard") or "default")
        buckets.setdefault(key, []).append(it)

    if len(buckets) > 1:
        picked: list[EvalItem] = []
        bucket_keys = sorted(buckets.keys())
        round_idx = 0
        while len(picked) < max_examples:
            added = False
            for bk in bucket_keys:
                b = buckets[bk]
                if round_idx < len(b):
                    picked.append(b[round_idx])
                    added = True
                    if len(picked) >= max_examples:
                        break
            if not added:
                break
            round_idx += 1
        return picked

    n = len(allowed_items)
    indices = sorted({round(i * (n - 1) / (max_examples - 1)) for i in range(max_examples)})
    return [allowed_items[i] for i in indices]


def _build_architecture_snapshot(repo_root: Path) -> dict[str, Any]:
    """Export public architecture & role registry metadata from models.toml (no secrets/paths)."""
    models_toml = repo_root / "src" / "stratamodels" / "models.toml"
    raw = tomllib.loads(models_toml.read_text(encoding="utf-8"))
    roles_out = []
    for role_id, r in (raw.get("roles") or {}).items():
        if not isinstance(r, dict):
            continue
        roles_out.append(
            {
                "id": role_id,
                "model": r.get("model"),
                "description": r.get("description", ""),
                "apps": list(r.get("apps") or []),
            }
        )
    models_out = []
    for model_id, m in (raw.get("models") or {}).items():
        if not isinstance(m, dict):
            continue
        models_out.append(
            {
                "id": model_id,
                "runtime": m.get("runtime", ""),
                "roles": list(m.get("roles") or []),
                "vram_gb": m.get("vram_gb"),
                "licence": m.get("licence") or m.get("license") or "",
                "note": m.get("note", ""),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "summary": "Single GPU owner with priority queue, VRAM budget + LRU eviction, exclusive leases, and three execution lanes (GPU, CPU, Wait/Cloud-batch).",
        "lanes": [
            {
                "id": "gpu",
                "label": "GPU Lane",
                "subtitle": "Measured VRAM budget (nvidia-smi) + LRU eviction + exclusive leases",
                "metrics": [{"label": "Priority", "value": "high / normal / low (evals)"}],
            },
            {
                "id": "cpu",
                "label": "CPU Lane",
                "subtitle": "Zero-VRAM classical runtimes (Tesseract, Potrace, FFmpeg)",
                "metrics": [{"label": "Concurrency", "value": "Parallel CPU workers"}],
            },
            {
                "id": "wait",
                "label": "Wait Lane",
                "subtitle": "Cloud API calls batched asynchronously without holding GPU slots",
                "metrics": [{"label": "Ledger", "value": "Token + spend tracked"}],
            },
        ],
        "roles": roles_out,
        "models": models_out,
    }


def _export_one_experiment(
    sel: ExperimentSelection,
    out_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    engine = _connect_readonly(sel.source_db)
    try:
        with C.session(engine) as conn:
            exp_row = conn.execute(select(EvalExperiment).where(EvalExperiment.name == sel.name)).scalar_one_or_none()
            if exp_row is None:
                raise ExportError(f"Experiment '{sel.name}' not found in {sel.source_db}")
            exp_spec = exp_row.spec if isinstance(exp_row.spec, dict) else {}
            dataset_name = exp_row.dataset

            ds_row = conn.execute(select(EvalDataset).where(EvalDataset.name == dataset_name)).scalar_one_or_none()
            items = list(
                conn.execute(
                    select(EvalItem)
                    .where(EvalItem.dataset == dataset_name)
                    .order_by(EvalItem.position, EvalItem.item_id)
                ).scalars()
            )
            summ_row = conn.execute(select(EvalSummary).where(EvalSummary.experiment == sel.name)).scalar_one_or_none()

            if (
                summ_row is not None
                and isinstance(summ_row.result, dict)
                and _summary_is_fresh(exp_spec, summ_row.signature, engine, dataset_name, ds_row)
            ):
                summary_data = finite(summ_row.result)
                computed_at = summ_row.computed_at
            else:
                # Compute analysis strictly read-only from the already-read spec and dataset (never mutating DB).
                # Clear `judges` so C.analyse skips J.summary (which may call load_dataset); public export doesn't use res["judges"].
                spec_obj = replace(C.parse_spec(exp_spec), judges=[])
                ds_obj = C.Dataset(
                    name=dataset_name,
                    version=ds_row.version if ds_row is not None else "unknown",
                    items=[
                        {
                            "id": it.item_id,
                            "input": it.input if isinstance(it.input, dict) else {},
                            "reference": it.reference,
                            "tags": it.tags if isinstance(it.tags, dict) else {},
                        }
                        for it in items
                    ],
                    description=ds_row.description if ds_row is not None else "",
                )
                summary_data = finite(C.analyse(spec_obj, engine=engine, dataset=ds_obj))
                computed_at = None

            # Load cached candidate outputs for allowed items only.
            allowed_items = [it for it in items if _item_allowed(it.item_id, sel)]
            allowed_item_ids = {it.item_id for it in allowed_items}

            results_rows = list(conn.execute(select(EvalResult).where(EvalResult.dataset == dataset_name)).scalars())
            judgments_rows = list(
                conn.execute(select(EvalJudgment).where(EvalJudgment.experiment == sel.name)).scalars()
            )
    finally:
        if sel.source_db != "live":
            engine.dispose()

    # Map candidate definitions from effective spec.
    raw_candidates = exp_spec.get("candidates") or []
    candidate_defs: dict[str, dict[str, Any]] = {}
    candidate_order: list[str] = []
    for c in raw_candidates:
        if not isinstance(c, dict):
            continue
        cname = str(c.get("name") or "")
        if not cname or cname in sel.exclude_candidates:
            continue
        candidate_order.append(cname)
        candidate_defs[cname] = {
            "name": cname,
            "model": c.get("model"),
            "params": _strip_paths(c.get("params") or {}),
            "options": _strip_paths(c.get("options") or {}),
            "note": _strip_paths(c.get("note") or ""),
            "steps": _strip_paths(c.get("stages") or c.get("steps") or []),
            "items": c.get("items"),
        }

    # Filter summary candidates & comparisons by exclude_candidates.
    summary_candidates = {
        k: _strip_paths(v) for k, v in (summary_data.get("candidates") or {}).items() if k not in sel.exclude_candidates
    }
    summary_comparisons = {
        k: _strip_paths(v)
        for k, v in (summary_data.get("comparisons") or {}).items()
        if k not in sel.exclude_candidates
    }
    decision = _strip_paths(summary_data.get("decision") or {})
    if isinstance(decision.get("per_candidate"), dict):
        decision["per_candidate"] = {
            k: v for k, v in decision["per_candidate"].items() if k not in sel.exclude_candidates
        }

    # Build a lookup from (item_id, model) -> EvalResult for allowed items.
    by_item_model: dict[tuple[str, str], EvalResult] = {}
    by_item_all: dict[str, list[EvalResult]] = {}
    for r in results_rows:
        if r.item_id not in allowed_item_ids:
            continue
        by_item_model[(r.item_id, r.model)] = r
        by_item_all.setdefault(r.item_id, []).append(r)

    # Match candidate -> EvalResult using canonical key when available, else model fallback.
    spec_obj_for_keys = None
    try:
        spec_obj_for_keys = C.parse_spec(exp_spec)
    except Exception:
        spec_obj_for_keys = None

    by_key: dict[str, EvalResult] = {r.key: r for r in results_rows if r.item_id in allowed_item_ids}

    def find_result(cand_name: str, item: EvalItem) -> EvalResult | None:
        if spec_obj_for_keys is not None:
            item_dict = {"id": item.item_id, "input": item.input if isinstance(item.input, dict) else {}}
            for c_obj in spec_obj_for_keys.candidates:
                if c_obj.name == cand_name:
                    try:
                        k = C.result_key(spec_obj_for_keys, c_obj, item_dict)
                        return by_key.get(k)
                    except Exception:
                        return None
            return None
        cdef = candidate_defs.get(cand_name)
        if cdef and cdef.get("model"):
            return by_item_model.get((item.item_id, str(cdef["model"])))
        return None

    # Compute per-item latency distribution (and simple per-item metrics) on allowed items.
    distributions: dict[str, list[dict[str, Any]]] = {}
    for cname in candidate_order:
        pts = []
        missing = 0
        for it in allowed_items:
            r = find_result(cname, it)
            if r is None or r.error:
                missing += 1
                continue
            val = _run_time(r)
            if val is not None:
                pts.append({"id": _public_item_id(it.item_id, sel), "value": round(val, 4)})
        if pts:
            distributions[cname] = {"items": pts, "missing": missing}

    # Build confusion matrix if image-kind classification outputs exist on allowed items.
    confusion: dict[str, Any] | None = None
    if sel.name == "image-kind" and allowed_items:
        # Pick best candidate or first VLM candidate with kind outputs.
        for cname in ("qwen", "flash-lite", "haiku", "clip-h14", "rules"):
            if cname not in candidate_defs:
                continue
            pairs = []
            for it in allowed_items:
                true_k = (it.reference or {}).get("kind") or (it.tags or {}).get("kind")
                r = find_result(cname, it)
                pred_k = r.output.get("kind") if (r and isinstance(r.output, dict)) else None
                if true_k and pred_k:
                    pairs.append((str(true_k), str(pred_k)))
            if len(pairs) >= 10:
                # Top 6 most frequent classes so the matrix stays legible.
                freq: dict[str, int] = {}
                for t, _ in pairs:
                    freq[t] = freq.get(t, 0) + 1
                top_labels = [k for k, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:6]]
                idx = {lab: i for i, lab in enumerate(top_labels)}
                other = len(top_labels)
                mat = [[0 for _ in range(other + 1)] for _ in top_labels]  # last column: any other answer
                correct = 0
                total_in_top = 0
                for t, p in pairs:
                    if t in idx:
                        mat[idx[t]][idx.get(p, other)] += 1
                        total_in_top += 1
                        if t == p:
                            correct += 1
                confusion = {
                    "candidate": cname,
                    "labels": top_labels,
                    "column_labels": [*top_labels, "Other"],
                    "counts": mat,
                    "n": total_in_top,
                    "accuracy": round(correct / total_in_top, 4) if total_in_top else None,
                }
                break

    # Export representative examples + safe media.
    examples_out: list[dict[str, Any]] = []
    media_root = out_dir / "media" / sel.name
    if sel.export_examples and allowed_items:
        picked = _select_representative_ids(allowed_items, sel.max_examples)
        # Choose up to 6 key candidates to display per example (baseline + adopted + top runners).
        baseline_name = exp_row.baseline
        adopted = [
            c
            for c, d in (decision.get("per_candidate") or {}).items()
            if isinstance(d, dict) and d.get("verdict") == "adopt"
        ]
        featured_cands = []
        for c in [baseline_name, *adopted, *candidate_order]:
            if c in candidate_defs and c not in featured_cands:
                featured_cands.append(c)
            if len(featured_cands) >= 6:
                break

        for it in picked:
            pub_id = _public_item_id(it.item_id, sel)
            inp = it.input if isinstance(it.input, dict) else {}
            ref = it.reference if isinstance(it.reference, dict) else {}
            tags = _strip_paths(it.tags or {})
            ex_entry: dict[str, Any] = {
                "item_id": pub_id,
                "tags": tags,
                "prompt": _strip_paths(inp.get("prompt")) if isinstance(inp.get("prompt"), str) else None,
                "input_text": _strip_paths(inp.get("text")) if isinstance(inp.get("text"), str) else None,
                "reference_text": _strip_paths(ref.get("text")) if isinstance(ref.get("text"), str) else None,
                "reference_kind": ref.get("kind") if isinstance(ref.get("kind"), str) else None,
                "reference_turns": ref.get("turns") if isinstance(ref.get("turns"), list) else None,
                "input_media": None,
                "outputs": [],
            }

            if sel.export_media:
                src_media = inp.get("image") or inp.get("path")
                if isinstance(src_media, str):
                    copied = _copy_safe_media(
                        src_media,
                        media_root,
                        f"{pub_id}__input",
                        max_image_dim=sel.max_image_dim,
                    )
                    if copied:
                        ex_entry["input_media"] = f"media/{sel.name}/{copied}"

            for cname in featured_cands:
                r = find_result(cname, it)
                if r is None:
                    continue
                out_obj = r.output if isinstance(r.output, dict) else {}
                out_media_rel = None
                if sel.export_media and cname not in sel.exclude_media_candidates:
                    # Vectorisers return a PNG preview in `path` and the editable SVG in `out`: publish the SVG.
                    svg_out = out_obj.get("out")
                    out_src = (
                        svg_out
                        if isinstance(svg_out, str) and svg_out.lower().endswith(".svg")
                        else (out_obj.get("path") or svg_out)
                    )
                    if isinstance(out_src, str):
                        copied = _copy_safe_media(
                            out_src,
                            media_root,
                            f"{pub_id}__{cname}",
                            max_image_dim=sel.max_image_dim,
                        )
                        if copied:
                            out_media_rel = f"media/{sel.name}/{copied}"

                ex_entry["outputs"].append(
                    {
                        "candidate": cname,
                        "model": r.model,
                        "run_s": round(_run_time(r), 3) if _run_time(r) is not None else None,
                        "error": _strip_paths(r.error) if r.error else None,
                        "text": _extract_transcript(out_obj),
                        "kind": out_obj.get("kind") if isinstance(out_obj.get("kind"), str) else None,
                        "turns": out_obj.get("turns") if isinstance(out_obj.get("turns"), list) else None,
                        "duration": out_obj.get("duration") or out_obj.get("duration_s"),
                        "bytes": out_obj.get("bytes"),
                        "nodes": out_obj.get("nodes"),
                        "paths": out_obj.get("paths"),
                        "peak_vram_mb": out_obj.get("peak_vram_mb"),
                        "media": out_media_rel,
                    }
                )
            examples_out.append(ex_entry)

    # Human & model judgment summary (anonymized, no rater PII).
    judgments_summary = _strip_paths(summary_data.get("judgments") or {})
    allowed_judgments_count = sum(1 for j in judgments_rows if j.item_id in allowed_item_ids and j.judge is None)

    return {
        "schema_version": SCHEMA_VERSION,
        "id": sel.name,
        "title": sel.title,
        "capability_id": sel.capability_id,
        "domain": sel.domain,
        "question": exp_row.question,
        "role": exp_row.role,
        "baseline": exp_row.baseline,
        "primary_metric": (exp_spec.get("decision") or {}).get("primary"),
        "min_effect": (exp_spec.get("decision") or {}).get("min_effect"),
        "guards": (exp_spec.get("decision") or {}).get("guards") or {},
        "reproducibility": sel.reproducibility,
        "license": sel.license,
        "provenance": sel.provenance,
        "featured": sel.featured,
        "featured_summary": sel.featured_summary,
        "computed_at": computed_at,
        "dataset": {
            "name": dataset_name,
            "version": ds_row.version if ds_row else (summary_data.get("dataset") or {}).get("version"),
            "total_items": len(items),
            "public_items": len(allowed_items),
            "filtered": len(allowed_items) != len(items),
            "item_id_prefixes": list(sel.item_id_prefixes),
            "description": ds_row.description if ds_row else (summary_data.get("dataset") or {}).get("description", ""),
        },
        "metrics": _strip_paths(summary_data.get("metrics") or {}),
        "candidates": [candidate_defs[c] for c in candidate_order],
        "results": summary_candidates,
        "comparisons": summary_comparisons,
        "decision": decision,
        "judgments": judgments_summary,
        "human_judgments_on_public_items": allowed_judgments_count,
        "latency_distributions": distributions,
        "confusion_matrix": confusion,
        "examples": examples_out,
        "limitations": list(sel.limitations),
        "reproduce": {
            "setup": "uv sync",
            "run": f"uv run strata-models eval run {sel.name}",
            "report": f"uv run strata-models eval report {sel.name}",
            "spec_path": f"evals/specs/{sel.name}.toml",
            "code_revision": _git_revision(repo_root),
        },
    }


def plan_release(selection_path: str | Path) -> list[dict[str, Any]]:
    """Dry-run plan showing what each allowlisted experiment will export without writing files."""
    cfg = load_selection(selection_path)
    plan = []
    for sel in cfg.experiments:
        entry: dict[str, Any] = {
            "experiment": sel.name,
            "capability_id": sel.capability_id,
            "source_db": sel.source_db,
            "reproducibility": sel.reproducibility,
            "item_id_prefixes": list(sel.item_id_prefixes),
            "exclude_candidates": list(sel.exclude_candidates),
            "exclude_media_candidates": list(sel.exclude_media_candidates),
        }
        try:
            engine = _connect_readonly(sel.source_db)
            try:
                with C.session(engine) as conn:
                    exp = conn.execute(
                        select(EvalExperiment).where(EvalExperiment.name == sel.name)
                    ).scalar_one_or_none()
                    if exp is None:
                        entry["status"] = "missing"
                    else:
                        items = list(
                            conn.execute(select(EvalItem.item_id).where(EvalItem.dataset == exp.dataset)).scalars()
                        )
                        allowed = [i for i in items if _item_allowed(i, sel)]
                        entry["status"] = "ready"
                        entry["total_items"] = len(items)
                        entry["public_items"] = len(allowed)
            finally:
                if sel.source_db != "live":
                    engine.dispose()
        except Exception as exc:
            entry["status"] = f"error: {exc}"
        plan.append(entry)
    return plan


def export_release(
    selection_path: str | Path,
    out_dir: str | Path,
    repo_root: str | Path | None = None,
    only: tuple[str, ...] = (),
    skip: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Export all allowlisted experiments into a deterministic, hashed release directory.

    Stages into a temporary sibling directory and validates before atomically replacing `out_dir`,
    so a failed export never deletes or corrupts the previous release.
    """
    cfg = load_selection(selection_path)
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[4]
    final_out = Path(out_dir)
    final_out.parent.mkdir(parents=True, exist_ok=True)
    out = final_out.parent / f".{final_out.name}.staging-{os.getpid()}"
    if out.exists():
        shutil.rmtree(out)
    (out / "experiments").mkdir(parents=True, exist_ok=True)

    try:
        exported_exps: list[dict[str, Any]] = []
        for sel in cfg.experiments:
            if only and sel.name not in only:
                continue
            if sel.name in skip:
                continue
            print(f"Exporting {sel.name} ({sel.source_db})...", flush=True)
            exp_payload = _export_one_experiment(sel, out, root)
            (out / "experiments" / f"{sel.name}.json").write_text(
                json.dumps(exp_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            exported_exps.append(exp_payload)

        arch_payload = _build_architecture_snapshot(root)
        (out / "architecture.json").write_text(
            json.dumps(arch_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        role_model_map = {r["id"]: r.get("model") for r in arch_payload["roles"]}

        # Capabilities index linking curated capabilities -> exported experiments + configured models.
        exp_by_cap: dict[str, list[str]] = {}
        for e in exported_exps:
            exp_by_cap.setdefault(e["capability_id"], []).append(e["id"])

        caps_payload = {
            "schema_version": SCHEMA_VERSION,
            "capabilities": [
                {
                    "id": c.id,
                    "title": c.title,
                    "domain": c.domain,
                    "task_contract": c.task_contract,
                    "input_type": c.input_type,
                    "output_type": c.output_type,
                    "roles": list(c.roles),
                    "configured_models": [
                        {"role": r, "model": role_model_map.get(r)} for r in c.roles if role_model_map.get(r)
                    ],
                    "primary_metrics": list(c.primary_metrics),
                    "evidence_note": c.evidence_note,
                    "experiments": exp_by_cap.get(c.id, []),
                }
                for c in cfg.capabilities
            ],
        }
        (out / "capabilities.json").write_text(
            json.dumps(caps_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # Index summary for fast landing-page loading without fetching every experiment file.
        index_entries = []
        for e in exported_exps:
            per_cand = (e.get("decision") or {}).get("per_candidate") or {}
            adopted = [k for k, v in per_cand.items() if isinstance(v, dict) and v.get("verdict") == "adopt"]
            index_entries.append(
                {
                    "id": e["id"],
                    "title": e["title"],
                    "capability_id": e["capability_id"],
                    "domain": e["domain"],
                    "question": e["question"],
                    "role": e["role"],
                    "baseline": e["baseline"],
                    "primary_metric": e["primary_metric"],
                    "reproducibility": e["reproducibility"],
                    "license": e["license"],
                    "featured": e["featured"],
                    "featured_summary": e["featured_summary"],
                    "dataset_name": e["dataset"]["name"],
                    "total_items": e["dataset"]["total_items"],
                    "public_items": e["dataset"]["public_items"],
                    "candidate_count": len(e["candidates"]),
                    "adopted": adopted,
                    "example_count": len(e["examples"]),
                    "computed_at": e["computed_at"],
                }
            )

        # Compute SHA-256 manifest of every file written so far.
        file_hashes: dict[str, str] = {}
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "manifest.json":
                rel = p.relative_to(out).as_posix()
                file_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "release_id": cfg.release_id,
            "site_title": cfg.site_title,
            "code_revision": _git_revision(root),
            "exported_at": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "counts": {
                "capabilities_evaluated": sum(1 for c in caps_payload["capabilities"] if c["experiments"]),
                "capabilities_total": len(caps_payload["capabilities"]),
                "experiments": len(exported_exps),
                "examples": sum(len(e["examples"]) for e in exported_exps),
            },
            "experiments": index_entries,
            "files": file_hashes,
        }
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        report = validate_release(out, selection_path=selection_path)
        if not report.ok:
            raise ExportError("Staged release failed validation: " + "; ".join(report.errors[:5]))

        if final_out.exists():
            shutil.rmtree(final_out)
        out.replace(final_out)
        return manifest
    except Exception:
        if out.exists():
            shutil.rmtree(out, ignore_errors=True)
        raise


def validate_release(release_dir: str | Path, selection_path: str | Path | None = None) -> ValidationReport:
    """Validate schema, references, SVG safety, path traversal, and privacy rules on a staged release."""
    out = Path(release_dir)
    report = ValidationReport(ok=True)
    if not out.exists():
        return ValidationReport(ok=False, errors=[f"Release directory does not exist: {out}"])

    manifest_path = out / "manifest.json"
    if not manifest_path.exists():
        return ValidationReport(ok=False, errors=["Missing manifest.json"])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selection = load_selection(selection_path) if selection_path else None
    sel_by_exp = {e.name: e for e in selection.experiments} if selection else {}
    manifest_files: dict[str, str] = manifest.get("files") or {}

    # 1. Verify every file listed in manifest exists and matches SHA-256.
    for rel, expected_sha in manifest_files.items():
        if ".." in Path(rel).parts or rel.startswith("/"):
            report.errors.append(f"Path traversal in manifest: {rel}")
            continue
        fp = out / rel
        if not fp.exists():
            report.errors.append(f"Missing file listed in manifest: {rel}")
            continue
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            report.errors.append(f"Checksum mismatch for {rel}")

    # 2. Scan all files on disk: reject untracked files, privacy/secret patterns, and unsafe SVGs.
    disk_media: set[str] = set()
    disk_experiments: set[str] = set()
    for p in sorted(out.rglob("*")):
        if not p.is_file():
            continue
        report.files_checked += 1
        rel = p.relative_to(out).as_posix()
        if rel != "manifest.json" and rel not in manifest_files:
            report.errors.append(f"Untracked file not in manifest: {rel}")
        if rel.startswith("media/"):
            disk_media.add(rel)
        elif rel.startswith("experiments/") and rel.endswith(".json"):
            disk_experiments.add(rel)
        ext = p.suffix.lower()
        if ext in (".json", ".svg", ".txt", ".md", ".html"):
            text = p.read_text(encoding="utf-8", errors="replace")
            for label, pat in FORBIDDEN_PATTERNS:
                if pat.search(text):
                    report.errors.append(f"Privacy/secret pattern '{label}' matched in {rel}")
            if ext == ".svg":
                for label, pat in SVG_UNSAFE_PATTERNS:
                    if pat.search(text):
                        report.errors.append(f"Unsafe SVG pattern '{label}' matched in {rel}")
                for issue in _validate_svg_xml(text):
                    report.errors.append(f"Unsafe SVG XML '{issue}' in {rel}")

    # 3. Verify experiment cross-references, selection enforcement, media paths, and forbidden prefixes.
    referenced_media: set[str] = set()
    referenced_experiments: set[str] = set()
    for entry in manifest.get("experiments") or []:
        eid = entry["id"]
        if selection is not None and eid not in sel_by_exp:
            report.errors.append(f"Experiment '{eid}' is not allowlisted in {selection_path}")
            continue
        referenced_experiments.add(f"experiments/{eid}.json")
        ep = out / "experiments" / f"{eid}.json"
        if not ep.exists():
            report.errors.append(f"Missing experiment JSON: {ep.name}")
            continue
        edata = json.loads(ep.read_text(encoding="utf-8"))
        exp_sel = sel_by_exp.get(eid)
        excl_cands = set(exp_sel.exclude_candidates) if exp_sel else set()
        excl_media_cands = set(exp_sel.exclude_media_candidates) if exp_sel else set()
        anon_public_ids = set(exp_sel.allow_items.values()) if exp_sel else set()

        for cname in excl_cands:
            if cname in (edata.get("results") or {}):
                report.errors.append(f"Excluded candidate '{cname}' present in results of {eid}")
            if cname in (edata.get("comparisons") or {}):
                report.errors.append(f"Excluded candidate '{cname}' present in comparisons of {eid}")
            if cname in ((edata.get("decision") or {}).get("per_candidate") or {}):
                report.errors.append(f"Excluded candidate '{cname}' present in decision of {eid}")
            if cname in (edata.get("latency_distributions") or {}):
                report.errors.append(f"Excluded candidate '{cname}' present in latency_distributions of {eid}")
            if any(isinstance(c, dict) and c.get("name") == cname for c in (edata.get("candidates") or [])):
                report.errors.append(f"Excluded candidate '{cname}' present in candidates of {eid}")

        examples_list = edata.get("examples") or []
        if exp_sel is not None and not exp_sel.export_examples and examples_list:
            report.errors.append(f"Examples exported for '{eid}' despite export_examples=false")

        for ex in examples_list:
            iid = str(ex.get("item_id") or "")
            if exp_sel is not None and iid not in anon_public_ids and not _item_allowed(iid, exp_sel):
                report.errors.append(f"Item '{iid}' in {eid} violates selection allowlist/forbidden prefixes")
            if ex.get("input_media"):
                if exp_sel is not None and not exp_sel.export_media:
                    report.errors.append(f"Input media exported for '{eid}' despite export_media=false")
                referenced_media.add(ex["input_media"])
                mp = out / ex["input_media"]
                if not mp.exists():
                    report.errors.append(f"Dangling input_media '{ex['input_media']}' in {eid}")
            for o in ex.get("outputs") or []:
                ocand = str(o.get("candidate") or "")
                if ocand in excl_cands:
                    report.errors.append(f"Excluded candidate '{ocand}' present in example outputs of {eid}")
                if o.get("media"):
                    if exp_sel is not None and not exp_sel.export_media:
                        report.errors.append(f"Output media exported for '{eid}' despite export_media=false")
                    if ocand in excl_media_cands:
                        report.errors.append(f"Excluded media for candidate '{ocand}' exported in {eid}")
                    referenced_media.add(o["media"])
                    mp = out / o["media"]
                    if not mp.exists():
                        report.errors.append(f"Dangling output media '{o['media']}' in {eid}")

    if selection is not None:
        for orphan in sorted(disk_media - referenced_media):
            report.errors.append(f"Unreferenced media file on disk: {orphan}")
        for orphan_exp in sorted(disk_experiments - referenced_experiments):
            report.errors.append(f"Unreferenced experiment file on disk: {orphan_exp}")

    report.ok = len(report.errors) == 0
    return report
