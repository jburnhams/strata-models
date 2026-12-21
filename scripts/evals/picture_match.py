#!/usr/bin/env python3
"""Build/check picture-match artifacts, or run an explicit bounded offline local trial.

The installed GPU interpreter is the command to use for ``trial``: it must import this
checkout, and already contain torch/open_clip and the llama embedding dependencies.
``--limit 4`` is the preflight; the normal fixed dataset has 44 queries per candidate.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
# The machine's existing GPU venv may have the editable installation pointing at a
# different checkout. Use the worktree that owns the evidence for the whole process.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.environ["PYTHONPATH"] = str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")

from stratamodels.evals import picture_match as pm  # noqa: E402

DEFAULT_OUT = ROOT / "evals" / "picture-match"
MODELS = {"bge-m3": "llama-embed", "clip-vit-b-32": "open-clip", "clip-vit-bigg": "open-clip"}


def build(out: Path, jsonl: str | None):
    return pm.write_supplied_artifacts(Path(jsonl).resolve(), out) if jsonl else pm.write_artifacts(out)


def check(out: Path, jsonl: str | None):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="picture-match-check-") as directory:
        before = (out / "picture-match.jsonl").read_bytes()
        actual = build(Path(directory), str(Path(jsonl).resolve()) if jsonl else None)
        if actual != pm.read_manifest(out / "manifest.json"):
            raise pm.PictureMatchError("rebuilt manifest differs")
        if (Path(directory) / "picture-match.jsonl").read_bytes() != before:
            raise pm.PictureMatchError("dataset bytes differ")
        return actual


def _free_candidates(spec, scheduler, selected):
    """Only explicitly named, locally-served model/run role combinations: no preferences."""
    from stratamodels import runtimes

    for key in dict.fromkeys(c.model for c in selected):
        if key not in MODELS or key not in scheduler.registry.models:
            raise pm.PictureMatchError(f"{key!r} is not an allowed named registry model")
        model = scheduler.registry.models[key]
        if model.runtime != MODELS[key] or not model.served:
            raise pm.PictureMatchError(f"{key!r} is not the expected free local runtime")
        if key != "bge-m3" and not isinstance((model.options or {}).get("price", 0), (int, float)):
            # The local open-clip entries have no provider payment settings at all.
            raise pm.PictureMatchError(f"{key!r} has unvalidated provider pricing settings")
    if any(c.options for c in selected):
        raise pm.PictureMatchError("the offline trial does not accept arbitrary candidate load variants")
    for key in dict.fromkeys(c.model for c in selected):
        module = runtimes.get(scheduler.registry.models[key].runtime)
        if not callable(getattr(module, "load", None)) or not callable(getattr(module, "run", None)):
            raise pm.PictureMatchError(f"{key!r} has no local load/run runtime")


def _offline_cache(model, models_dir: Path):
    """The local ggml download path accepts an existing file; open_clip uses hf_hub_download."""
    import re

    if model.runtime == "llama-embed":
        model_file = (model.options or {}).get("model")
        if not isinstance(model_file, str):
            raise pm.PictureMatchError(f"{model.key}: no pinned local GGUF filename")
    else:
        from urllib.parse import urlsplit

        repo = urlsplit(model.source).path.strip("/")
        if model.runtime != "open-clip" or len(repo.split("/")) != 2:
            raise pm.PictureMatchError(f"{model.key}: unsupported offline model source")
        base = models_dir / "open_clip" / ("models--" + repo.replace("/", "--"))
        if not base.is_dir():
            raise pm.PictureMatchError(f"{model.key}: no local open_clip cache: {base.name}")
        weights = [p for p in base.glob("snapshots/*/open_clip_model.safetensors") if p.is_file()]
        if len(weights) != 1:
            raise pm.PictureMatchError(f"{model.key}: need exactly one local open_clip checkpoint")
        blob = (base / "refs/main").read_text().strip() if (base / "refs/main").is_file() else weights[0].parent.name
        return {
            "family": f"{base.parent.name}/{base.name}",
            "revision": blob,
            "weights_bytes": weights[0].stat().st_size,
        }
    owner_repo, filename = model_file.split(":", 1)
    # Match this repository's ggml local-file lookup, without network enumeration of ~/models.
    family_name = owner_repo.replace("/", "--")
    candidates = list((models_dir / "llama").glob(owner_repo.split("/")[-1]))
    if not candidates:
        candidates = list((models_dir / "llama").glob(family_name)) if re.match(r"^[^/]+/[^/]+$", owner_repo) else []
    if not candidates:
        raise pm.PictureMatchError(f"{model.key}: cached GGUF directory absent for {family_name}")
    files = [p for p in candidates[0].rglob(filename) if p.is_file()]
    if len(files) != 1:
        raise pm.PictureMatchError(f"{model.key}: expected one cached local GGUF, found {len(files)}")
    return {
        "family": files[0].parent.relative_to(models_dir),
        "source": owner_repo,
        "file": filename,
        "weights_bytes": files[0].stat().st_size,
    }


def validate_trial_result(value: object, item: dict) -> dict:
    """Accept only the worker's flat, finite numeric lattice; never interpret debug tuples."""
    if not isinstance(value, dict) or not value:
        raise pm.PictureMatchError("trial output is missing")
    lattice = value.get("lattice")
    if not isinstance(lattice, list) or not lattice:
        raise pm.PictureMatchError("trial output has no lattice")
    for score in lattice:
        if isinstance(score, bool) or not isinstance(score, int | float) or not math.isfinite(score):
            raise pm.PictureMatchError("trial lattice scores must be finite numbers")
    refs = value.get("reference_index")
    if not isinstance(refs, list) or len(refs) != len(lattice) or any(not isinstance(v, str) for v in refs):
        raise pm.PictureMatchError("trial lattice needs a pinned concept id per score")
    expected, target = (item.get("reference") or {}).get("answer"), value.get("target")
    if target != expected or isinstance(target, bool) or (target is not None and not 0 <= target < len(lattice)):
        raise pm.PictureMatchError("trial target does not match the labelled pinned corpus")
    if value.get("split") != (item.get("tags") or {}).get("split"):
        raise pm.PictureMatchError("trial result cohort does not match its dataset row")
    provenance = value.get("provenance")
    dimensions = provenance.get("dimension") if isinstance(provenance, dict) else None
    if not isinstance(provenance, dict) or not isinstance(dimensions, dict):
        raise pm.PictureMatchError("trial model/dimension provenance is required")
    if not dimensions or set(dimensions) - {"text", "image"}:
        raise pm.PictureMatchError("trial embedding dimensions must name only the used towers")
    for sizes in dimensions.values():
        if (
            not isinstance(sizes, list)
            or len(sizes) != 1
            or isinstance(sizes[0], bool)
            or not isinstance(sizes[0], int)
            or sizes[0] <= 0
        ):
            raise pm.PictureMatchError("trial embedding dimensions must be one positive dimension per used tower")
    fit = value.get("tune_fit")
    if not isinstance(fit, dict) or fit.get("threshold") is None:
        raise pm.PictureMatchError("trial result is missing its frozen tune-only fit")
    json.dumps(value, allow_nan=False)
    return value


def runtime_environment() -> dict:
    """Source/runtime/GPU evidence for this exact attempt, not a model recommendation."""
    import platform
    import resource
    import subprocess

    result = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "source_git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_git_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        ),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1024 if sys.platform != "darwin" else 1),
    }
    try:
        import torch

        result.update(torch=torch.__version__, cuda=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            result.update(device=torch.cuda.get_device_name(0), cuda_peak_bytes=torch.cuda.max_memory_allocated())
    except ImportError:
        pass
    return result


def trial(args: argparse.Namespace) -> int:
    @contextlib.contextmanager
    def offline_weights():
        """Prevent hub networking around all loads, including delegated towers."""
        saved = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")}
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
        try:
            yield
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    """One explicit model group on its own database; never the deployed service."""
    if not args.live:
        raise pm.PictureMatchError("a measured trial requires --live")
    if args.resume and not (args.work / "trial.sqlite").is_file():
        raise pm.PictureMatchError("--resume requires an existing isolated trial database")
    import time

    import stratamodels.runtimes.delegate as delegate
    from stratamodels import registry, settings
    from stratamodels.evals import core
    from stratamodels.scheduler import Scheduler
    from stratamodels.store import Store

    args.work.mkdir(parents=True, exist_ok=args.resume)
    if (args.work / "trial.sqlite").exists() != args.resume:
        raise pm.PictureMatchError("new trials reject an existing database; --resume rejects a missing one")
    url = f"sqlite:///{(args.work / 'trial.sqlite').resolve()}"
    old_url = os.environ.get("STRATA_DB_URL")
    os.environ["STRATA_DB_URL"] = url
    original_caller, stop, store, scheduler = delegate.caller, None, None, None
    evidence = {
        "protocol": "picture-match-local-trial-v2",
        "models": args.model,
        "live": True,
        "network_model_downloads": False,
        "synthetic_corpus": True,
        "synthetic_embeddings": False,
        "model_selection": False,
        "status": "blocked",
        "worktree_source": str(SRC),
        "source_sha256": pm.read_manifest(DEFAULT_OUT / "manifest.json")["source_sha256"],
        "offline_weights": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        "python": sys.version.split()[0],
    }
    try:
        store = Store.connect(url, migrate=True)
        engine = store.engine
        engine.datasets_dir = lambda: str(DEFAULT_OUT)
        ds = core.load_dataset("picture-match", str(DEFAULT_OUT))
        core.import_dataset(engine, ds, str(DEFAULT_OUT))
        registry.seed(engine, log=lambda _: None)
        settings.bind(engine)
        reg = registry.Registry.from_db(engine)
        models_dir = args.models_dir or Path(settings.models_dir())
        scheduler = Scheduler(store, reg, str(models_dir), reserve_gb=0.0, gpu_jobs=1, cpu_jobs=1)
        spec = core.load_spec("picture-match", engine)
        selected = [
            c
            for c in spec.candidates
            if c.model in args.model and (args.mode is None or c.params["picture_match_mode"] == args.mode)
        ]
        if not selected:
            raise pm.PictureMatchError("no explicit text/image/combined candidate selected")
        if args.limit is not None:
            selected = [dataclasses.replace(c, items=args.limit) for c in selected]
        spec.candidates = selected
        spec.baseline = next((c.name for c in selected if c.params["picture_match_mode"] == "text"), selected[0].name)
        _free_candidates(spec, scheduler, selected)
        evidence["model_registry"] = {
            key: reg.models[key].to_json() for key in dict.fromkeys(c.model for c in selected)
        }
        evidence["local_files"] = {
            key: _offline_cache(reg.models[key], models_dir) for key in dict.fromkeys(c.model for c in selected)
        }
        evidence["candidates"] = [c.name for c in selected]

        def local_caller(key, _models_dir, via=None, options=None, role="text-embed", submitter=None):
            if (
                key not in args.model
                or via not in (None, "service")
                or options
                or submitter is not None
                or role not in reg.models[key].roles
            ):
                raise pm.PictureMatchError("local delegated text must name a trial model/role and remain local")

            # Delegation stays on this scheduler's queue: private _ensure would bypass
            # its VRAM reservation and busy bookkeeping when another tower is requested.
            def call(payload):
                job = scheduler.submit(role, payload, "evals", "low", key)
                while True:
                    row = scheduler.wait(job["id"], 60)
                    if row["status"] not in ("queued", "running"):
                        break
                if row["status"] != "done":
                    raise pm.PictureMatchError(f"local delegated text job {job['id']} failed: {row.get('error')}")
                response = row.get("result")
                if not isinstance(response, dict):
                    raise pm.PictureMatchError(f"local delegated text job {job['id']} returned no object")
                return dict(
                    response,
                    picture_match_text_job={
                        k: row.get(k) for k in ("id", "role", "model", "status", "run_s", "load_s")
                    },
                )

            return call, lambda: None

        delegate.caller = local_caller
        stop = scheduler.start()
        with offline_weights():
            started = time.perf_counter()
            result = core.run(
                spec, engine, core.SchedulerExecutor(scheduler), dataset=ds, candidates=[c.name for c in selected]
            )
            elapsed = time.perf_counter() - started
        # The spec contains all ten candidates; a bounded trial may select only a
        # model/mode and a query subset. Do not count unseen candidates/items as failed.
        sampled_ids = {it["id"] for c in selected for it in core.sample(c, ds.items, engine)}
        items = core.Dataset(ds.name, ds.version, [it for it in ds.items if it["id"] in sampled_ids], ds.description)
        baseline = next((c.name for c in selected if c.params["picture_match_mode"] == "text"), selected[0].name)
        selected_spec = dataclasses.replace(spec, candidates=selected, baseline=baseline)
        items, results, _errors = core.outputs_for(selected_spec, engine, dataset=items)
        errors = [error for rows in results.values() for value in rows if value for error in [value[1]] if error]
        missing = [candidate.name for candidate in selected for value in results[candidate.name] if value is None]
        if (
            result["failed"]
            or missing
            or errors
            or result.get("waiting")
            or (result["ran"] > 0 and any(not scheduler.resident.get(c.model) for c in selected))
        ):
            raise pm.PictureMatchError(
                f"invalid trial cache: failed={len(errors)}, absent={len(missing)}; first={errors[:1]}"
            )
        for rows in results.values():
            for item, value in zip(items.items, rows, strict=True):
                if value is None or value[1]:
                    raise pm.PictureMatchError("trial cache contains a missing or failed result")
                validate_trial_result(value[0], item)
        analysis, reports = core.analyse(selected_spec, engine, items), {}
        for candidate in selected:
            text = next((c for c in selected if c.params["picture_match_mode"] == "text"), None)
            baseline = (
                results[text.name] if text is not None and candidate.params["picture_match_mode"] != "text" else None
            )
            reports[candidate.name] = pm.discriminant_report(items.items, results[candidate.name], baseline)
        run_s = []
        for rows in results.values():
            for value in rows:
                if not value:
                    raise pm.PictureMatchError("trial output is missing")
                output = value[0] if isinstance(value[0], (dict, list)) else value[0][0]
                run_s.append(output.get("provenance", {}).get("lattice_seconds", {}))
        evidence.update(
            status="complete",
            elapsed_s=elapsed,
            run=result,
            analysis=analysis,
            reports=reports,
            environment=runtime_environment(),
            resident=[r.to_json() for r in scheduler.resident.values()],
            events=list(scheduler.events),
            result_count=sum(len(rows) for rows in results.values()),
            preflight=args.limit is not None,
            note="Real model inference on a small synthetic SVG corpus; not a labelled visual-quality claim or production operating point.",
        )
        outcome = 0
    except Exception as error:
        import traceback

        evidence.update(status="blocked", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        outcome = 1
    finally:
        if scheduler is not None:
            evidence["load_events"] = list(scheduler.events)
            practice = evidence.get("jobs")
            if practice is None:
                practice = []
                if store is not None:
                    with core.session(store.engine) as ses:
                        from sqlalchemy import select

                        from stratamodels.db.models import Job

                        for job in ses.scalars(select(Job).where(Job.model.in_(args.model))):
                            practice.append(
                                {
                                    key: getattr(job, key)
                                    for key in (
                                        "id",
                                        "role",
                                        "model",
                                        "submitted_at",
                                        "started_at",
                                        "finished_at",
                                        "run_s",
                                        "load_s",
                                        "error",
                                        "status",
                                    )
                                }
                            )
                evidence["jobs"] = practice
        measurement = args.work / "measurement.json"
        try:
            # Unavailable estimates (e.g. a Wilson interval over no unknown rows) are null, not NaN.
            safe = json.loads(json.dumps(evidence, sort_keys=True, default=str), parse_constant=lambda _c: None)
            measurement.write_text(json.dumps(safe, indent=2, sort_keys=True, allow_nan=False) + "\n")
        finally:
            if stop is not None:
                stop.set()
            delegate.caller = original_caller
            settings.bind(None)
            if old_url is None:
                os.environ.pop("STRATA_DB_URL", None)
            else:
                os.environ["STRATA_DB_URL"] = old_url
    print(
        json.dumps(
            {
                "measurement": str(measurement),
                "status": evidence["status"],
                "elapsed_s": evidence.get("elapsed_s"),
                "error": evidence.get("error"),
            }
        )
    )
    return outcome


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "check"):
        p = command.add_parser(name, help=f"{name} deterministic inline-SVG artifacts")
        p.add_argument("--out", type=Path, default=DEFAULT_OUT)
        p.add_argument("--jsonl", help="versioned caller corpus JSONL, optionally followed by record=item rows")
        p.add_argument("--check", action="store_true", help="also rebuild and compare every artifact")
    live = command.add_parser("trial", help="bounded local GPU measurement; --live is mandatory")
    live.add_argument("--live", action="store_true", help="load real models; never a deterministic substitute")
    live.add_argument("--model", action="append", required=True, choices=tuple(MODELS))
    live.add_argument("--mode", choices=sorted(pm.MODES))
    live.add_argument("--resume", action="store_true", help="analyse valid cached outputs from this isolated trial")
    live.add_argument(
        "--limit",
        type=int,
        choices=range(1, 45),
        default=None,
        metavar="N",
        help="≤44 queries/candidate; 4 is the preflight",
    )
    live.add_argument(
        "--work", type=Path, required=True, help="new isolated trial directory, not a live database directory"
    )
    live.add_argument("--models-dir", type=Path, help="existing offline weights cache")
    args = parser.parse_args(argv)
    if args.command == "trial":
        return trial(args)
    if args.command == "build":
        build(args.out, args.jsonl)
    if args.check or args.command == "check":
        check(args.out, args.jsonl)
    manifest = pm.read_manifest(args.out / "manifest.json")
    print(
        json.dumps(
            {k: manifest[k] for k in ("dataset_sha256", "corpus_sha256", "n_items", "n_unknown", "counts_by_split")},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except pm.PictureMatchError as e:
        print(f"picture-match: {e}", file=sys.stderr)
        raise SystemExit(2)
