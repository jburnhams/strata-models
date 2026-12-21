"""A runtime that asks another model of the registry (image-kind's vision-language reader, vectorise's drawing model): loaded once in this
process, as page-build loads its layout grouper (a cloud model holds no GPU; its spend is counted by its own runtime), or with `via =
"service"` sent as a job to the running service's queue (role vision-language), the preset expanded here so the service needs nothing new.
`eval run --local` (an eval from a branch, outside the service) sends every delegate that way (STRATAMODELS_DELEGATE_VIA): a local model
then runs on the service's card in its turn, and a cloud model's call is counted in the service's ledger against its budget. A model with a
batch API (Claude) always goes that way, inside the service too (a job on itself, low priority, so batched at half price: Jonathan,
2026-11-28, every Claude call batched but a single high-priority one); so does a GPU model (Qwen as image-kind's default reader): loaded
here it would hold the card outside the scheduler's budget, so it is asked as its own job and runs on the card in its turn. The job waiting
is in the scheduler's wait lane (`waits`), so it holds neither the CPU lane nor the model it asks. Never set `via` in models.toml."""

import os
import sys
from collections.abc import Callable
from typing import Any

from stratamodels import groups
from stratamodels.runtimes import RunError


def _registry():
    from stratamodels import registry, settings

    eng = settings.engine()
    return registry.Registry.from_db(eng) if eng is not None else registry.Registry.load()


def _client_submitter(role: str, params: dict[str, Any], app: str, priority: str, model: str):
    import strata_models_client as sm  # pyright: ignore[reportMissingImports]

    return sm.run_with_provenance(role, params, app, priority, model)


def _as_job(key: str) -> bool:
    """Whether registry model `key` is only ever asked as a job on the service: one whose single jobs are batched (claude-api, gemini-api
    on the paid key), or a GPU model."""
    from stratamodels import batches, runtimes

    m = _registry().models.get(key)
    return m is not None and ((m.vram_gb or 0) > 0 or batches.batch_min(runtimes.get(m.runtime), m.options) == 1)


def caller(
    key: str,
    models_dir: str,
    via: str | None = None,
    options: dict[str, Any] | None = None,
    role: str = "vision-language",
    submitter=_client_submitter,
) -> tuple[Callable[[dict[str, Any]], Any], Callable[[], None]]:
    """Run an explicitly named registry model; `role` defaults to the existing vision-language route."""
    via = via or os.environ.get("STRATAMODELS_DELEGATE_VIA") or None
    if via is None and _as_job(key):
        via = "service"  # a batch model goes to the batcher (half price, batches.py); a GPU model runs in the scheduler's budget: never called from here
    if via == "service":
        sys.path.insert(
            0,
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "client"
            ),
        )
        import strata_models_client as sm  # pyright: ignore[reportMissingImports]

        from stratamodels.runtimes import llama

        def via_service(p: dict[str, Any]) -> Any:
            q = dict(p)
            reason = (
                groups.LARGE_REASON.get()
            )  # the job that asked for this call was sent with its reason; the child is covered by it
            if reason and "allowLarge" not in q:
                q["allowLarge"] = reason
            if "preset" in q:
                text, schema = llama.preset(str(q.pop("preset")))
                q["prompt"] = llama.fill_context(text, q.pop("context", None))
                if schema is not None and "schema" not in q:
                    q["schema"] = schema
            if options:
                (jid,) = sm.submit_many(role, [q], "evals", "low", key, dict(options))
                return sm.wait(jid)
            if role != "text-embed":
                return sm.run(role, q, "evals", "low", key)
            # Preserve real scheduling evidence, never a worker's live model handle.
            result, provenance = submitter(role, q, "evals", "low", key)
            return dict(result or {}, picture_match_text_job=provenance)

        return via_service, lambda: None
    if via:
        raise RunError(f"via is 'service' or not given, not {via!r}")
    if options:
        raise RunError(
            f"load options for {key!r} ({sorted(options)}) are a variant the service loads: ask it with via = 'service'"
        )
    from stratamodels import runtimes

    m = _registry().models.get(key)
    if m is None:
        raise RunError(f"the model {key!r} is not in the registry")
    rt = runtimes.get(m.runtime)
    h = rt.load(m, models_dir)
    return (lambda p: rt.run(h, p)), (lambda: rt.unload(h))
