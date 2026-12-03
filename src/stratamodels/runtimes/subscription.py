"""The subscription CLIs as live runtimes (`agy-cli`, `codex-cli`, `opencode-cli`): a job goes to Google AI Pro through Antigravity
(`agy -p`), to ChatGPT Plus through Codex (`codex exec`) or to OpenCode's free models and Go plan through `opencode run`, so an app calls
the plans' strong models (Gemini 4 Argon, Claude Opus 5.5 on agy; GPT-6.1 Sol on codex; DeepSeek V4.1 Flash and Nemotron 3.5 Super VL on
OpenCode) by role or model key exactly as it calls a Claude API or Gemini API model: same params, same result.

Why (Jonathan, 2026-11-30): the plans' allowances are far larger than the free Gemini key (gemini-3.8-flash: about 20 calls a day, which an
LLM judge of the written-voice corpus ran out of), and they cost nothing more than the plan. Until now the CLIs were reachable only from
scripts/evals/record_cloud.py and the eval judges (stratamodels.evals.cloud); this runtime puts the same calls behind the queue, so every
app gets them through the client. The calls themselves stay in evals.cloud: the official binaries only, never their sign-in tokens routed
anywhere else (Google disables accounts for it), API keys removed from the CLI's environment so a call is always billed to the plan.

Before each call the plan's remaining allowance is read through the CLI itself (agy -p /usage; codex's app-server), at no cost and at most
every ALLOWANCE_TTL_S per CLI and quota group, and the call is refused once a window the model draws on has `min_left` or less left:
Jonathan's rule (10 % for agy, catalogue.toml's 30 % reserve for codex, which he wants used sparingly). OpenCode's Go windows are read
through its own server (`opencode api GET /api/experimental/usage/limits`); its free models are outside Go and cost nothing, so they keep
min_left 0 and a Go model sets its own reserve. A quota answer from any CLI fails the job with the reset it names. None of the plans reports tokens reliably or costs per call, so cost_usd is 0
and nothing is written to the API keys' spend ledger (spend.py is money on keys; these jobs are in the job history like any CPU-lane job).

options (models.toml):
  model      the CLI's model slug (agy: `agy models`, e.g. gemini-4-argon-medium; codex: e.g. gpt-6.1-sol; opencode: `provider/model`, e.g.
             opencode/deepseek-v4.1-flash-free); catalogue.toml's offer of the same backend and slug gives routing its tier, quota and evals
  effort     the default reasoning effort (low | medium | high) when a job gives none
  timeout    seconds one call may take (default 600; agent CLIs are slow: a strong model's answer takes 20-120 s)
  min_left   refuse calls once a window has this share or less left (default MIN_LEFT for the CLI; 0 turns the check off)
  parallel   how many calls of this CLI run at once across its models (default 2; the CPU lane allows cpu_jobs, the plan's 5 h window
             is shared, and neither vendor says how many headless sessions it takes at once: unmeasured)
Params: runtimes/cloud.py (prompt or preset, system, images, schema, effort; max_tokens, temperature, seed and think are accepted and
ignored: the CLIs set none of them). No multi-turn `messages` or `tools`: an agent CLI takes one prompt. Audio is not taken here (agy
hears files, codex does not; transcription stays on Whisper, which keeps timings). Uses no GPU."""

import contextlib
import subprocess
import threading
import time

from stratamodels.runtimes import RunError, cloud

CLIS = {
    "agy-cli": "agy",
    "codex-cli": "codex",
    "opencode-cli": "opencode",
}  # runtime -> binary and catalogue.toml backend
MIN_LEFT = {
    "agy": 0.10,
    "codex": 0.30,
    "opencode": 0.0,
}  # catalogue.toml's backends' min_left; a model's options.min_left wins
ALLOWANCE_TTL_S = 120.0  # agy /usage takes seconds: read it at most this often per quota group, not before every call
PARALLEL = 2

_gates = {}  # cli -> _Gate
_gates_lock = threading.Lock()
_allowance = {}  # (cli, group) -> (read at, buckets)
_allowance_lock = threading.Lock()


def binary(cli):
    import shutil

    return shutil.which(cli)


class _Gate:
    """At most `n` calls of one CLI at once, `n` read per call: one count per CLI however its models set `parallel`, so a model with a
    larger limit never starts beside calls it did not count (a semaphore per setting would)."""

    def __init__(self):
        self.active, self.cond = 0, threading.Condition()

    @contextlib.contextmanager
    def __call__(self, n):
        with self.cond:
            self.cond.wait_for(lambda: self.active < n)
            self.active += 1
        try:
            yield
        finally:
            with self.cond:
                self.active -= 1
                self.cond.notify_all()


def _gate(cli):
    with _gates_lock:
        return _gates.setdefault(cli, _Gate())


def _group(cli, model):
    from stratamodels.evals import cloud as clis

    if cli == "opencode":
        return "opencode"  # Go: one plan-wide allowance (usage_opencode reads its three windows)
    return clis.agy_group(model) if cli == "agy" else "codex"  # codex: one plan-wide 5 h and weekly window


def buckets(cli, model, usage=None, clock=time.time):
    """[(window, remaining 0-1, reset)] of the quota group `model` draws on, read through the CLI at most every ALLOWANCE_TTL_S."""
    key = (cli, _group(cli, model))
    with _allowance_lock:
        hit = _allowance.get(key)
        if hit and clock() - hit[0] < ALLOWANCE_TTL_S:
            return hit[1]
    from stratamodels.evals import cloud as clis

    got = (usage or clis.USAGE[cli])(model)
    with _allowance_lock:
        _allowance[key] = (clock(), got)
    return got


def forget_allowance():
    """Read the allowance afresh on the next call (after a quota answer, which means the cached reading was too kind)."""
    with _allowance_lock:
        _allowance.clear()


def load(model, models_dir):
    cli = CLIS.get(model.runtime)
    if cli is None:
        raise RunError(f"runtime {model.runtime!r} is not a subscription CLI ({', '.join(CLIS)})")
    o = model.options or {}
    if not o.get("model"):
        raise RunError(f"model {model.key} names no {cli} model slug (options.model)")
    effort = o.get("effort")
    if effort is not None and effort not in cloud.EFFORTS:
        raise RunError(f"model {model.key}: effort is one of {', '.join(cloud.EFFORTS)}")
    if not binary(cli):
        raise RunError(
            f"no {cli} command on this machine: install it and sign in to the plan (docs/routing.md, The subscription CLIs)"
        )
    return dict(
        key=model.key,
        cli=cli,
        model=str(o["model"]),
        effort=effort,
        timeout=int(o.get("timeout") or 600),
        min_left=float(o["min_left"]) if o.get("min_left") is not None else MIN_LEFT[cli],
        parallel=max(int(o.get("parallel") or PARALLEL), 1),
    )


def _check_allowance(handle, usage=None, clock=time.time):
    if handle["min_left"] <= 0:
        return
    from stratamodels.evals import cloud as clis

    try:
        got = buckets(handle["cli"], handle["model"], usage, clock)
    except (clis.UsageError, OSError, subprocess.TimeoutExpired) as e:
        raise RunError(
            f"{handle['cli']}: could not read what is left of the plan, so the call is not made (is it signed in?): {e}"
        )
    if not got:
        raise RunError(f"{handle['cli']} gave no readable allowance for {handle['model']}: the call is not made")
    low = clis.low_bucket(handle["cli"], handle["model"], handle["min_left"], usage=lambda _m: got)
    if low:
        raise RunError(
            f"{handle['cli']}: {low[0]} has {low[1]:.0%} left (the reserve is {handle['min_left']:.0%}), resets {low[2]}: "
            "the call is not made; try again after the reset or use another model"
        )


def run(handle, params, call=None, usage=None, clock=time.perf_counter, now=time.time):
    """One job through the CLI: {text, json?, tokens_in, tokens_out, cost_usd, seconds, model, provider, finish}, as runtimes/cloud.py's."""
    from stratamodels.evals import cloud as clis

    job = cloud.parse(params)
    if job["messages"] is not None or job["tools"]:
        raise RunError(
            f"{handle['cli']} takes one prompt: no messages or tools (use the chat role's model for a conversation)"
        )
    fn = call or clis.CLIS[handle["cli"]]
    with _gate(handle["cli"])(handle["parallel"]):
        _check_allowance(handle, usage, now)  # inside the gate: a job that waited sees a quota answer given meanwhile
        t0 = clock()
        try:
            r = fn(
                job["system"],
                job["text"],
                [p for p, _, _ in job["images"] or ()],
                job["schema"],
                model=handle["model"],
                effort=job["effort"] or handle["effort"],
                timeout=handle["timeout"],
            )
        except clis.QuotaError as e:
            forget_allowance()
            raise RunError(f"{handle['cli']}: the plan's allowance is spent for now: {e}")
        except clis.CallError as e:
            raise RunError(str(e))
        except subprocess.TimeoutExpired:
            raise RunError(f"{handle['cli']} took longer than {handle['timeout']} s (options.timeout)")
    seconds = round(clock() - t0, 2)
    text = str(r.get("text") or "").strip()
    if not text:
        raise RunError(f"{handle['cli']} answered nothing")
    out = dict(text=text)
    if job["schema"]:
        parsed = clis.parse_json(
            text
        )  # agy's structured output is exact; codex enforces the schema; a fence or prose is tolerated
        if parsed is None:
            raise RunError(f"{handle['cli']} gave no JSON answer ({len(text)} characters of text): {text[:200]!r}")
        out["json"] = parsed
    u = r.get("usage") if isinstance(r.get("usage"), dict) else {}
    return dict(
        out,
        tokens_in=int(u.get("input_tokens") or u.get("prompt_tokens") or 0),
        tokens_out=int(u.get("output_tokens") or u.get("completion_tokens") or 0),
        cost_usd=0.0,  # covered by the plan
        seconds=seconds,
        model=handle["key"],
        provider=handle["cli"],
        finish=None,
    )


def unload(handle):
    handle.clear()
