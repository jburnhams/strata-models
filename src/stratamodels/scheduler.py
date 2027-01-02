"""The GPU's one owner: a dispatcher that takes jobs from the queue in the database, keeps models loaded within a VRAM budget, runs jobs on
threads of their own (several at once), and lends the GPU, or part of it, to an app that holds a lease.

Two lanes. A job whose model needs no VRAM (vram_gb = 0: recorded outputs, a CPU model, a cloud CLI) runs in the CPU lane, up to `cpu_jobs` at
once, and never waits for the GPU or a lease: a 30 s cloud call does not hold up the card. A CPU job that mostly waits on another model (its
runtime's `waits(options)`: image-kind or vectorise asking Claude) is in a wait lane beside it, up to `wait_jobs` at once and many per model,
so the calls a whole eval's jobs delegate are queued together and the batcher sends them as one batch, not one 2-minute batch each. Every other job, and every lease, is in the GPU
lane: up to `gpu_jobs` run at once, as long as their models fit in the budget together. One job per model at a time (a worker process or a
llama-server answers one request at a time anyway); a model that is running or loading is never evicted.

Memory. A model's vram_gb is its peak; what it measured when it loaded is what it holds idle. While a job runs, the gap between the two (a
runtime that allocates per job, like sd-cpp, or a KV cache that grows) is promised to it, and so is a whole estimate while a model loads, so a
second job is only started into room nobody running is about to take. A GPU job that needs room that running jobs hold waits, and nothing
in the GPU lane passes it (so a big job is not starved by a stream of small ones); with nothing else running it starts whatever the card
shows, as one job at a time always did. A load is measured from the card only when no other GPU job was busy meanwhile; otherwise the
estimate stands.

CPU fallback: while the whole card is taken, a high priority job for a small embedding model (someone is waiting on a search) runs on a CPU
copy of it in the CPU lane. The weights are the same, so the job's row and its vectors are the model's own.

Kept ready: with `keep_ready_gb`, the models most worth having (keepready.py) are loaded back while no GPU job is queued: into free room at
once, and in place of other idle models after the card has been quiet for `QUIET_S`. They are the last to be evicted for room and are not
unloaded for being idle.

Order: interactive before batch; within a priority, a job for a model that is already loaded (and idle) goes first (batches of one kind run
together instead of reloading weights), but never ahead of a lease, and not when the oldest job has waited longer than `max_skip_s`, which
then goes next whatever it needs.

Leases: an app that runs its own CUDA code asks for a lease. With a size (vram_gb) the lease RESERVES that much: the dispatcher frees room for
it (idle models only: it waits for running jobs to finish if it must), and keeps running other jobs in what is left (models that fit; a job
whose model does not fit waits), and other sized leases can be held at the same time. The reservation counts until the app's own process
(the pid it sent) is seen using that memory, so a model is never loaded into room the app is about to take. Without a size the lease is
EXCLUSIVE: it waits for running GPU jobs, every GPU model is freed and nothing else on the GPU runs until it is given back (the CPU lane
carries on). Either way a lease ends when released or when the app stops sending heartbeats for `ttl_s`.

Whole card: a model job or a sized lease that needs more than `whole_card_gb` (or more than the budget could ever give: the card less the
reserve) does not share the card. It waits until no GPU job runs and no lease is held, every idle GPU model is freed, the reserve is ignored,
and nothing else on the GPU starts until it ends (the CPU lane carries on). It is a way to try a model that is too big to budget for: the
card's other programs may still leave it short, and then it fails like any job that runs out of memory. Only a lease bigger than the card
itself is refused. Not sharing memory is what keeps
two GPU users from corrupting each other's work; sharing the card's time just makes both a little slower.

Deciding happens on one dispatcher thread (`step` decides one thing and, called directly, also runs it, which is how the tests drive it);
loading, running and unloading a model happen on its job's thread, and the API threads queue requests and wait on a condition variable."""

import collections
import dataclasses
import threading
import time

from stratamodels import batches, gpu, groups, keepready, memory, routing, runtimes, spend
from stratamodels.runtimes import cloud
from stratamodels.store import FINISHED

PRIORITY = {
    "high": 0,
    "normal": 1,
    "low": 2,
}  # a lower rank goes first; low (evals) waits while any high or normal job is queued
ALIASES = {
    "interactive": "high",
    "batch": "normal",
}  # the names before 2026-11-14, still accepted (and found on older rows)


def rank(p):
    """Where a job's priority puts it in the queue (an unknown name, from an older row, counts as normal)."""
    return PRIORITY.get(ALIASES.get(p, p), 1)


OPTIONS = "__options__"  # a job's params key holding the load options of a model variant (never passed to the runtime)
ALLOW_LARGE = "allowLarge"  # a job's param naming why a large-class model may take it (Jonathan, 2026-12-07): stored with the job, never passed to the runtime
GROUP = "__group__"  # a job asked for a size group: {"next": the models left to try, in order, "tried": what failed, "avoid": which stay last}; never passed to the runtime
AFTER = "__after__"  # a job's params key: the step job (a prompt upsampler) whose answer becomes this job's prompt; it waits for that job
MB = 1024.0
MAX_BULK = 100_000  # jobs in one submit_many (the Claude batch API takes 100 000 requests in a batch)
TIDY_S = 60.0  # at most this often memory is given back to the system (memory.trim)
WAIT_PER_MODEL = (
    16  # one model's waiting jobs at once unless its option `parallel` says otherwise (a vendor's rate limit)
)
WAIT_JOBS = 128  # waiting jobs (Scheduler._waits) running at once: each holds a thread and little else; a 100-picture eval goes in one batch
BATCH_TICK_S = 5.0  # how often the batcher looks (it polls each open batch every Batcher.poll_s)

CPU_FALLBACK_GB = 1.5  # embedding models up to this size may run on the CPU while the card is taken
QUIET_S = 60.0  # no GPU job running or queued for this long: kept-ready models may take the place of others
RERANK_S = 600.0
RETRY_LOAD_S = 3600.0  # a model that would not load is not tried again, unasked, for this long


class QueueError(ValueError):
    """A request the queue refuses (unknown job, a lease that is not one, a bad priority)."""


class Resident:
    def __init__(self, model, handle, vram_mb, load_s, clock, held_mb=None):
        self.model, self.handle, self.vram_mb, self.load_s = model, handle, vram_mb, load_s
        self.held_mb = held_mb  # what loading it really took on the card (0 for sd-cpp, which allocates per job); None: not known, its load overlapped other GPU work
        self.loaded_at = self.last_used = clock()
        self.jobs = 0

    @property
    def growth_mb(self):
        """What a job on it may still take beyond what it holds idle: its estimate less what it measured (the whole estimate when unknown)."""
        return max(self.model.vram_gb * MB - (self.held_mb or 0.0), 0.0)

    @property
    def frees_mb(self):
        """What unloading it gives back."""
        return self.vram_mb if self.held_mb is None else self.held_mb

    def to_json(self):
        return dict(
            model=self.model.key,
            runtime=self.model.runtime,
            roles=list(self.model.roles),
            vram_mb=round(self.vram_mb),
            load_s=round(self.load_s, 2),
            loaded_at=self.loaded_at,
            last_used=self.last_used,
            jobs=self.jobs,
        )


class Scheduler:
    def __init__(
        self,
        store,
        registry,
        models_dir,
        probe=lambda: None,
        reserve_gb=1.0,
        clock=time.time,
        get_runtime=runtimes.get,
        max_skip_s=120.0,
        gpu_jobs=2,
        cpu_jobs=4,
        wait_jobs=WAIT_JOBS,
        whole_card_gb=10.0,
        idle_unload_min=0.0,
        keep_ready_gb=0.0,
        groups=None,
        group_of=None,
        free_of=None,
    ):
        self.store, self.registry, self.models_dir, self.probe = store, registry, models_dir, probe
        self.groups = groups  # callable(role, group, needs) -> the group's served model keys, cheapest first (routing.group_members)
        self.free_of = free_of  # callable(model key) -> whether it is a free hosted model (catalogue `free`): exempt from allowLarge
        self.group_of = group_of  # callable(model key) -> its size group: a large model takes a request only with an allowLarge reason
        self.reserve_mb, self.clock, self.get_runtime, self.max_skip_s = reserve_gb * MB, clock, get_runtime, max_skip_s
        self.gpu_jobs, self.cpu_jobs = max(int(gpu_jobs), 1), max(int(cpu_jobs), 1)
        self.wait_jobs = max(int(wait_jobs), 1)
        self.whole_card_mb = whole_card_gb * MB
        self.idle_unload_s = idle_unload_min * 60.0  # 0: a model stays loaded until the room is needed
        self.trim = memory.trim
        self.keep_ready_gb = keep_ready_gb  # 0: nothing is loaded before it is asked for
        self.kept = []  # keys kept ready now, best first
        self._ranked_at = None
        self._quiet_since = None
        self._not_again = {}  # model key -> when it may be preloaded again (inf: unloaded by hand, until a job asks for it)
        self.alone = set()  # keys of the models running or loading with the whole card to themselves
        self.resident = collections.OrderedDict()  # model key -> Resident, least recently used first
        self.cv = threading.Condition()
        self._keyed = threading.Lock()
        self.control = collections.deque()
        self.events = collections.deque(maxlen=200)
        self._waiting = None
        self.held = []
        self.busy = {}  # model key -> what holds it (a job id, or "load"): never evicted, one job per model at a time
        self.waiters = collections.Counter()  # model key -> its waiting jobs running now (`waits`): busy while any is
        self._loads = collections.defaultdict(
            threading.Lock
        )  # model key -> held while it loads: waiting jobs of one model start together
        self.loading = {}  # model key -> MB promised to a load in progress
        self.running = {}  # job id -> (row, lane) of every job running now
        self._epoch = 0  # moves whenever GPU work starts or ends, so a load can tell whether its measurement overlapped other work
        self._tidy_due = None  # "jobs" ran or "models" were unloaded since memory was last given back (memory.trim)
        self._tidied = clock()
        self._dirty = False  # something changed since the dispatcher last looked
        self.batcher = batches.Batcher(self)  # jobs that asked for a vendor's batch API (batches.py): never in a lane
        self._snap = None  # (epoch, card state) read once per dispatch: nvidia-smi is slow, and nothing moved while the epoch stands

    # ---- requests (any thread) -------------------------------------------------------------------------------------------------------
    def _priority(self, p):
        p = ALIASES.get(p, p)
        if p not in PRIORITY:
            raise QueueError(f"priority must be high, normal or low, not {p!r}")
        return p

    def _notify(self):
        with self.cv:
            self._dirty = True
            self.cv.notify_all()

    def submit(self, role, params, app, priority="normal", model=None, options=None, _batch=None, _key=None):
        """Queue a model job; returns its row. `options` changes the model's load options (a variant, see Registry.variant). Raises RegistryError
        for an unknown role or a model that does not serve it. On a model with a batch API it is marked for the batcher unless it is high
        priority (image-generation models are always batched; see batches.py; `batch` in its params is not read). `_batch`: submit_many's decision for the lot it belongs to."""
        app = str(app or "unknown")[:64]
        pref = self.registry.preference(app, role)
        params = {
            **((pref.params or {}) if pref else {}),
            **(params or {}),
        }  # the app's default params (preferences), its job's own over them
        params.pop(batches.BATCH, None)
        params.pop(GROUP, None)  # the service's own fallback state: a client cannot set it
        model, prefer = groups.split_preference(model, self.registry.models)
        model = self._free_instead(role, model, [params.get(ALLOW_LARGE)], params)
        m, left = self._resolve(role, model, app, params, options, prefer, [params.get(ALLOW_LARGE)])
        grouped = self._grouped(model, m)
        self._allow_large(m.key, params.get(ALLOW_LARGE))  # kept with the job, as sent, for later validation
        if left:
            params[GROUP] = self._group_state(model, left, prefer)
        if options:
            m = self.registry.variant(
                m.key, options
            )  # before the batch decision: its options can change it (gemini's keys)
            params[OPTIONS] = dict(options)  # kept with the job, so a restart can rebuild the variant
        if _batch is None:
            _batch = (
                self.batcher.decide(m, 1, self._priority(priority))
                if (not grouped or batches.always_batch(m))
                else False
            )  # a group job must be able to move on, except image-generation models which always batch
        if _batch:
            params[batches.BATCH] = True
            params.pop(GROUP, None)  # a batched job cannot fall back to the group's next model
        step = self._upsample_step(m, params, app, priority)
        if step is not None:
            params[AFTER] = step["id"]
        j = self.store.add(
            kind="run",
            role=role,
            model=m.key,
            app=app,
            priority=self._priority(priority),
            params=params,
            submit_key=_key,
        )
        self._notify()
        return j

    def submit_many(self, role, items, app, priority="normal", model=None, options=None, batch=None, keys=None):
        """Queue one job per params dict in `items` (all on the same role, model and priority); returns their ids, in order. The role and model
        are checked before any is queued, so a refused call queues nothing. On a model with a batch API every job is marked (`batch = true`)
        and sent at the batcher's next step, unless the call is one job at high priority (image-generation models are always batched; see batches.py). `batch`, the call's old flag, and an
        item's own `batch` key are accepted and not read."""
        if not isinstance(items, list) or not all(isinstance(p, dict) for p in items):
            raise QueueError("items is a list of params objects")
        if len(items) > MAX_BULK:
            raise QueueError(f"at most {MAX_BULK} jobs in one call")
        priority = self._priority(priority)
        app = str(app or "unknown")[:64]
        if keys is not None:
            return self._submit_keyed(role, items, app, priority, model, options, keys)
        return self._queue_many(role, items, app, priority, model, options, [None] * len(items))

    def _submit_keyed(self, role, items, app, priority, model, options, keys):
        """A caller that may stop before it records the ids names each submission; asked again under the same name, it gets the job it has
        (whatever became of it), and nothing is queued or checked again for that one."""
        if (
            len(keys) != len(items)
            or len(set(keys)) != len(keys)
            or not all(0 < len(k) <= 200 and "\x00" not in k for k in keys)
        ):
            raise QueueError("keys is one distinct name of 1 to 200 characters, without NUL, for each item")
        with self._keyed:  # two calls with one key at once must not both queue it
            have = self.store.submitted(app, keys)
            new = [i for i, k in enumerate(keys) if k not in have]
            if new:
                ids = self._queue_many(
                    role, [items[i] for i in new], app, priority, model, options, [keys[i] for i in new]
                )
                have.update(zip([keys[i] for i in new], ids, strict=True))
            return [have[k] for k in keys]

    def _queue_many(self, role, items, app, priority, model, options, names):
        pref = self.registry.preference(app, role)
        base = {k: v for k, v in ((pref.params or {}) if pref else {}).items() if k not in (batches.BATCH, GROUP)}
        items = [{k: v for k, v in p.items() if k not in (batches.BATCH, GROUP)} for p in items]
        # the app's preference params count too: its tools reach the job, so they decide the model
        eff = [{**base, **p} for p in items]  # what each job will be sent, its app preferences included
        need = {
            "tools": any(p.get("tools") for p in eff),
            # a malformed value (not a list) is left for the runtime's own validation, not raised here
            "messages": [m for p in eff if isinstance(p.get("messages"), list) for m in p["messages"]],
        }
        model, prefer = groups.split_preference(model, self.registry.models)
        model = self._free_instead(role, model, [p.get(ALLOW_LARGE) for p in items], need)
        reasons = [p.get(ALLOW_LARGE) for p in items]
        m, left = self._resolve(role, model, app, need, options, prefer, reasons)
        grouped = self._grouped(model, m)
        for p in items:  # a large model takes every job in the call only with that job's own reason
            self._allow_large(m.key, p.get(ALLOW_LARGE))
        asked = self.registry.variant(m.key, options) if options else m  # its options can change the decision
        mark = (
            self.batcher.decide(asked, len(items), priority) if (not grouped or batches.always_batch(asked)) else False
        )
        extra = {batches.BATCH: True} if mark else {}
        if isinstance(m.options.get("upsample"), dict):  # each job may need its own upsampling step: one at a time
            asking = (
                f"{model}:{prefer}" if prefer else model
            )  # each submit resolves the group again: it must hear the preference
            ids = [
                self.submit(role, p, app, priority, asking, options, _batch=mark, _key=k)["id"]
                for p, k in zip(items, names, strict=True)
            ]
        else:  # one transaction for the lot: tens of thousands of rows in seconds
            if options:
                m = self.registry.variant(m.key, options)
                base[OPTIONS] = dict(options)
            # a group call: the jobs take turns among equal priorities as separate requests would (each resolution is one turn); the
            # first orders (up to the group's size) are asked for, and the jobs go round them
            orders = [[m.key, *left]] if left and not mark else []
            if orders and self.groups is not None:  # (a group call has a resolver: `left` came from it)
                for _ in range(min(len(items), len(left) + 1) - 1):
                    keys = self.groups(role, model, groups.needs(role, need))
                    if keys:
                        orders.append(self._ordered(keys, prefer, reasons))
            rows = []
            for i, p in enumerate(
                items
            ):  # `upsample` means nothing on a model without the step (as in submit, it is not stored)
                params = {**base, **{k: v for k, v in p.items() if k != "upsample"}, **extra}
                key = m.key
                if orders:
                    order = orders[i % len(orders)]
                    key = order[0]
                    self._allow_large(
                        key, p.get(ALLOW_LARGE)
                    )  # a large model takes a job only with that job's own reason
                    params[GROUP] = self._group_state(model, order[1:], prefer)
                rows.append(
                    dict(
                        kind="run", role=role, model=key, app=app, priority=priority, params=params, submit_key=names[i]
                    )
                )
            ids = self.store.add_many(rows)
            self._notify()
        return ids

    def _grouped(self, model, m):
        """True when a request named a size group (small, medium, large) and was resolved to one of its models: such a job runs on the
        queue, where a capacity failure can move it to the group's next model. The batch API cannot move a job, so it is not used."""
        return model in groups.GROUPS and m.key != model

    def _free_instead(self, role, model, reasons, params):
        """A request for the `large` group that gives no allowLarge reason (every job of a call needs its own) is tried on a free model first
        (the `free` group: strongest tier first) rather than refused; only when no free model can serve it does it go on to the large group's
        own refusal. Jonathan, 2026-12-11: free models are exempt from allowLarge. A request that names a large model is still refused."""
        if model != "large" or self.groups is None or all(isinstance(r, str) and r.strip() for r in reasons):
            return model
        if model in self.registry.models:  # a model registered under the group's name keeps its name
            return model
        need = groups.needs(role, params)
        own = self.groups(role, model, need)
        if (
            own and self.free_of is not None and self.free_of(own[0])
        ):  # the group's own first model is free: no reason needed
            return model
        return "free" if self.groups(role, "free", need) else model

    def _allow_large(self, key, reason):
        """Refuses a request for a large-class model (group `large`) that names no reason. Jonathan, 2026-12-07: a large model is sent a
        request only with allowLarge="<why>", whichever way the request came in (a job, a bulk call, the chat endpoint, MCP, an eval)."""
        if self.group_of is None:
            return
        if self.free_of is not None and self.free_of(key):  # a free model is exempt (Jonathan, 2026-12-11)
            return
        group = self.group_of(key)
        if not group:  # Jonathan, 2026-12-07: an untagged model is refused, so a new one cannot slip past the large gate (catalogue.toml)
            raise QueueError(
                f"{key} has no size group: tag it small, small-fast, medium or large in catalogue.toml before it takes a request"
            )
        if "large" not in routing.groups_of(group):  # a model also in `large` is gated like a large one
            return
        if not isinstance(reason, str) or not reason.strip():
            raise QueueError(f'{key} is a large model: send allowLarge="<the reason>" with the request to use it')

    def _ordered(self, keys, prefer, reasons):
        """A group's models with the one the caller wants first, or the ones it wants last. Avoiding a model must not turn a job that would run
        into a refusal: without an allowLarge reason for every job (`reasons`), the models that need one go behind those that do not, so an
        avoided free model still comes before a large one nobody gave a reason for."""
        keys = groups.order(keys, prefer)
        if groups.avoided(prefer) and not all(isinstance(r, str) and r.strip() for r in reasons):
            keys.sort(key=self._needs_reason)  # stable: each part keeps its order
        return keys

    def _needs_reason(self, key):
        """Whether `_allow_large` refuses model `key` to a request that gives no reason."""
        try:
            self._allow_large(key, None)
        except QueueError:
            return True
        return False

    @staticmethod
    def _group_state(group, left, prefer):
        """What a group's job keeps beside its model: the models to try next, and the ones it avoids, so moving in the queue keeps them last."""
        return {"next": left, "tried": [], "group": group, **({"avoid": prefer} if groups.avoided(prefer) else {})}

    def _resolve(self, role, model, app, params, options=None, prefer=None, reasons=()):
        """The model a job runs on, and the models left to try after it. A size group (small, medium, large) is the group's cheapest model
        that takes what the job needs (routing.group_members); the rest of the group follows it, for a job whose model runs out of capacity.
        Any other name is the registry's, as before, with nothing to fall back to."""
        if (
            model not in groups.GROUPS or model in self.registry.models
        ):  # a model registered under a group's name keeps its name
            return self.registry.resolve(role, model, app), []
        if options:
            raise QueueError(f"a model group ({model}) cannot take load options: name the model")
        if self.groups is None:
            raise QueueError("model groups are not set up in this service: name a model")
        need = groups.needs(role, params)
        keys = self.groups(role, model, need)
        if not keys:
            raise QueueError(
                f"no {model} model can serve {role!r}" + (f" with {', '.join(sorted(need))}" if need else "")
            )
        keys = self._ordered(keys, prefer, reasons)
        return self.registry.resolve(role, keys[0], app), keys[1:]

    def _upsample_step(self, m, params, app, priority):
        """A model whose options name an `upsample` step (FLUX.3 Klein: its prompt upsampler) gets the job's short prompt expanded first: a job
        on that step's role and model, queued now, whose answer becomes this job's prompt when it runs. `upsample = false` in the params skips
        it (evals, a prompt that is already a full caption); so do edits with reference pictures. Returns the step's row, or None."""
        want = params.pop("upsample", None)
        plan = m.options.get("upsample")
        if not isinstance(plan, dict) or want is False or want == 0 or params.get("ref_images"):
            return None
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return None
        role = str(plan.get("role") or "text")
        um = self.registry.resolve(role, plan.get("model"))
        return self.store.add(
            kind="run",
            role=role,
            model=um.key,
            app=app,
            priority=self._priority(priority),
            params={**(plan.get("params") or {}), "prompt": prompt},
        )

    def _waiting_on_step(self, j):
        """Whether a queued job still waits for its upsampling step (queued or running)."""
        after = (j.get("params") or {}).get(AFTER)
        if after is None:
            return False
        step = self.store.get(after, result=False)
        return step is not None and step["status"] in ("queued", "running")

    def _from_step(self, params):
        """Put the step's answer in as the prompt (the raw prompt when it failed or answered nothing); returns what to record in the result."""
        after = params.pop(AFTER, None)
        if after is None:
            return None
        step = self.store.get(after) or {}
        raw = params.get("prompt")
        text = (step.get("result") or {}).get("text") if step.get("status") == "done" else None
        text = text.strip() if isinstance(text, str) else ""
        if text:
            params["prompt"] = text
        return dict(
            job=after,
            model=step.get("model"),
            prompt_in=raw,
            prompt=params.get("prompt"),
            run_s=step.get("run_s"),
            error=None
            if text
            else (
                step.get("error")
                or f"the step {step.get('status') or 'is gone'}, no answer: the prompt as typed was used"
            ),
        )

    def lease(self, app, vram_gb=None, ttl_s=120.0, priority="normal", note=None, pid=None):
        """Queue a request for `vram_gb` of the GPU (None: all of it, exclusively); returns its row (status queued, then running once granted).
        `pid` is the app's process, whose memory on the card then counts against its reservation."""
        if vram_gb is not None and not 0 <= float(vram_gb) <= 1024:
            raise QueueError("vram_gb must be a number of GB")
        ttl = min(max(float(ttl_s or 120.0), 5.0), 3600.0)
        j = self.store.add(
            kind="lease",
            app=str(app or "unknown")[:64],
            priority=self._priority(priority),
            vram_gb=None if vram_gb is None else float(vram_gb),
            ttl_s=ttl,
            note=(note or None) and str(note)[:300],
            heartbeat_at=self.clock(),
            params=dict(pid=int(pid)) if pid else None,
        )
        self._notify()
        return j

    def _lease_row(self, job_id):
        j = self.store.get(job_id, result=False)
        if j is None or j["kind"] != "lease":
            raise QueueError(f"no lease {job_id}")
        return j

    def heartbeat(self, job_id):
        j = self._lease_row(job_id)
        if j["status"] in FINISHED:
            raise QueueError(f"lease {job_id} is {j['status']}")
        return self.store.update(job_id, heartbeat_at=self.clock())

    def release(self, job_id):
        """Give a lease back (or withdraw one still queued)."""
        j = self._lease_row(job_id)
        if j["status"] == "running":
            j = self.store.update(job_id, status="done", finished_at=self.clock())
        elif j["status"] == "queued":
            j = self.store.update(job_id, status="cancelled", finished_at=self.clock())
        self._notify()
        return j

    def cancel(self, job_id):
        """Withdraw a queued job (a running one finishes: a GPU kernel cannot be stopped half way)."""
        j = self.store.get(job_id, result=False)
        if j is None:
            raise QueueError(f"no job {job_id}")
        if j["kind"] == "lease":
            return self.release(job_id)
        if j["status"] == "queued":
            j = self.store.update(job_id, status="cancelled", finished_at=self.clock())
            self._notify()
        return j

    def wait(self, job_id, timeout=0.0):
        """The job once it has finished (a lease: once granted or finished), or as it stands after `timeout` seconds."""
        end = time.monotonic() + max(float(timeout or 0), 0.0)
        with self.cv:
            while True:
                j = self.store.get(job_id)
                if j is None:
                    raise QueueError(f"no job {job_id}")
                if j["status"] in FINISHED or (j["kind"] == "lease" and j["status"] == "running"):
                    return j
                left = end - time.monotonic()
                if left <= 0:
                    return j
                self.cv.wait(min(left, 1.0))

    def reload_registry(self, registry=None):
        """Take up a changed registry (an edit from the web app or the CLI): new jobs resolve against it, loaded models stay loaded."""
        from stratamodels.registry import Registry

        self.registry = registry if registry is not None else Registry.from_db(self.store.engine, keep=self.registry)
        self._notify()
        return self.registry

    def request(self, action, key):
        """Load or unload a model (from the Models page); returns at once, the change shows on the next status read."""
        if action not in ("load", "unload"):
            raise QueueError(f"no action {action!r}")
        m = self.registry.models.get(key)
        if m is None:
            raise QueueError(f"no model {key!r}")
        if not m.served:
            raise QueueError(f"model {key!r} ({m.runtime}) is not served here yet")
        self.control.append((action, key))
        self._notify()

    # ---- state ------------------------------------------------------------------------------------------------------------------------
    def _event(self, text):
        self.events.append(dict(at=self.clock(), text=text))

    @property
    def current(self):
        """The job that has been running longest (None when nothing runs); `status()["running"]` lists them all."""
        with self.cv:
            return next(iter(self.running.values()), (None,))[0]

    def status(self, state=None):
        state = self.probe() if state is None else state
        with self.cv:
            res = [dict(r.to_json(), busy=k in self.busy) for k, r in self.resident.items()]
            running = [dict(j, lane=lane) for j, lane in self.running.values()]
        q = self.store.queued(light=True)  # the queue is shown by what it is, not by its prompts
        budget = None
        leases = [j for j in self.store.running() if j["kind"] == "lease"]
        if state:
            own = gpu.own_used_mb(state)
            budget = dict(
                total_mb=state["total_mb"],
                used_mb=state["used_mb"],
                own_mb=own,
                other_mb=max(state["used_mb"] - own, 0.0),
                reserve_mb=self.reserve_mb,
                reserved_mb=self.outstanding_mb(state, leases),
                pending_mb=self.pending_mb(),
                free_for_models_mb=max(self.free_mb(state, leases), 0.0),
            )
        exclusive = next((j for j in leases if j["vram_gb"] is None), None)
        return dict(
            gpu=state,
            budget=budget,
            resident=res,
            keep_ready=list(self.kept),
            current=running[0] if running else None,
            running=running,
            slots=dict(gpu=self.gpu_jobs, cpu=self.cpu_jobs, wait=self.wait_jobs),
            whole_card_mb=self.whole_card_mb,
            lease=exclusive or (leases[0] if leases else None),
            leases=leases,
            queued=q,
            events=list(self.events)[-30:],
            batches=self.batcher.status(),
        )

    @staticmethod
    def outstanding_mb(state, leases):
        """MB promised to sized leases that their processes have not taken yet (a reservation counts until the app's pid is seen using it)."""
        used = {p["pid"]: p["used_mb"] for p in (state or {}).get("processes", [])}
        return sum(
            max(l["vram_gb"] * MB - used.get((l.get("params") or {}).get("pid"), 0.0), 0.0)
            for l in leases
            if l["vram_gb"] is not None
        )

    def pending_mb(self):
        """MB the service's own work is about to take that the card may not show yet: a loading model's whole estimate, and for a model running
        a job, its estimate beyond what it measured when it loaded (the room a job's own allocations grow into)."""
        with self.cv:
            p = sum(self.loading.values())
            for k in self.busy:
                r = self.resident.get(k)
                if r is not None and k not in self.loading:
                    p += r.growth_mb
        return p

    def free_mb(self, state, leases=None):
        """MB the service may still fill: the card's free memory less the reserve kept for the desktop, what sized leases have reserved, and
        what running and loading jobs are about to take."""
        leases = self.held if leases is None else leases
        return (
            state["total_mb"]
            - state["used_mb"]
            - self.reserve_mb
            - self.outstanding_mb(state, leases)
            - self.pending_mb()
        )

    # ---- models (loads and runs on a job's thread; room is made by the dispatcher) ---------------------------------------------------
    def _state(self):
        """The card's state for the dispatcher's decisions: read again once GPU work has started, ended, loaded or been freed since."""
        snap = self._snap
        if snap is not None and snap[0] == self._epoch:
            return snap[1]
        epoch, state = self._epoch, self.probe()
        self._snap = (epoch, state)
        return state

    @staticmethod
    def _on_gpu(model):
        return model is not None and model.vram_gb > 0

    def _gpu_busy(self, but=None):
        """Keys of the GPU models running or loading now (other than `but`)."""
        with self.cv:
            return [k for k in self.busy if k != but and self._on_gpu(self._model_of_key(k))]

    def _model_of_key(self, key):
        r = self.resident.get(key)
        return r.model if r is not None else self.registry.models.get(key)

    def _unload(self, key, why):
        with self.cv:
            r = self.resident.pop(key, None)
            if r is not None and self._on_gpu(r.model):
                self._epoch += 1
        if r is None:
            return
        try:
            self.get_runtime(r.model.runtime).unload(r.handle)
        except Exception:
            pass  # freeing must not fail the job that needed the room
        self._tidy_due = "models"
        self._event(f"unloaded {key} ({why})")

    def _idle(self):
        """Resident models no job is using, least recently used first: the only ones that may be evicted."""
        with self.cv:
            return [(k, r) for k, r in self.resident.items() if k not in self.busy]

    def _whole(self, need_mb):
        """Whether `need_mb` (a model's estimate or a lease's size) takes the whole card: more than `whole_card_gb`, or more than the budget
        could ever give."""
        if need_mb > self.whole_card_mb:
            return True
        state = self._state()
        return bool(state) and need_mb > state["total_mb"] - self.reserve_mb

    def _whole_model(self, model):
        return self._on_gpu(model) and self._whole(model.vram_gb * MB)

    def _card_taken(self):
        """Why a whole-card job or lease must wait now (GPU jobs running or loading, leases held), or None when the card is free."""
        if self.held:
            return f"{len(self.held)} lease(s) hold part of it"
        if self._gpu_busy():
            return "the jobs running on it finish first"
        return None

    def _unload_idle(self):
        """Unload what no job has used for idle_unload_s (dispatcher thread, like every eviction, so nothing can start on it meanwhile). A model
        with a job queued stays: it is waiting for room or a lease, not idle."""
        if not self.idle_unload_s:
            return
        since = self.clock() - self.idle_unload_s
        old = [(k, r) for k, r in self._idle() if max(r.last_used, r.loaded_at) < since and k not in self.kept]
        wanted = {q["model"] for q in self.store.queued(light=True)} if old else set()
        for k, _ in old:
            if k not in wanted:
                self._unload(k, f"idle for {self.idle_unload_s / 60:g} min")

    def _make_room(self, need_mb, keep=None, why=None):
        """Unload idle models, least recently used first, until `need_mb` fits (None: every idle GPU model). Without a GPU there is no budget
        to keep. Models running a job are never unloaded."""
        if need_mb is None:
            for k, r in self._idle():
                if k != keep and (self._on_gpu(r.model) or r.vram_mb > 0):
                    self._unload(k, why or "lease wants the whole GPU")
            return
        state = self._state()
        if not state:
            return
        free = self.free_mb(state)
        for k, r in sorted(self._idle(), key=lambda kr: kr[0] in self.kept):  # the kept-ready last; least recent first
            if free >= need_mb:
                break
            if k == keep:
                continue
            free += r.frees_mb
            self._unload(k, why or f"room for {need_mb / MB:.1f} GB")

    def _need_mb(self, model):
        """MB a job for `model` will take beyond what the card shows now: the whole estimate to load it, or its growth if it is loaded."""
        with self.cv:
            r = self.resident.get(model.key)
        if not self._same(r, model):
            return model.vram_gb * MB
        return max(model.vram_gb * MB - (r.held_mb or 0.0), 0.0)

    @staticmethod
    def _same(r, model):
        """Whether resident `r` is `model` as it stands (not loaded with a runtime, file or options since edited)."""
        return r is not None and (r.model.runtime, r.model.name, r.model.options) == (
            model.runtime,
            model.name,
            model.options,
        )

    def _room_now(self, model):
        """Whether `model` fits now beside the work running, counting idle models as room (they can be evicted)."""
        state = self._state()
        if not state:
            return True
        idle = sum(r.frees_mb for k, r in self._idle() if k != model.key)
        return self.free_mb(state) + idle >= self._need_mb(model)

    def _ensure(self, model):
        """The loaded handle for `model`, loading it when needed (the dispatcher has made room); returns (Resident, seconds spent loading)."""
        with self.cv:
            r = self.resident.get(model.key)
        if r is not None and (r.model.runtime, r.model.name, r.model.options) != (
            model.runtime,
            model.name,
            model.options,
        ):
            self._unload(model.key, "its runtime, file or options were edited")
            r = None  # the old handle belongs to the old runtime and settings
        if r is not None:
            with self.cv:
                self.resident.move_to_end(model.key)
            return r, 0.0
        with self._loads[
            model.key
        ]:  # waiting jobs of one model start at once: the first loads it, the rest use that handle
            with self.cv:
                r = self.resident.get(model.key)
            if r is not None and self._same(r, model):
                return r, 0.0
            return self._load(model)

    def _load(self, model):
        with self.cv:
            alone, epoch = not self._gpu_busy(but=model.key), self._epoch
        before = gpu.own_used_mb(self.probe())
        t0 = time.perf_counter()
        handle = self.get_runtime(model.runtime).load(model, self.models_dir)
        load_s = time.perf_counter() - t0
        measured = gpu.own_used_mb(self.probe()) - before
        with self.cv:
            alone = alone and epoch == self._epoch and not self._gpu_busy(but=model.key)
            held = max(measured, 0.0) if alone else None
            r = Resident(model, handle, held if held else model.vram_gb * MB, load_s, self.clock, held)
            self.resident[model.key] = r
            self.loading.pop(model.key, None)
            self._epoch += 1
        self._event(f"loaded {model.key} in {load_s:.1f} s ({r.vram_mb / MB:.1f} GB)")
        return r, load_s

    def _model_of(self, j):
        """The model a queued job runs on (a variant from before a restart is rebuilt from its options), or None."""
        model = self.registry.models.get(j["model"])
        options = (j["params"] or {}).get(OPTIONS)
        if model is None and options and "~" in (j["model"] or ""):
            try:
                model = self.registry.variant(j["model"].split("~")[0], options)
            except Exception:
                model = None
        return model

    def _lane(self, j):
        return "gpu" if j["kind"] == "lease" or self._on_gpu(self._model_of(j)) else "cpu"

    def load_of(self):
        """{model key: its open jobs (queued or running) as a share of what it takes at once}: a model's own limit (its option `parallel`, the
        vendor's rate limit, default WAIT_PER_MODEL) is what balances equal-priority models in a group (routing.group_members `load`)."""
        out = {}
        for key, n in self.store.open_by_model().items():
            m = self.registry.models.get(key)
            cap = max(int((m.options or {}).get("parallel") or WAIT_PER_MODEL), 1) if m is not None else WAIT_PER_MODEL
            out[key] = n / cap
        for (
            key,
            m,
        ) in (
            self.registry.models.items()
        ):  # a vendor's requests a minute (option `limits`, or `rpm`): the share used in each window counts too
            try:
                limits = cloud.limits_of(m.options)
            except Exception:  # a model that cannot be called says so when it is
                limits = []
            if limits and (m.options or {}).get("model"):
                gate = self._seed_gate(key, m, limits)
                out[key] = max(out.get(key, 0.0), cloud.share(gate, limits))
        return out

    def _seed_gate(self, key, m, limits):
        """The rate-limit counter of model `key`, seeded from the ledger (once per counter: after a restart it holds the calls the windows still
        hold). Returns the counter's key."""
        try:
            provider = getattr(runtimes.get(m.runtime), "PROVIDER", None)
        except Exception:
            provider = None
        gate = cloud.gate_key(m.runtime, m.options["model"])
        if provider:
            cloud.seed(
                gate,
                limits,
                lambda since, p=provider, mid=m.options["model"], k=key: spend.call_times(p, since, mid, k),
            )
        return gate

    def _cap_of(self, key):
        m = self.registry.models.get(key)
        return max(int((m.options or {}).get("parallel") or WAIT_PER_MODEL), 1) if m is not None else WAIT_PER_MODEL

    def _rate_full(self, key):
        """Whether the vendor's own rate window for model `key` (option `limits`) is used up: a call would wait for it."""
        m = self.registry.models.get(key)
        if m is None or not (m.options or {}).get("model"):
            return False
        try:
            limits = cloud.limits_of(m.options)
            if not limits:
                return False
            return cloud.share(self._seed_gate(key, m, limits), limits) >= 1.0
        except Exception:
            return False

    def _rebalance(self, q, spare):
        """The group queue: a job asked for a size group (not for a model) waits for the first model of the group that has room, not for the one
        it was first given. A queued job whose model is full (its `parallel` calls under way, or its rate window used up) moves to the first of
        the group's other models that is neither, keeping the failure fallbacks (the model it leaves goes to the end of them, before any
        the job avoids). Returns the updated row, or None when it stays."""
        grp = (q.get("params") or {}).get(GROUP)
        if not grp or not grp.get("next") or q["kind"] != "run":
            return None
        for i, key in enumerate(grp["next"]):
            m = self.registry.models.get(key)
            if m is None or not m.served or not self._waits(m):
                continue
            if self.waiters[key] + spare[key] >= self._cap_of(key) or self._rate_full(key):
                continue
            full = self.store.get(
                q["id"], result=False
            )  # the dispatcher's rows hold only the scheduling keys: move the whole params
            if full is None or full["status"] != "queued":
                return None
            params = dict(full["params"] or {})
            left = [k for j, k in enumerate(grp["next"]) if j != i] + [q["model"]]
            params[GROUP] = {**grp, "next": self._ordered(left, grp.get("avoid"), [params.get(ALLOW_LARGE)])}
            moved = self.store.update(q["id"], model=key, params=params)
            if moved is None:
                return None
            spare[key] += 1
            self._event(f"job {q['id']} ({q['role']}) waits in the group queue: {q['model']} is full, {key} has room")
            return moved
        return None

    def _wait_capped(self, q):
        """Whether the model of queued job `q` already has its `parallel` waiting jobs running (option, default WAIT_PER_MODEL)."""
        m = self._model_of(q)
        cap = max(int((m.options or {}).get("parallel") or WAIT_PER_MODEL), 1) if m is not None else WAIT_PER_MODEL
        return self.waiters[q["model"]] >= cap

    def _waits(self, model):
        """Whether `model`'s jobs mostly wait on another model (image-kind or vectorise asking Claude): they run in the wait lane, many at once
        and several per model, so their delegated calls are queued together and go as one batch instead of one batch (2 minutes) each."""
        if model is None or self._on_gpu(model):
            return False
        try:
            w = getattr(self.get_runtime(model.runtime), "waits", None)
        except Exception:
            return False
        return bool(callable(w) and w(model.options or {}))

    # ---- dispatching (one thread) -----------------------------------------------------------------------------------------------------
    def _do_control(self):
        """Pending load/unload requests. An unload of a model in use waits for its job; a load is returned as a ticket to run like a job."""
        later, ticket = [], None
        while self.control:
            action, key = self.control.popleft()
            m = self.registry.models.get(key)
            if m is None:
                continue
            with self.cv:
                in_use = key in self.busy
            if action == "unload":
                if in_use:
                    later.append((action, key))
                else:
                    self._not_again[key] = float("inf")
                    self._unload(key, "asked from the Models page")
                continue
            if in_use or ticket is not None:
                later.append((action, key))
                continue
            with self.cv:
                if key in self.resident:
                    continue
            if self._whole_model(m):
                if self._card_taken():
                    later.append((action, key))  # waits for the whole card like a job
                    continue
                self._make_room(None, keep=key, why=f"{key} takes the whole GPU")
            elif self._on_gpu(m) and self._gpu_busy() and not self._room_now(m):
                later.append((action, key))  # waits for room like a job
                continue
            else:
                self._make_room(m.vram_gb * MB)
            ticket = self._take(None, m, "gpu" if self._on_gpu(m) else "cpu")
        self.control.extend(later)
        return ticket

    def _next(self, queued):
        if not queued:
            return None
        top = min(rank(j["priority"]) for j in queued)
        cands = [j for j in queued if rank(j["priority"]) == top]
        if self.clock() - cands[0]["submitted_at"] > self.max_skip_s:
            return cands[0]
        ahead = []  # a job for a loaded model may jump the queue, but never past a lease: an app is waiting on it
        for j in cands:
            if j["kind"] == "lease":
                break
            ahead.append(j)
        with self.cv:
            idle = [j for j in ahead if j["model"] in self.resident]
        return idle[0] if idle else cands[0]

    def _held_leases(self):
        """The leases held now, after expiring those whose app went quiet."""
        held = []
        for j in self.store.running():
            if j["kind"] != "lease":
                continue
            if self.clock() - (j["heartbeat_at"] or j["started_at"] or 0) > (j["ttl_s"] or 120.0):
                self.store.update(
                    j["id"], status="expired", finished_at=self.clock(), error="no heartbeat within its ttl"
                )
                self._event(f"lease {j['id']} ({j['app']}) expired")
                self._notify()
                continue
            held.append(j)
        self.held = held
        return held

    def _fits(self, j):
        """Whether a model job can run beside the sized leases held now: its model is loaded, or would fit once every other model is freed."""
        if not self.held:
            return True
        m = self.registry.models.get(j["model"])
        if m is None or m.key in self.resident:
            return True
        state = self._state()
        if not state:
            return True
        return self.free_mb(state) + sum(r.frees_mb for r in list(self.resident.values())) >= m.vram_gb * MB

    def _wait_note(self, j, text):
        if self._waiting != j["id"]:
            self._waiting = j["id"]
            self._event(text)

    def _grant(self, j):
        """Free what the lease asked for and grant it. A sized lease waits (stays queued, and nothing on the GPU passes it) while running jobs,
        other programs and leases hold so much that the room is not there even with every idle model freed. An exclusive lease waits until the sized ones held now are given back and the GPU jobs running now finish, and so
        does a sized one too big to share the card (see Whole card), which is then granted whatever the reserve."""
        need = None if j["vram_gb"] is None else j["vram_gb"] * MB
        if need is not None and self._whole(need):
            return self._grant_whole(j, need)
        if need is None and self.held:
            self._wait_note(
                j, f"lease {j['id']} ({j['app']}) waits for the whole GPU: {len(self.held)} lease(s) hold part of it"
            )
            return None
        if need is None and self._gpu_busy():
            self._wait_note(
                j, f"lease {j['id']} ({j['app']}) waits for the whole GPU: the jobs running on it finish first"
            )
            return None
        self._make_room(need)
        state = self._state() if need is not None else None
        if state and self.free_mb(state) < need:
            who = (
                "running jobs and other programs hold the card" if self._gpu_busy() else "other programs hold the card"
            )
            self._wait_note(j, f"lease {j['id']} ({j['app']}) waits for {need / MB:.1f} GB: {who}")
            return None
        claimed = self.store.claim(j["id"], status="running", started_at=self.clock(), heartbeat_at=self.clock())
        if claimed is None:
            return None  # withdrawn while the room was being made
        self._event(f"lease {j['id']} granted to {j['app']}" + (f" ({j['note']})" if j["note"] else ""))
        self._notify()
        return claimed

    def _grant_whole(self, j, need):
        state = self._state()
        if state and need > state["total_mb"]:
            j = self.store.update(
                j["id"],
                status="failed",
                finished_at=self.clock(),
                error=f"{j['vram_gb']:g} GB will never fit: the card has {state['total_mb'] / MB:.1f} GB",
            )
            self._notify()
            return j
        why = self._card_taken()
        if why:
            self._wait_note(j, f"lease {j['id']} ({j['app']}) waits for the whole GPU ({need / MB:.1f} GB): {why}")
            return None
        self._make_room(None, why=f"lease {j['id']} takes the whole GPU")
        claimed = self.store.claim(j["id"], status="running", started_at=self.clock(), heartbeat_at=self.clock())
        if claimed is None:
            return None
        self._event(
            f"lease {j['id']} granted to {j['app']} with the whole GPU ({need / MB:.1f} GB, nothing else on it, at its own risk)"
            + (f" ({j['note']})" if j["note"] else "")
        )
        self._notify()
        return claimed

    def _lane_jobs(self, lane):
        with self.cv:
            return sum(1 for _, ln in self.running.values() if ln == lane)

    def _pick_gpu(self, queued, exclusive):
        """The GPU lane's next lease or job that may start now, or None (an exclusive lease is held, the slots are full, or the head waits)."""
        if exclusive:
            return None
        with self.cv:
            busy = set(self.busy)
        cands = [
            q for q in queued if q["kind"] == "lease" or q["model"] not in busy
        ]  # a busy model's job waits for it, others may pass
        j = self._next(cands)
        if j is None or j["kind"] == "lease":
            return j
        m = self._model_of(j)
        if m is not None and self._whole_model(m):
            why = self._card_taken()
            if why:  # nothing on the GPU passes it, or it would never find the card empty
                self._wait_note(j, f"job {j['id']} ({j['role']}) waits for the whole GPU ({m.vram_gb:g} GB): {why}")
                return None
            return j
        if self._lane_jobs("gpu") >= self.gpu_jobs:
            return None
        if not self._fits(j):  # does not fit beside the leases: something smaller may
            j = next(
                (q for q in cands if q["kind"] == "run" and q["priority"] == j["priority"] and self._fits(q)), None
            )
            if j is None:
                return None
        m = self._model_of(j)
        if m is not None and self._whole_model(m):
            return None  # a smaller job stood in for one that cannot run beside the leases; a whole-card one waits for them
        if m is not None and self._gpu_busy() and not self._room_now(m):
            self._wait_note(j, f"job {j['id']} ({j['role']}) waits for {m.vram_gb:g} GB: the jobs running now hold it")
            return None  # nothing on the GPU passes it, so a big job is not starved by small ones
        return j

    def _pick_cpu(self, queued):
        cpu_full, wait_full = self._lane_jobs("cpu") >= self.cpu_jobs, self._lane_jobs("wait") >= self.wait_jobs
        with self.cv:
            busy = set(self.busy)
            waiting = set(self.waiters)
        cands = []
        spare = (
            collections.Counter()
        )  # model key -> jobs moved onto it in this pass, so one free slot is not given to a whole backlog
        # the group queue gives a free slot to the highest priority job first, the oldest within a priority (the queue arrives in id order)
        waits: dict[str, bool] = {}  # per pass: the facts of a model do not change between its queued jobs
        rate_full: dict[str, bool] = {}
        for q in sorted(queued, key=lambda q: (rank(q["priority"]), q["id"])):
            key = q["model"]
            if key not in waits:
                waits[key] = self._waits(self._model_of(q))
            if waits[key]:  # beside the model's other waiting jobs, never beside its load from the Models page
                if key not in rate_full:
                    rate_full[key] = self._rate_full(key)
                if self._wait_capped(q) or rate_full[key]:
                    moved = self._rebalance(q, spare)
                    if moved is not None:
                        q = moved
                        key = q["model"]
                        if key not in waits:
                            waits[key] = self._waits(self._model_of(q))
                ok = not wait_full and (key not in busy or key in waiting) and not self._wait_capped(q)
            else:
                ok = not cpu_full and key not in busy
            if ok:
                cands.append(q)
        return cands[0] if cands else None  # the queue is walked in (priority, id) order: the first job that can run

    def _take(self, j, model, lane):
        """Mark `model` busy for job `j` (None: a load asked from the Models page) and return the ticket its thread runs."""
        with self.cv:
            key = model.key if model is not None else j["model"]
            if j is not None:
                self._not_again.pop(key, None)
            if lane == "wait":
                self.waiters[key] += 1
                self.busy.setdefault(key, j["id"] if j else "load")
            else:
                self.busy[key] = j["id"] if j else "load"
            if model is not None and not self._same(self.resident.get(key), model) and self._on_gpu(model):
                self.loading[key] = model.vram_gb * MB
            if model is not None and lane == "gpu" and self._whole_model(model):
                self.alone.add(key)
            entry = None
            if j is not None:
                entry = self.running[j["id"]] = (
                    j,
                    lane,
                )  # the ticket's own mark: a retry may replace it before this ticket ends
            if lane == "gpu":
                self._epoch += 1
        return dict(job=j, model=model, key=key, lane=lane, entry=entry)

    def dispatch(self):
        """Decide one thing: grant a lease (returns its row), or claim a job or a load (returns a ticket for `execute`), or None."""
        self._snap = None
        exclusive = any(l["vram_gb"] is None or self._whole(l["vram_gb"] * MB) for l in self._held_leases())
        with self.cv:
            exclusive = exclusive or bool(self.alone)  # a whole-card job or load runs with nothing beside it
        if not exclusive:  # load requests wait too: the holder has the card to itself
            t = self._do_control()
            if t is not None:
                return t
        queued = [
            q for q in self.store.queued(light=True) if not self._waiting_on_step(q) and not self.batcher.takes(q)
        ]  # a job waits for its upsampling step; a batch job is the batcher's
        gpu_q, cpu_q = [], []
        for q in queued:
            (gpu_q if self._lane(q) == "gpu" else cpu_q).append(q)
        if exclusive:
            t = self._fall_back(gpu_q)
            if t is not None:
                return t
        g = self._pick_gpu(gpu_q, exclusive)
        c = self._pick_cpu(cpu_q)
        order = sorted(
            (x for x in (g, c) if x is not None),
            key=lambda q: (rank(q["priority"]), q["submitted_at"], q["id"]),
        )
        for j in order:
            if j["kind"] == "lease":
                r = self._grant(j)
                if r is not None:
                    return r
                continue  # it waits; nothing on the GPU passes it, the CPU lane may
            model = self._model_of(j)
            lane = "gpu" if j is g else ("wait" if self._waits(model) else "cpu")
            if lane == "gpu" and model is not None and self._whole_model(model):
                self._make_room(None, keep=model.key, why=f"{model.key} takes the whole GPU")
                self._event(
                    f"job {j['id']} ({j['role']}) runs {model.key} on the whole GPU ({model.vram_gb:g} GB, nothing else on it, at its own risk)"
                )
            elif lane == "gpu" and model is not None:
                self._make_room(self._need_mb(model), keep=model.key)
            provenance = (
                dict(options=dict(model.options), settings_hash=model.settings_hash) if model is not None else {}
            )  # what it ran with, kept on the row: the key alone stays the same when models.toml's options change
            claimed = self.store.claim(j["id"], status="running", started_at=self.clock(), **provenance)
            if claimed is None:
                continue  # withdrawn after the queue was read
            if model is None or not model.served:
                return dict(job=claimed, model=None, key=None, lane=lane)
            return self._take(claimed, model, lane)
        if exclusive or self.control:
            return None
        return self._keep_ready(gpu_q)

    # ---- CPU fallback ------------------------------------------------------------------------------------------------------------------
    def _cpu_copy(self, model):
        if model is None or not model.served or model.runtime != "llama-embed" or model.vram_gb > CPU_FALLBACK_GB:
            return None
        return dataclasses.replace(model, key=f"{model.key}~cpu", vram_gb=0.0, options={**model.options, "cpu": True})

    def _fall_back(self, gpu_queued):
        """A ticket running the first high priority job that can on a CPU copy of its model, or None."""
        if self._lane_jobs("cpu") >= self.cpu_jobs:
            return None
        for j in gpu_queued:
            if j["kind"] != "run" or rank(j["priority"]) != rank("high"):
                continue
            model = self._model_of(j)
            copy = self._cpu_copy(model)
            if copy is None or copy.key in self.busy:
                continue
            claimed = self.store.claim(
                j["id"],
                status="running",
                started_at=self.clock(),
                options=dict(model.options),
                settings_hash=model.settings_hash,  # apps key caches on it: the vectors are the model's, wherever it ran
            )
            if claimed is None:
                continue
            self._event(f"job {j['id']} ({j['role']}) runs {model.key} on the CPU: the GPU is taken")
            return self._take(claimed, copy, "cpu")
        return None

    # ---- kept ready -------------------------------------------------------------------------------------------------------------------
    def _keepable(self, key):
        m = self.registry.models.get(key)
        return m if m is not None and m.served and self._on_gpu(m) and not self._whole_model(m) else None

    def _rerank(self, state):
        now = self.clock()
        if self._ranked_at is not None and now - self._ranked_at < RERANK_S:
            return
        self._ranked_at = now
        budget = min(self.keep_ready_gb, (state["total_mb"] - self.reserve_mb) / MB)
        ranked = keepready.rank(self.store.used(now - keepready.WINDOW_S), now, self._keepable)
        self.kept = keepready.pack(ranked, lambda k: self.registry.models[k].vram_gb, budget)

    def _keep_ready(self, gpu_queued):
        """A ticket loading the best kept-ready model that is not loaded, when nothing on the GPU is queued and no lease is held."""
        state = self._state() if self.keep_ready_gb > 0 else None
        if not state:
            self.kept = []
            return None
        busy = self._gpu_busy()
        if gpu_queued or busy or self.held:
            self._quiet_since = None
        elif self._quiet_since is None:
            self._quiet_since = self.clock()
        with self.cv:
            loading = bool(self.loading)
        if gpu_queued or self.held or loading:
            return None
        self._rerank(state)
        quiet = self._quiet_since is not None and self.clock() - self._quiet_since >= QUIET_S
        for key in self.kept:
            model = self._keepable(key)
            with self.cv:
                have = key in self.resident or key in self.busy
            if model is None or have or self._not_again.get(key, 0.0) > self.clock():
                continue
            need = model.vram_gb * MB
            free = self.free_mb(state)
            if free < need:
                others = [r for k, r in self._idle() if k not in self.kept]
                if not quiet or free + sum(r.frees_mb for r in others) < need:
                    continue
                self._make_room(need, why=f"{key} is wanted more often")
            self._event(f"keeping {key} ready")
            return self._take(None, model, "gpu")
        return None

    def execute(self, t):
        """Run a ticket from `dispatch` (on its own thread, or inline from `step`); returns the job's final row (None for a load)."""
        try:
            if t["job"] is None:
                try:
                    self._ensure(t["model"])
                except Exception as e:
                    self._not_again[t["key"]] = self.clock() + RETRY_LOAD_S
                    self._event(f"could not load {t['key']}: {e}")
                return None
            return self._run(t["job"], t["model"])
        finally:
            self._tidy_due = self._tidy_due or "jobs"
            with self.cv:
                if t["key"] is not None and t["lane"] == "wait":
                    self.waiters[t["key"]] -= 1
                    if self.waiters[t["key"]] <= 0:
                        del self.waiters[t["key"]]
                        self.busy.pop(t["key"], None)
                elif t["key"] is not None:
                    self.busy.pop(t["key"], None)
                    self.loading.pop(t["key"], None)
                    self.alone.discard(t["key"])
                if t["job"] is not None and ("entry" not in t or self.running.get(t["job"]["id"]) is t["entry"]):
                    self.running.pop(
                        t["job"]["id"], None
                    )  # only this ticket's entry: a retry queued in its place is not ours
                if t["lane"] == "gpu":
                    self._epoch += 1
            self._notify()

    def _run(self, j, model):
        params = dict(j["params"] or {})
        params.pop(OPTIONS, None)
        grp = params.pop(GROUP, None)
        free_group = bool(grp and grp.get("next") and routing.split_group(grp.get("group") or "")[0])
        free_only = bool(grp and routing.split_group(grp.get("group") or "")[0])  # the group's last model too
        reason = params.pop(
            ALLOW_LARGE, None
        )  # stored for validation, not a runtime param; a delegated call carries it on
        params.pop(batches.BATCH, None)  # asked for a batch on a model without a batch API: it runs at once
        upsampled = self._from_step(params)
        load_s = 0.0
        try:
            if model is None or not model.served:
                raise runtimes.RunError(f"model {j['model']!r} is no longer served")
            self._allow_large(
                j["model"], reason
            )  # checked again now: the model's size may have changed while the job waited
            r, load_s = self._ensure(model)
            t0 = time.perf_counter()
            try:
                token = groups.LARGE_REASON.set(reason)
                fast = cloud.FAST.set(free_group)  # a free-group job goes to the next model at the first 429 or stall
                only = cloud.FREE_ONLY.set(free_only)  # and never spends: no paid key behind a free one
                try:
                    with spend.job(j.get("app"), j["id"]):  # a cloud API call's ledger row names the app and the job
                        result = self.get_runtime(model.runtime).run(r.handle, params)
                finally:
                    groups.LARGE_REASON.reset(token)
                    cloud.FAST.reset(fast)
                    cloud.FREE_ONLY.reset(only)
                if upsampled is not None and isinstance(result, dict):
                    result = {**result, "upsampled": upsampled}  # what was typed, what the picture was made from
            except runtimes.RunError:
                raise
            except Exception:
                self._unload(model.key, "it failed while running")
                raise  # a model that threw (out of memory, a CUDA error) is reloaded fresh next time
            finally:
                r.last_used = self.clock()
                r.jobs += 1
            run_s = round(time.perf_counter() - t0, 3)
            # A chat answer carries the model's own time, without the wait for the queue or a load, so a caller can compare speed.
            if j["role"] == "chat" and isinstance(result, dict):
                result = {**result, "run_s": run_s}
            return self.store.update(
                j["id"],
                status="done",
                result=result,
                finished_at=self.clock(),
                load_s=round(load_s, 3),
                run_s=run_s,
            )
        except Exception as e:
            moved = self._next_in_group(j, e)
            if moved is not None:
                return moved
            return self.store.update(
                j["id"],
                status="failed",
                error=str(e) if isinstance(e, runtimes.RunError) else f"{type(e).__name__}: {e}",
                finished_at=self.clock(),
                load_s=round(load_s, 3),
            )

    def _next_in_group(self, j, error):
        """A job asked for a group whose model failed goes back on the queue for the group's next model, with the failure kept in its
        params: whatever the error. A model's 400 may be that model's alone, so only the same kind of refusal from several different
        models (groups.next_model) makes the request the fault and fails the job; so does the last model of the group."""
        grp = (j.get("params") or {}).get(GROUP)
        if not grp or not grp.get("next"):
            return None
        earlier = grp.get("tried", [])
        if not groups.next_model(error, earlier):
            return None
        nxt, left = grp["next"][0], grp["next"][1:]
        tried = [*earlier, {"model": j["model"], "error": str(error)[:300], "fault": groups.fault(error)}]
        params = {k: v for k, v in (j["params"] or {}).items() if k not in (GROUP, batches.BATCH)}
        params[GROUP] = {**grp, "next": left, "tried": tried}
        why = "has no capacity" if tried[-1]["fault"] == "capacity" else "refused it"
        self.events.append(dict(at=self.clock(), job=j["id"], text=f"{j['model']} {why}: {nxt} next"))
        self._notify()
        return self.store.update(j["id"], status="queued", model=nxt, params=params, error=None, started_at=None)

    def _tidy(self):
        """Give memory freed since last time back to the system, at most every TIDY_S."""
        due = self._tidy_due
        if due is None or self.clock() - self._tidied < TIDY_S:
            return
        self._tidy_due, self._tidied = None, self.clock()
        self.trim(collect=due == "models")

    def step(self):
        """Decide one thing and do it here, start to finish (what the tests drive): a load/unload request, then the next job that can run
        beside the sized leases held. Returns the job or lease it handled, or None."""
        t = self.dispatch()
        if t is None or "job" not in t:
            return t  # nothing, or a lease's row
        return self.execute(t)

    def start(self):
        """Run the dispatcher on a daemon thread, each job on a thread of its own; returns the event that stops it (running jobs finish)."""
        stop = threading.Event()
        n = self.store.recover()
        if n:
            self._event(f"{n} job(s) were running when the service stopped; marked failed")
        self.batcher.resume()

        def loop():
            while not stop.is_set():
                with self.cv:
                    self._dirty = False
                try:
                    self._unload_idle()
                    self._tidy()
                    t = self.dispatch()
                except Exception as e:
                    t = None
                    self._event(f"worker error: {type(e).__name__}: {e}")
                if t is not None and "job" in t:
                    name = f"job-{t['job']['id']}" if t["job"] else f"load-{t['key']}"
                    threading.Thread(target=self.execute, args=(t,), name=name, daemon=True).start()
                elif t is None:
                    with self.cv:
                        if not self._dirty:
                            self.cv.wait(1.0)

        def batch_loop():
            while not stop.wait(BATCH_TICK_S):
                try:
                    self.batcher.step()
                except Exception as e:
                    self._event(f"batcher error: {type(e).__name__}: {e}")

        threading.Thread(target=loop, name="gpu-dispatcher", daemon=True).start()
        threading.Thread(target=batch_loop, name="batcher", daemon=True).start()
        return stop
