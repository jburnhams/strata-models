# Routing: cloud or local

Every way a role can be served, local and cloud, mapped to power and cost, ranked for a job. Code: [`routing.py`](../src/stratamodels/routing.py); data: [`catalogue.toml`](../src/stratamodels/catalogue.toml) (the data folder's `catalogue.toml` is merged over it, field by field).

```bash
strata-models catalogue                         # every backend and cloud model: order, use, tier, price or quota a call
strata-models route vision-language --goal best # ask the running service: options ranked, the pick, and what it would pick if every backend could be called
curl 'http://omarchy:8366/api/route/text?goal=cheapest&private=true'
curl http://omarchy:8366/api/allowances         # what is left on codex, opencode and the API keys (cached 5 min)
```

## What it compares

| Source | Gives |
|---|---|
| `catalogue.toml` `[backends]` | kind (local, subscription, api), `order` to spend in, `use` (Jonathan's words), the reserve (`min_left`), where the allowance is read, whether inputs leave the machine, plan price and electricity (for `usd_equiv`) |
| `catalogue.toml` `[offers]` | cloud models: roles, family, tier (1-5), price per Mtok or measured quota per call, which recorded models stand for it in evals, whether it takes pictures or audio |
| `catalogue.toml` `[local]` | tiers of the local LLMs (the rest comes from the registry) |
| registry (`models.toml`) | local models and their VRAM; a cloud model once it has a runtime here (matched to its offer by backend and `options.model`; `options.price` wins over the catalogue's) |
| job history (`model_stats`) | a local model's mean run seconds per call |
| eval summaries (`eval_summaries`) | per role and model: better (adopted over the baseline), worse (rejected, worse on the primary metric), same, or baseline. A recorded cloud model's verdict counts for its offer, and for the same model on another backend (`family`) |
| `stratamodels.spend.per_task()` | what an API job really cost per role and model (the ledger, PR #57): replaces the tokens-times-price estimate once a model has jobs |
| `evals.cloud.USAGE` / `stratamodels.spend.summary()` | what is left: codex and opencode from their own CLIs (no model call), the API keys from their spend tracking |

A `gemini-api` model spends as its first key (`options.keys`, default the free key alone), so it ranks as the free offer; `keys = ["gemini"]` (Argon) ranks as the paid one. The paid key is never a silent fall-over: a model reaches it only when its `keys` name it (2026-11-15).

Costs stay in their own units: GPU seconds, a share of a subscription window, requests (NIM), dollars. `usd_equiv` puts all of them in dollars (electricity; the plan's price spread over its calls) only to read side by side.

## The rules

Jonathan, 2026-11-14:

| Order | Backend | Use |
|---|---|---|
| 0 | local GPU and CPU | free (one card: VRAM and the queue) |
| 1 | NVIDIA NIM, the free Gemini key, OpenCode | free but limited: as much as the limits allow |
| 2 | codex (ChatGPT Plus) | fairly sparingly: keeps 30 % in reserve |
| 3 | Gemini paid key ($10 a month, from the 1st) | fallback after the free Gemini key |
| 3 | Claude API ($100 until 2026-12-08, then monthly) | watched closely |

An option is left out when it cannot be called here, the job is `private` and the inputs would leave the machine, it takes no pictures (or audio) and the role needs them, an eval found it worse than the baseline, its tier is under the floor (by default the role's current model's tier; an eval winner passes anyway), its allowance is at or under the reserve (or one call would take it there), the paid key has less than a call costs, or it is a fallback whose primary has the same model.

- `goal=cheapest` (default): the first backend in the order; on it an eval winner, then the role's own model (an eval chose it), then the least spent.
- `goal=best`: eval verdict, then tier, then cost.
- `would_pick`: the option it would choose if every backend could be called (an offer with no live model yet, a cloud model not yet registered): the case for the next runtime.

Model choices still come from evals with the current model as baseline: routing reads their verdicts and never overrides them with a tier.

## The subscription CLIs

Codex (ChatGPT Plus, `codex-cli`) and OpenCode (free models and Go plan, `opencode-cli`) are live runtimes ([`runtimes/subscription.py`](../src/stratamodels/runtimes/subscription.py)), not only `recorded` outputs for evals. Gemini uses the AI Studio API directly (`gemini-api`), never a CLI. A model of either CLI is called like an API model, by key or through a role, with the same params (prompt or preset, system, images, schema) and the same result — except that OpenCode neither enforces the schema (the model is asked for JSON and the answer parsed) nor takes an effort setting, and only its Go windows are readable (`usage_opencode`, through OpenCode's own server): a free-model call carries no readable allowance, so it fails on the CLI's own quota answer instead of a pre-check.

```python
from strata_python.clients import models as sm

sm.run("judge-text", {"prompt": "...", "schema": {...}}, app="strata-voice", model="gpt-6.1-sol-codex")
```

| Model key | CLI slug | Tier | Draws on |
| --- | --- | --- | --- |
| `gpt-6.1-sol-codex` | `gpt-6.1-sol` | 5 | codex's 5 h and weekly windows (slow) |
| `gpt-6.1-terra-codex` | `gpt-6.1-terra` | 4 | codex's 5 h and weekly windows |
| `deepseek-v4.1-flash-free-opencode` | `opencode/deepseek-v4.1-flash-free` | 4 | OpenCode's free model (limited time, text only) |
| `nemotron-3.5-super-vl-free-opencode` | `opencode/nemotron-3.5-super-vl-free` | 3 | OpenCode's free NVIDIA trial (pictures; no personal material) |
| `glm-5.3-opencode-go` | `opencode-go/glm-5.3` | 5 | OpenCode Go's windows (rolling 5 h, weekly, monthly; 10 % reserve) |

Between them they serve `text`, `summarise`, `write`, `vision-language`, `judge-text` and `judge-vision`; DeepSeek and GLM-5.3 are text only (GLM-5.3 itself declines image input), and the free Nemotron also takes `ocr` as an eval candidate. None is any role's chosen model (an eval decides that). The roles' slugs match `catalogue.toml`'s offers, so `route` now counts them as callable here. Adding another is a `models.toml` entry: `runtime = "codex-cli"` or `"opencode-cli"`, `vram_gb = 0.0` (the CPU lane) and `options.model` = the CLI's slug (codex's `-m`; OpenCode's `provider/model`, e.g. `opencode/deepseek-v4.1-flash-free` or a Go model's `opencode-go/kimi-k3`), with `effort`, `timeout` (default 600 s), `min_left` and `parallel` (calls of one CLI at once, default 2) if the defaults do not fit; add a catalogue offer for its tier and quota.

- What the machine needs: `codex` and `opencode` on the service's PATH, signed in to the plans as the user the service runs as (`strata-models doctor` lists a missing binary; a signed-out CLI fails the call with the CLI's message). The calls are `evals.cloud`'s: the official binaries only, never their sign-in tokens routed anywhere else, and API keys removed from their environment so a call is always billed to the plan.
- Before each call the plan's allowance is read through the CLI (no model call, cached 2 minutes) and the call is refused at the backend's reserve: 30 % on codex. An unreadable allowance refuses the call too (it does not spend blind); `min_left = 0` turns the check off. OpenCode's Go windows (rolling 5 h, weekly, monthly) are read through its own server, `opencode api GET /api/experimental/usage/limits`, with no model call and no API key (`opencode stats` is local token history, not the plan). Its free models are outside Go and cost nothing, so the backend keeps `min_left = 0`; a Go model sets its own reserve (e.g. `min_left = 0.10`). The free models have their own usage limit too (not in that endpoint, seen 2026-12-03: reset in about an hour): its quota answer fails the call until it resets.
- None of the plans reports a price, so a call's `cost_usd` is 0 and it is not in the API keys' spend ledger (`api_calls`); it is a job in the job history like any other.
- One prompt per call: no multi-turn `messages` or `tools` (the `chat` role stays on the Claude API), and no audio here (transcription stays on Whisper). OpenCode runs as the `plan` agent in a temporary folder (edits denied) and the prompt tells it not to run commands or edit files; its JSON event stream gives the answer and the token usage, and a schema call spells the schema out in the prompt (it has no `--output-schema`).

## Model groups

A job can name a group instead of a model: `small`, `small-fast`, `medium` or `large` (`model` in `POST /api/jobs`, in a bulk call, or in `POST /v1/chat/completions`). Each model is tagged in `catalogue.toml` by power, by its tier (Haiku-class small: tier 3 and under; Sonnet-class medium: tier 4; Opus-class large: tier 5), and a group holds the models tagged with its name. A model can be in several groups (Jonathan, 2026-12-21): its tag is a list in `catalogue.toml` (`group = ["small", "small-fast"]`) and a comma-separated text in the Model config table and API (`small,small-fast`; the page has a checkbox for each group). `small-fast` is the quick end of `small`, with Haiku in both for now: a job that needs a quick answer names `small-fast`, and everything else keeps all of `small`. A model in `large` as well as another group is gated like a large one (`allowLarge`). A group's free models (see Free groups below) are tried first; the rest of its models are tried in `priority` order, lower first (free ones also by it between themselves): the number is in `catalogue.toml` beside the group and can be changed on the Model config page. Models with the same number share the work. Each request that names the group is one turn: the run of tied models is rotated one place further, then ordered by load (open jobs as a share of the model's own limits: `parallel`, and the windows in `limits`), so a model near a limit goes last and equal loads keep their turn. The rest of the run is the fallback if one runs out of capacity. A bulk call spreads its jobs over the turns as separate requests would; a request refused before it is queued also uses a turn. Models with no number come last, in the order the rules above give: the GPU, then the free but limited backends, codex, the paid keys.

- **Free groups.** `free`, `free-small`, `free-small-fast`, `free-medium` and `free-large` pick only offers tagged `free = true` in `catalogue.toml` (hosted models that cost nothing per call, or whose own price in `models.toml` is zero today, such as a promotional free spell, which ends the day the price starts; examples: OpenCode's free models, NVIDIA NIM, Gemini's free tier; not a plan model such as GLM-5.3 on Go). `free` takes any size, `free-<size>` one size. The free groups are for throughput (Jonathan, 2026-12-12): every free hosted model that takes what the job needs is equal, whatever its tier or priority. The order is the models with room first (open jobs below their own limit: `parallel`, and the windows in `limits`), the fastest and most reliable of them leading, then the full ones, least loaded first. Speed and reliability come from the ledger's calls of the last 6 hours (`routing.health_score`: success rate, with a prior of one success and one failure, divided by median seconds; a model with no calls yet counts as the typical speed so it gets tried), read at most every 15 s. A job for a free group fails over at once: its runtime makes one call, with no wait and retry at a 429 and no second attempt at a stall (`cloud.FAST`), and the capacity fallback sends it to the next model (with the group queue, a waiting job also moves on while its model is full). The same capability check and capacity fallback apply as for the size groups. A free model is exempt from `allowLarge` (Jonathan, 2026-12-11), and a request for the `large` group with no `allowLarge` reason is tried on the `free` group first and refused only when no free model can serve it (a call whose jobs do not all carry a reason goes free as a whole). A request naming a large model (not a group) with no reason is still refused. A new free model is one offer with `free = true` and its tier and capabilities; nothing else changes.
- **The group queue.** A group job is placed on a model when it is queued, but it does not wait for that model alone: while it is queued, if its model is full (its `parallel` calls are under way, or a window of its `limits` is used up), it moves to the first other hosted model of its group that has room, and the model it left goes to the end of its fallbacks. One free slot takes one job per pass. A job that names its model, a batched job and a model on the GPU do not move.
- The job runs on the group's first model that takes what the job needs: `images` for the picture roles, `audio` for the audio roles, `tools` when the request sends `tools`. A model's capabilities are in `catalogue.toml` (`capabilities`, and the offer's picture and audio flags); a model with none listed is not chosen for a request that needs one.
- The rest of the group is kept with the job. Any failure moves the job to the next model, with the failure kept in the job's params under `tried`: no capacity (a rate limit or 429, a 503 or 529 overload, a quota or usage limit, a budget refusal, a model that is not served or has no key, a stall) and the server's own 5xx (`groups.fault` = capacity), and also a 4xx or a validation error (fault = request), because one model's 400 can be that model's alone. The request is taken to be bad when three different models of the group refused it for a reason of the request (`groups.REQUEST_FAULTS`); capacity failures do not count towards that. The job then fails with the last error; so does the last model of the group.
- A failure that no other model can help with ends the job at once: the request names no model that takes what it needs, or a request the service refuses before any model runs (a missing field, malformed JSON). Once a model has been asked, any failure moves on as above.
- A large-class model (group `large`) takes a request only with `allowLarge="<reason>"` in the request (a job's params, or the chat endpoint's field). A request without a non-empty reason is refused at submit, and the reason is stored with the job for later validation.
- Speech to text (`transcribe`) has one local model a size: `small` Parakeet TDT 0.6B v3, `medium` Cohere Transcribe 2.0; there is no `large`. A request with no size gets the role's default, Whisper large-v3-turbo. All three take Whisper's request and answer in its shape; only Whisper gives probabilities, detects a language on its own (`detect_language_only`) or translates. No cloud model is in these groups, so audio stays on the machine.
- **A preferred model.** `model: "<group>:<model key>"` (for example `free:muse-ember-1.1-api`) is that group with that model tried first if the group still has it for this job; the rest of the group follows in its own order, so a failover works as usual. A key the group does not have (or that cannot take the job's pictures, audio or tools) is ignored. An agent uses it to stay on the model that answered its first call: the response's `strata.model` names it.
- **Models to avoid.** `model: "<group>:-<model key>"`, or several keys separated by commas (`small:-a,b`), is that group with those models tried last, in the order named. It is only a preference: when the group has no other model that takes the job and has capacity, an avoided one still runs it, and an avoided model that needs no `allowLarge` reason comes before one that does when the request gives none. A job that moves to another model while it waits keeps them last. strata-agent's second review pass uses it to get a different model from the first pass's.
- A group name that a registered model already has (a model called `small` in `models.toml`) means that model, as it always did. A group cannot take load options.
- The group's choice is made when the job is queued, from the models that are served now. The allowances are not read: a model that has run out is found by its failure, not by a look at its quota.

## Not yet

- The CLI calls are not in the spend ledger, so `per_task` has no measured quota per call for them yet: the catalogue's `quota.per_call` is still the estimate.
- Jobs are not dispatched by `route`, which recommends. Model groups above are the first dispatch: a group name is resolved when the job is queued. `auto` and app preferences still go through the registry.
- Quotas per call are measured for Gemini Flash, Argon and Sonnet on agy and pictures on both; the rest (Opus on agy, every codex text model) are guesses marked in the catalogue.
- The local options ignore how long the GPU queue is.

## Actual cost and list cost
A model's `price` in `models.toml` may be a list of dated tables (`from`). A table that is a freebie or a discount carries `promo = true`. The ledger row of a call (`api_calls`) holds `cost_usd`, what was charged now (0 while a model is free), and `list_cost_usd`, what the same usage costs at the list price: the latest started table that is not `promo`, else the first one that will start (`spend.list_price`). A model with no promo mark lists at the price it has now. The chat answer's `usage` returns both (`cost_usd`, `list_cost_usd`), a job's result likewise, and the evals have a `list_cost_usd` metric beside `cost_usd`: judge a model that is free for now by the list figure. Rows written before the column existed have `list_cost_usd` null and count as `cost_usd`. A pipeline's trace keeps `list_cost_usd` for a stage where it differs from `cost_usd`, and font-match, page-build, OCR-fix, image-kind and vectorise carry their sub-model's list cost.
