# Changelog

Newest first, grouped by day. One entry per change, in the same commit or PR as the change.

## 2027-01-02: the Token Pass models placed by what they were measured to do

- `catalogue.toml`: DeepSeek V4.1 Flash and Ergo 1.0 move to `medium` (tier 4); GLM 5.3 Flash also joins `small-fast`.
- `models.toml`: the seven declare `json-schema` (checked), so `judge-lesson` can use them.

## 2027-01-02: Vercel AI Gateway, on a Token Pass

The owner has a Vercel Token Pass ($5 a month for up to $100 of open-weight models at list price, a fifth of it per 5 hours).

- `runtimes/vercel.py`: **new** runtime `vercel-api`, key `AI_GATEWAY_API_KEY`. Every request is pinned to the pass, so it never spends paid gateway credits.
- `vercelplan.py`, `spend.py`: what is left, the 5-hour window and the reset date are read from Vercel (`/v1/credits`); a call that does not fit is refused. No budget setting.
- `models.toml`, `catalogue.toml`: DeepSeek V4.1 Flash, GLM 5.3 Flash and Ergo 1.0 in `small`; GLM 5.3, GLM 5.4, Kimi K3 and K3.1 Pro in `medium`.
- `freemodels.py`: `free-models vercel` compares what the pass covers with the registry.
- Cloud page: the pass's two meters.

## 2027-01-02: a chat answer says how long the model took

The owner asked for latency apart from queueing and tool running, for comparing models.

- `scheduler.py`, `server/app.py`: a finished chat job's result, and `strata.run_s` of `/v1/chat/completions`, carry the run time (no queue wait, no load).

## 2027-01-02: a list price for GPT-6.1 Terra

strata-agent's review draw now weighs cost, and GPT-6.1 Terra serves reviews on its own plan.

- `spend.py`: `PRICES_NOT_SERVED` gains `gpt-6.1-terra` ($1 in, $0.05 cached, $5 out a million; OpenAI standard rates as listed by price trackers, read 2027-01-02).

## 2027-01-01: a submission can be named, so asking twice queues once

For strata-agent plan item 1.7 (agent-design `spec/keel/triggers-and-runs.md` §10b): a caller that stops between the
service accepting a job and recording its id must find the same job again.

- `POST /api/jobs/bulk` takes `keys`, one name per item (1 to 200 characters, distinct). The same app and name again returns
  the job already queued, whatever became of it, and nothing is queued or checked again for it.
- `db/models.py`, `migrations/`: **new** `jobs.submit_key`, unique per app.
- `scheduler.py`, `store.py`, `server/app.py`: the lookup; `tests/unit/test_server.py`.

## 2027-01-01: the list price of usage served elsewhere

Asked (strata-agent, agent-design `spec/keel/run-spec.md` §3f): a turn served by an agent on its own plan records what it would have cost.

- `server/app.py`: **new** `POST /api/list-cost` (a model and one token count per model request; `null` when the model has no price).
- `spend.py`: **new** `PRICES_NOT_SERVED`, the list prices of models an agent serves on its plan and the gateway does not (Gemini Helium, GPT-6 Luna, GPT-6.2 Sol, GPT-6.3 Astra); prices only, never served.
- **New** `tests/unit/test_list_cost.py`.

## 2026-12-29: browser faults are logged

- Takes strata-react 3.24.6 and starts its client log in the web app's `main.tsx`, so errors and slow or failed requests reach the site's collector.

## 2026-12-28 (a model's thinking can be sent back)

Jonathan: send the model's thinking back between turns, and check every provider for it. The audit is the table in `docs/reasoning.md`.

- The chat endpoint returns the thinking behind an answer as `reasoning_state` on the assistant message (streamed too) and gives it back to the vendor
  when a client sends the message with it. Nothing changes for a client that does not. Claude, SubQ, OpenCode, OpenRouter and Groq had it dropped
  on every turn; Gemini on text answers.
- Fixed for every client: when Gemini makes several calls at once it signs only the first, and the others were sent back with
  `skip_thought_signature_validator`, which Google says makes the model worse. They now go back as they came.
- Not covered: Meta (needs its Responses API), Cloudflare, NIM and AnyAPI (they do not document taking it back).
- `runtimes/cloud.py` (`split_reasoning`, `carried`, `with_reasoning`), `claude.py`, `gemini.py`, `sse.py` (keeps the reasoning of a streamed answer),
  `opencodeapi.py`, `openrouter.py`, `subq.py`, `openaicompat.py`, `groq.py`, `llama.py`, `server/app.py`; **new** `docs/reasoning.md`,
  `tests/unit/test_reasoning_state.py`. No live call was made.

## 2026-12-27 (face worker venvs build again)

- `scripts/setup_worker_venv.sh` builds `face-age`, `face-generate` and `face-restore-ref` with Python 3.13: the
  strata-python 1.7.4 they pin needs it, so since the change below a fresh setup of those three failed. The script does not
  build over an existing venv: move the old one aside first, then run it.

## 2026-12-27 (wide-colour photos are read in sRGB)

- Photos tagged Display P3 or Adobe RGB reach the models with their colours converted: strata-python 1.7.4's reader in the
  CLIP, sensitive-picture, picture-kind and face readers and in the copy sent to a cloud model (which is now also upright).
  Stored embeddings are not recomputed. Worker venvs need `scripts/setup_worker_venv.sh` again (face-age, face-generate,
  face-restore-ref).

## 2026-12-26 (searches do not wait for the whole card)

- While a whole-card job or an exclusive lease holds the GPU, a high priority job for an embedding model of 1.5 GB or less
  runs on a CPU copy of it (`llama-server --device none`). Same weights, recorded as the same model.

## 2026-12-25 (popular models are kept ready)

- The scheduler keeps the models most often wanted loaded (`keepready.py`): ranked by the hours they were asked for in the
  last week (three times as much for high priority), halving every two days, per GB of card. They load into free room
  when no GPU job is queued, take the place of other idle models after a quiet minute, are evicted last and do not
  unload for being idle. New setting `keep_ready_gb` (8; 0 turns it off); `/api/status` lists them as `keep_ready`.
- It does not help while a whole-card job runs: nothing shares the card then.

## 2026-12-25 (errors stay where they happen)

**strata-react 3.11.2 (branch `claude/project-thread-738ib8`)**
Jonathan: apps should not die on one error.

- `web/package.json`, `package-lock.json`: strata-react 3.11.2; `AppShell` and `DataView` contain a render error to their own part and show a notice with details.

## 2026-12-24: Python 3.13 or later

- `requires-python`, `uv.lock` and the lint and type-check targets now say 3.13, the version CI and the deployments already run. The workers, which also run in model venvs on older Pythons, are still linted for 3.10, and `client/` still allows 3.10.

## 2026-12-24: one CI job per PR

- `.github/workflows/ci.yml`: one Linux job with parallel steps replaces the separate jobs a PR waited for.
- `.github/workflows/extended.yml`: other platforms and older Pythons, which nothing waits for.

## 2026-12-24

**strata-pen's new guesser trainer**
Asked: improve the drawing guessers, and keep them retrainable from here.

- `scripts/drawing_guesser_train.py` runs strata-pen's `tools/train_guesser.py` (both models) under a low-priority 6 GB lease; it needs strata-pen's matching change (jburnhams/strata-pen#11).

## 2026-12-24 (dependency age)

**Third-party releases wait 48 hours before we take them** (branch `claude/project-thread-h713dv`)
Asked: drop the ask-first rule for version updates, and hold third-party releases for 48 hours, enforced in code.

- `.github/dependabot.yml`, `AGENTS.md`, `client/pyproject.toml`, `client/uv.lock`, `pyproject.toml`, `uv.lock`, `site/.npmrc` (**new**), `web/.npmrc` (**new**): uv `exclude-newer`, npm `min-release-age` and Dependabot `cooldown` where the repo uses them, and the written rule updated to match.

## 2026-12-23

**macOS CI runs in its own workflow, so nothing waits for it**
Asked: still see real macOS failures, without waiting for runners that are slow to start.

- **new** `.github/workflows/macos.yml`: the macOS jobs, moved as they were.
- The other workflows no longer have macOS in their matrices; docs that describe CI say so.

## 2026-12-22 (`claude/project-thread-aftx63`)

**A request can ask a group for a model other than the ones it names**
Jonathan: an extended review's second pass should use a different model from the first when the group has one. A group request could only name a model to try first.
- `src/stratamodels/groups.py`: `small:-a,b` is the `small` group with `a` and `b` tried last. `prefer` is now `order` and reads both forms. It is a preference: a group with nothing else to run on still uses the avoided model.
- `src/stratamodels/scheduler.py`: single and bulk jobs order the group with it. `docs/routing.md`: "Models to avoid". `tests/unit/test_groups.py`, `tests/unit/test_chat_endpoint.py`: the parsing, the order, the last resort, bulk calls and the chat endpoint.

## 2026-12-22 (drawing guesser retraining)

**strata-pen's drawing guesser can be retrained from here, under a GPU lease**
- `scripts/drawing_guesser_train.py`: fetches Quick, Draw!, takes a 4 GB lease and runs strata-pen's own trainer, with our captured drawings if given. The model stays strata-pen's: it runs in the browser, not as a role here.

## 2026-12-22 (`clip-vit-bigg` VRAM)

**`clip-vit-bigg` declares the memory it uses, so the scheduler makes room for it**
Found by Etch's picture check: an `image-embed` job of 32 pictures on `clip-vit-bigg` ran out of CUDA memory (9.1 GB resident, 8.9 GB allocated by PyTorch) beside the loaded whisper worker (2.2 GB). The registry said 6.0 GB, so the scheduler saw room and kept whisper loaded.
- `src/stratamodels/models.toml`: `vram_gb` 6.0 to 9.5 for `clip-vit-bigg`; the scheduler now unloads what it can before the job runs.

## 2026-12-21 (`claude/picture-match-index-cache`)

**picture-match keeps a candidate's index when its model is unloaded between rungs**
Jonathan, on the first corpus-v2 run: why so slow? Profiled: a candidate's first job builds the index (about 1,350 renders and texts embedded, then the threshold fitted on 350 tune rows): 38 s of Python without any model, 45 to 70 s with CLIP. The index lived on the model handle, and an eval runs in rungs (8, 16, 32 ... items) with the model unloaded between them, so every rung paid it again for each of the 11 candidates.
- `dispatch` keeps up to 16 indexes in a module-level cache keyed by the model and the pinned configuration; a reloaded handle takes the kept index and gives it its own model for the queries. The index lets go of the model when the job ends (its embed function closes over the handle, so holding it would keep an unloaded model in memory), and one lock covers using a kept index. `tests/unit/test_picture_match_regressions.py`.

## 2026-12-21 (`claude/picture-match-real-corpus`)

**picture-match runs on Etch's real pictures: corpus v2, 325 concepts, 80 held-out unknowns, 1,135 items**
Jonathan: the first live run could not decide (the synthetic seed had 12 known tune items); build the larger corpus and rerun.
- `scripts/evals/picture_match_corpus.py` builds the caller JSONL: Etch's approved Noto pictures (small, shape-only ones) as the pool, each with a second render (the same picture mirrored and a little smaller), two other names and a one-line description written once by the `free` group, and 80 other Etch concepts held out of the pool as the adjudicated unknowns (none shares a word with a known name). Split by hash, 35 % tune: 350 tune items. `evals/picture-match/` holds `corpus-v2.json`, the dataset and the manifest; the synthetic seed (v1) stays the unit tests' fixture (`make_corpus`).
- The spec's question names the corpus. Wording is model-written and not human-checked (an other name can fit a second concept; a description can contain the name), which costs every candidate alike.
- A job no longer carries the corpus: `prepare_params` puts `corpus_ref` (path and hash) in a job, and the worker reads, checks and keeps the corpus and its tune rows once per process (`_resolve`, cached). With a real corpus every one of the 12,000 jobs would have carried 3 MB; the check also no longer compares every tune query with every holdout query (a set lookup).
- Spec: `min_effect = 0.02` is written again (regenerating the spec had dropped it). Known items carry `kind` and `hard_negative` (the taxonomy's subject group) like the seed's; the cache of a pinned corpus also keys on its manifest and dataset files.
- Tests: the bundle test builds the seed in a temp folder; the rest read v2; the scheduler workflow test runs a spread of 46 items.

## 2026-12-21 (`claude/small-fast-group`)

**A `small-fast` group with Haiku in it, and a model can be in several groups**
Jonathan: a slow small model (a review job on `small` waited 900 s for one model call) should not hold up jobs that need a quick answer, and "limiting to only allow a model in one group" is the wrong rule.
- A model's group tag is now a list: `group = ["small", "small-fast"]` in `catalogue.toml`, a comma-separated text (`small,small-fast`) in `model_config.size` (migration `9f3c5d7e1a80` widens the column to 64) and in the Model config API (which also takes a list). `routing.groups_of` / `tag_of` read and write it; a group holds every model that names it, in any position, and so do the free groups (`free-small-fast`). A model also in `large` is gated by `allowLarge`.
- New group `small-fast`: `claude-haiku-5-5` is in it and in `small` (priority 170 in both). The Model config page has a checkbox for each group instead of a select, labels `small-fast`, and counts each group (a model in two counts in both). The bundle is rebuilt.
- `GET /api/model-config` `sizes` no longer lists `""` (no group is no checkbox ticked). Docs: `docs/routing.md`.

## 2026-12-20 (`dependabot/npm_and_yarn/web/minor-and-patch-3c52b34919`)

**The web bumps hold jsdom at 31.2**
Jonathan: do the Dependabot upgrades properly. jsdom 31.3.0 breaks four integration tests (Faces and Generate): Vitest 5.1 cannot read the bytes of its `Blob`/`File` ("Vitest cannot read the bytes of a jsdom Blob"), so every upload test fails.
- `web/package.json`, `web/package-lock.json`: `jsdom` stays on `~31.2.0` while the rest of the group (lucide-react, react-router, strata-react 2.7, vite 8.4.4, msw, @types/react) moves. All 155 web tests and the typecheck pass. Move jsdom on once Vitest reads its blobs.
- `src/stratamodels/server/static/`: the web app rebuilt (`npm run build`) so the served bundle carries strata-react 2.7 and the other bumps.

## 2026-12-19 (`claude/faces-rotation-detect`)
- Faces: pictures lying on their side are found and turned. After a picture is indexed, when every landmarked face in it lies the same quarter turn off upright by its eye line, the picture is looked at four ways (turned 0-3 quarter turns) by `image-embed` (CLIP ViT-B/32) and a small head (`faces/orientation.py`, fitted on pictures turned by known amounts, shipped as `orientation.npz`); a clear answer is stored as an automatic rotation (never over a person's), an unclear one marks the picture checked. `POST /api/faces/rotation/check` runs the same over the unchecked candidates in pages (`dry_run` by default; `image_ids` to look at chosen pictures; `recheck`). `STRATA_FACES_AUTO_ROTATE=0` turns the check at index time off. Face-only turns (a person lying down in an upright picture) are not detected yet.

## 2026-12-19 (`claude/faces-rotation`)
- Faces: a picture or a face can be turned upright. New columns `face_images.rotation` / `rotation_source` and `faces.rotation` (quarter turns clockwise on top of the EXIF turn; a face's own turn wins, else its picture's), `PUT /api/faces/images/{id}/rotation` and `PUT /api/faces/{id}/rotation`. The kept-copy preview (`/picture`) and every face crop are served turned upright; the stored boxes stay in the un-turned picture. The photo view has Turn left / Turn right and moves its boxes with the turn; best-picture picks carry the stored `rotate`. Detecting which pictures need it follows in a later change.

## 2026-12-19 (`claude/montage-dates-weight`)
- Best pictures: a picture whose date disagrees with the face (or has none) is no longer left out: it counts at the date its estimated age gives (birth date needed) and is scored as less reliably dated. Even date coverage now outweighs the pictures' own scores, and the shortlist keeps the best of every stretch of the range, so a sparse early period (childhood scans) is covered instead of jumping from one year to the next decade. Each pick says `rotate` (quarter turns to upright from the eye line) and the web preview turns it.

## 2026-12-19 (`claude/step-pictures`)

**A step of an eval output can show a picture**
A pipeline step may carry an `image` (a path the images route serves), and the Outputs tab shows it under the step's text (the Judge tab hides pipelines by design, so a judge stays blind). The `diagram-arms-blind` loader adds the picture an arm started from as the last step of its pipeline, so a layout, parts or gold start can be seen with the text that made it.

## 2026-12-18 (`claude/blind-parts-gold`)

**The parts and gold-start experiments are candidates of `diagram-arms-blind`**
Five more arms of the agent, each with its starting picture as a candidate of its own: elements drawn one by one by SVGThinker (`parts-svgthinker`), by the agent (`parts-agent`) or from the full specification as an upper bound (`parts-full`), and the agent started from a simple description of the finished picture drawn once by Haiku (`gold-haiku`) or SVGThinker (`gold-svgthinker`). The planner and components steps show in the Outputs tab, and each is judged against the plain agent. The note of `agent-gold-layout` now says it is the description-in-the-brief variant, not the gold start.

## 2026-12-17 (`claude/blind-pairs`)

**The Judge tab of `diagram-arms-blind` offers the real contrasts, not one pair for ever**
Sampled 80 times, `/pair` returned the same pair (SVGThinker's own drawing against the agent) every time: it shows the most different unjudged pair first, and that pair is always the most different, so it was the only one offered until all 30 of its briefs were judged. The calibration pair (a specialist alone against the agent) and the start-against-result pair are dropped from `pairs`, and the spec's question is narrowed to the contrasts that are judged; the specialists' and the starts' own drawings are compared on fidelity and looked at in the Outputs tab.

## 2026-12-17 (`claude/blind-arm-groups`)

**The layout experiments are candidates of `diagram-arms-blind`, with their prompts and their intermediate pictures**
Jonathan: add the layout runs to the evals so the layout prompts, the intermediate results and the final ones can be seen. Eight candidates join the eight that had drawings: the plain Haiku-author agent (`agent-haiku`, the baseline of the new group), the agent from a layout sketch, from SVGThinker's drawing of the layout words, from SVGThinker's drawing of the whole brief (same author), with an overview written with the spec, and with a layout written backwards from the agent's own finished drawings (`agent-gold-layout`, the best a layout could give); and the two intermediate pictures, `start-layout-sketch` and `start-layout-svgthinker`, as candidates of their own. Each final drawing carries the steps before the author's first turn as its `pipeline` (what the planner was sent and answered, the words a specialist drew from, the overview and what wrote it), shown in the Outputs tab. `scripts/evals/diagram_arms_blind.py` takes several `--export` folders. The judge pairs name each way of giving a plan against the plain Haiku agent, and the sketch against what the agent made of it.

**The recorded diagram arms can be run: each has a size group**
`eval run diagram-arms-blind` was refused ("diagram-arm-agent has no size group"): a request to any model needs one, even a recorded one that runs nothing. `src/stratamodels/catalogue.toml` tags the recorded `diagram-arm-*` models `small`, and `routing.model_tags` now returns those tags for recorded models (it skipped them, so `modelconfig.seed` wrote no row and the eval was still refused through the service). The InternSVG starter candidate is dropped: its model never loaded, so it has no drawing for any brief and could not be judged.

**The Judge tab of `diagram-arms-blind` offers the agent against the agent started from a specialist**
The tab shows the most different pair first, and that was always a specialist alone against the agent, so the agent+specialist pairs were never offered. `evals/specs/diagram-arms-blind.toml` names the pairs the eval asks about (the agent against each starter, the two starters against each other, one specialist alone as calibration).

## 2026-12-17

**Context sizes for the models in use most**
Jonathan: back-populate `context_tokens` for the other models we use most, as the smallest of the limit for the price band, the model's window and a sensible size for its tier. The field is where an agent compacts or routes before a history fills (`strata-agent` review context limits), so it is a working size, not the window.
- `src/stratamodels/models.toml`: Haiku 5.5 (both) 100k (it bills five times above 100k); Muse Ember 1.1 (both), Flint 1.1 and Iceman 200k (small tier, windows 1M / 262k / 262k); Sonnet 5.5, Gemini 3.8 Flash, Gemini 4 Hydrogen, GLM 5.3 (both), Beam, Kimi K3 and K3.1 Pro 400k (mid tier, windows 1M, one price at any length); Opus 5.5 600k (top tier); SubQ Savant 1.4 keeps its 4M (a test pins it; its own retrieval score falls from 98% at 128k to 93% at 4M, so a lower working size is worth a decision). Models whose window was not confirmed (GLM 5.4, GLM 5.3 Flash, the flash-lite and Gemma families, Cloudflare, Groq, OpenRouter and Nemotron models) are left unset.

**Best pictures: start and end are optional, and estimated ages can reach further back**
Jonathan: leave the dates out for everything there is. `montage-set` without `start` and `end` uses the earliest and latest dates available. With `start` left out (or `use_ages: true`), a picture whose date is missing or disagrees with the face (a scan of a childhood photo carries its scan date) counts at the date its estimated age gives from the person's birth date, when that is earlier than the earliest dated picture, so the range grows to take it in; such picks say `dated_by: "age"` and the answer counts them (`redated`). The web form's From and To are optional.
- `src/stratamodels/faces/montage.py`, `faces/api.py`, `web/src/components/PersonPage.tsx`, `web/src/faces.ts`, tests in `tests/unit/test_faces_montage.py`, `tests/unit/test_faces_api.py`, `web/tests/integration/Faces.test.tsx`, rebuilt bundle.

**Faces: "Best pictures over time" on a person's page**
Jonathan: a screen for the best-N route. Under a person's faces (three or more confirmed): how many, from, to (a year, month or day), and Pick shows the chosen pictures in date order with their dates and ages, how many days were candidates and what was left out (no date, generated, date disagrees with the face); a person whose consent forbids montages is told so. Weights were checked by eye on real people (twelve picks over twelve years: frontal, large, evenly aged) and left as they are.
- `web/src/components/PersonPage.tsx` (`BestPictures`), `web/src/faces.ts`, `web/tests/utils/faces.ts`, `web/tests/integration/Faces.test.tsx`, rebuilt bundle.


## 2026-12-16 (`claude/glm-list-price`)

**GLM 5.3 on the OpenCode Go plan is listed at Z.ai's price**
Jonathan: GLM showed no cost, so it cannot be compared with models that are charged. A plan model is charged nothing and has no price table (a zero price today would also make it a free model, `routing.zero_priced`), so it had no list price either.
- `src/stratamodels/runtimes/opencodeapi.py`: `options.list_price` (a price table) is what `list_cost_usd` and the chat answer's `usage.list_cost_usd` price a call at; the charge stays 0 and the model stays out of the free groups. `src/stratamodels/models.toml`: `glm-5.3-opencode-go-api` gets $1.40 in, $4.40 out and $0.26 cached per million tokens (Z.ai's price; OpenRouter lists the same). `tests/unit/test_opencode_api.py`.
- The other plan models are listed too (`options.list_price`, from secondary sources on 2026-12-16, to be confirmed against the vendors): `glm-5.4` $1.40/$4.40/$0.26, `glm-5.3-flash` $0.15/$0.50/$0.03, `kimi-k3` $3/$15/$0.30, `kimi-k3.1-pro` $2/$10/$0.20 per million tokens (input/output/cached), and the free `muse-ember-1.1-free` and `subq-savant-1.4-free` at their base models' prices. Not listed: `iceman-contributor-free` and `beam-contributor` (no public price found).

## 2026-12-16

**Faces: LVFace recognisers and a harder recognition eval spec**
Jonathan wanted newer models in the recognition eval. LVFace (ICCV 2025, MIT code and weights) ships ONNX nets taking the same aligned 112x112 input as InsightFace's, so the existing `onnx` engine runs them: models `lvface-b-recognition` and `lvface-l-recognition` (role `face-embed`, group small; `setup_worker_venv.sh face-judge` fetches the weights into `lvface/`). Both are candidates in `face-recognition`, and a new spec `face-recognition-hard` asks the same of a harder set (only person-confirmed, smaller faces; see the dataset builder's `--human-only`, `--decided-in`, `--max-iod`).
- `src/stratamodels/models.toml`, `catalogue.toml`, `scripts/setup_worker_venv.sh`, `evals/specs/face-recognition.toml`, `evals/specs/face-recognition-hard.toml`.

**Web bundle rebuilt for the faces screens**
The built bundle in `src/stratamodels/server/static` now includes Check these, Who is this? and Often in pictures with (deployed 2026-12-16).

**Faces: "Often in pictures with" on a person's page (`GET /api/identities/{id}/together`)**
Jonathan: pictures and timeline views. The timeline already exists (a person's faces group by decade or age band), so this adds the missing co-appearance: the people confirmed in the same pictures, most shared first, as "7 of 12" (shared pictures of the person's own), each linking to their page. Read-only.
- `FaceStore.together`, `src/stratamodels/faces/api.py`, `web/src/components/PersonPage.tsx` (`Together`), `web/src/faces.ts`, tests in `tests/unit/test_faces_store.py`, `tests/unit/test_faces_api.py` and `web/tests/integration/Faces.test.tsx`.

**Faces: faces say who decided them (`decided_by`, `decided_app`); the recognition eval builder can make a harder set**
Jonathan's follow-up on the recognition eval: its confirmed faces were mostly proposed by the baseline model, and large easy faces dominate. Every face row now carries `decided_by` (the label of its current decision: `human` for a person's confirmation, `hint` and `embed` for the store's own proposals, `auto` or `import` or another app's own label when they set one) and `decided_app` (the app that made it). The label is free text, not a closed list, and the default for a caller that sends none is `human`, so `scripts/evals/face_recognition_dataset.py` takes `--human-only` (label `human`), `--decided-in app,app` (narrow to the apps whose clicks you trust) and `--max-iod`, to build a set of person-confirmed, smaller faces for the same `face-recognition` spec.
- `face_row` in `src/stratamodels/faces/store.py`, `scripts/evals/face_recognition_dataset.py`, `web/src/faces.ts`, tests in `tests/unit/test_faces_store.py` and `tests/unit/test_face_embed_worker.py`.

**Faces: "Who is this?" (`POST /api/faces/identify`) and a tab for it**
Jonathan: any picture should be nameable, not only those an app indexed. The call finds each face in a picture (JSON `path` on the server, or the picture as the request body) and answers the confirmed people it looks like (`votes` of its 15 nearest confirmed faces closer than 0.5, `best` and `mean` distance); no one close enough means an unknown face. Read-only, nothing is stored. The Faces page has a "Who is this?" tab: choose a picture, see the faces boxed and named.
- `FaceStore.identify`, `src/stratamodels/faces/api.py`, `web/src/components/WhoIsThis.tsx`, `web/src/faces.ts`, tests in `tests/unit/test_faces_api.py` and `web/tests/integration/Faces.test.tsx`.

**Faces: change feed (`GET /api/faces/changes?since=`)**
Jonathan: apps should be able to follow the face store instead of re-reading it. The call answers the decisions made after `since` (an earlier answer's `next`, 0 to start), oldest first: face, the picture's app and ref, person, status, who decided and when, and whether its batch was undone. `app`, `status` and `limit` narrow it; `undone_since` also lists batches undone since then, since an undo adds no new row.
- `FaceStore.changes`, `src/stratamodels/faces/api.py`, test in `tests/unit/test_faces_api.py`.

**Faces: "Check for faces that are not them" on a person's page** (and `check` answers only the doubtful ones)
Jonathan: wrong confirmations should be easy to find. Under a person's faces (three or more confirmed), a button opens "Check these": the faces from `GET /api/identities/{id}/check`, each marked "Looks like <name>" or "Far from <name>'s other faces"; choosing some and pressing "Not <name>" records a rejection (an Undo window first, as everywhere on these screens). `GET /api/identities/{id}/check` now answers only faces at least `min_distance` (0.6) from the person's centre or nearer someone else, with `doubtful` counting them all (before it answered every face, ranked): on the live store 0 to 160 of a person's faces, none for the two cleanest people. Built from strata-react's `SelectableGrid`, `BulkBar` and `UndoBar`, no new component. The built bundle in `server/static` is rebuilt at deploy.
- `web/src/faces.ts` (`Doubtful`, `facesApi.check`), `web/src/components/PersonPage.tsx` (`Check`), `web/tests/utils/faces.ts`, `web/tests/integration/Faces.test.tsx`.

**`POST /api/identities/{id}/montage-set`: the best N pictures of a person over a date range, for a montage of aligned faces**
Jonathan: per person, give N, a start and an end date and get the best N pictures across the range, for a montage video of aligned, similar-looking faces with the most resolution and picture around them. The choosing is `strata_python.montage` (strata-python #272: face and set scores, the age-model date check, annealing with `search.anneal_subset`); this is the store's side. Candidates are the person's confirmed faces (generated and derivative pictures excluded, `consent.allow_compose` false refused), pictures whose date the stored age-model estimates disagree with are dropped and listed, one candidate a day, the 300 best get their cached crop read for brightness and colour balance, and the picks come back in time order with where each goes in the frame (scale, turn, offset, how much of the frame the picture fills) and its pixels (the original when readable, else the kept copy).
- `src/stratamodels/faces/montage.py` **new**, `faces/api.py`, `docs/database.md`, `pyproject.toml` and `uv.lock` (strata-python `>=1.0.10,<2`: the montage module and `faces.check` ship in 1.0.10; 1.0 changes only the order of `Story` fields, nothing here uses it), `tests/unit/test_faces_montage.py` **new**, `tests/unit/test_faces_api.py`.
- Review fixes: an end year includes fractions of its last second; the shortlist is never smaller than `n`; pictures with neither a readable original nor a kept copy are left out; each pick's `source.medium_scale` says how far the kept copy is scaled against the original the alignment is in.
- Not yet: the weights are first guesses (strata-python), to be tuned on real people; the web screen; pose is read as (pitch, yaw) from the stored pose.

**Leaderboard page: every model side by side, sortable on usage, cost, speed, reliability and eval results**
Jonathan asked for one table to compare the models by usage, cost, speed and anything else useful. It reads what the service already keeps; nothing new is recorded.
- `GET /api/leaderboard?days=30` (`leaderboard.py`): one row per registry model: where it runs (local, cloud API, subscription), free or paid, tier, size group (the Model config table wins over the catalogue), priority, capabilities, VRAM, price per million tokens, calls, failures and error rate, median call, seconds per 1k tokens, tokens out, spend and per call (cloud, from the API ledger), GPU time (local, from the job table), and the evals' verdicts (better, worse, same, baseline counts and their net). `Store.job_usage` and `Store.api_usage` are the two new reads.
- Web page `#/leaderboard` ("Leaderboard" in the nav): any column sorts, and period, where, cost, group, used-only and a search word filter; sort and filters are in the URL, so a view is a link.

**Role `face-embed` and eval `face-recognition`: which recogniser tells the store's people apart**
Jonathan: the only face eval so far (`faces-bh`) compared detector settings on 30 children; recognition models were never compared, though the store holds thousands of confirmed faces. Candidates are the `faces` role's buffalo_l recogniser, antelopev2's larger glintr100 and AdaFace IR-101 (already in the registry as the judge); newer models are added as candidates once their weights are fetched. Not run yet: it needs the service restarted onto this code, and the dataset registered from the live store.
- `workers/face_embed.py` **new**: one worker, engines `onnx` (InsightFace recognition networks) and `adaface` (through `face_judge.py`); a face is `{path, box?, kps?}`, answered as `{faces: [{bbox, embedding, norm?}]}` so the existing verification metrics read it. `models.toml` role `face-embed` and three models, `catalogue.toml` groups, `scripts/setup_worker_venv.sh` adds onnxruntime-gpu to the `face-judge` venv.
- `evals/specs/face-recognition.toml` **new**; `scripts/evals/face_recognition_dataset.py` **new** (private dataset of confirmed faces, one per person per day, capped per person, anonymous labels); metric `tar_at_far01` (same-person pairs accepted at 0.1 % false accepts) beside `tar_at_far1` and `verification_auc`.
- The verification metrics' threshold is now the empirical one (at most `far` of different-person pairs pass, the highest when none may) instead of an interpolated quantile, which on a small set let more through than asked; `tar_at_far1` of earlier runs can differ in the last digits.
- `tests/unit/test_face_embed_worker.py` **new**, `tests/unit/test_eval_metrics.py`.

**`GET /api/identities/{id}/check`: confirmed faces that look doubtful**
Jonathan: a wrong confirmation is only ever found by luck. The call lists a person's confirmed faces that sit far from the centre of their densest bunch, or nearer another person's centre, most doubtful first (`distance`, `margin`, `closer_to`); it changes nothing, a person rejects a face in the usual way. The web "Check these" queue on the person page follows in its own change.
- `faces/store.py` (`FaceStore.check`), `faces/api.py`, `docs/database.md`, `tests/unit/test_faces_store.py`, `tests/unit/test_faces_api.py`.

**`eval run` races candidates by default: clear losers are dropped early**
Jonathan: for evals, do not run every combination on every item; drop the losers quickly and converge on the winner.
- `evals.core.race` (and `racing`, `rung_sizes`, `race_order`, `standing`, `losers`): items come in a fixed pseudo-random order (`--seed`), in rungs that double (8, 16, 32, ... all); each rung runs only the candidates still in; after it a candidate whose 95 % interval on the primary metric lies wholly behind the leader's is dropped. The baseline is never dropped; cached outputs are reused, so a rerun or a longer run only adds items. A dropped candidate keeps the outputs it had, and the report compares it with the baseline on those items, as it does any sample.
- Default for a spec with four or more candidates and a measured primary metric. Not for a judged primary (people judge after the run), nor with `--candidate`; `eval run --exhaustive` runs everything as before.
- The Run button on the experiment page races the same way (`exhaustive` and `seed` query parameters). Annealing over combinations of factors is strata-agent's `diagram-search` (author, judge and scorer models).

**Eval `diagram-arms-blind`: judge specialists, the agent and the agent started from a specialist side by side, with the spec shown**
Jonathan wants to judge blind, in pairs, the drawings strata-agent's diagram task made: a specialist text-to-SVG model alone, the author agent alone, and the agent started from a specialist's drawing, for each specialist.
- `evals/specs/diagram-arms-blind.toml`: nine recorded candidates (`agent`, `agent-from-{svgthinker,omnisvg,internsvg}-…`, `specialist-{svgthinker,introsvg,svgen-coder,internsvg,omnisvg}-…`), baseline `agent`, primary metric judged; models `diagram-arm-*` in models.toml (runtime `recorded`, keyed by the brief's title).
- `scripts/evals/diagram_arms_blind.py`: builds the dataset from strata-agent's `diagram-export` folder (SVG, PNG and a manifest per arm): `input.prompt` is the brief's title and `input.context` its whole spec as text (what to draw, labels, arrangement, requirements, what a judge looks for), which the Judge tab shows beside the pictures; and one recorded file per arm.
- Metric `diagram_fidelity` (strata-agent's strict vision score of the drawing, 0 to 1).

## 2026-12-15 (pronouns)

**The pronoun is a plain string in the schema**
Claude's structured-output check refused the schema: an enum with null beside a `["string","null"]` type ("Enum value 'he' does not match declared type"). `presets/story-structure-v2.schema.json`: no enum on `pronoun`; `structure_checks` still holds it to he, she or they.

**`describe-story` reads a character's pronoun and species**
Jonathan: strata-python entities carry `pronoun` and `species`, but the prompt did not ask for them, so rounds like "How is she now?" fell back to the name.
- `presets/story-structure-v2.md` and `.schema.json`: a character gets `pronoun` (he, she or they) and `species` (one lower-case word); null for an object or a place. Same preset name.
- `stories.py`: `structure_checks` accepts a pronoun or species only on a character, the pronoun one of he, she, they.
- `tests/unit/test_stories.py`: the checks, the preset and the schema.

## 2026-12-15

- **Lesson judge preset v2 (`claude/lesson-judge-v2`)**: Jonathan, after the free-model lessons: wrong answers must not be arguable, a right answer must not be arguable, and silly is fine only when not all are silly.
  - `runtimes/presets/lesson-judge-v2.md`, `.schema.json` (**new**): each wrong version also gets `arguable`, `silly` and `note`; a contrast that is arguable fails the verdict, and a claim whose wrong versions are all silly is a problem. v1 stays so old readings replay.
  - `models.toml`: the role names v2; `tests/unit/test_lesson_judge.py`: the v2 schema.
- **Roles matched to models by capability (`claude/role-matching`)**: Jonathan, after a free model could not judge lessons and a stale row stopped the seed. Design in `docs/role-matching.md` (PR 350); this is the first slice.
  - `registry.py`: `Model.capabilities`; `Role.needs`, `min_context`, `pinned`; `Registry` derives each model's roles from its list, the roles it matches and the roles pinned to it; a role the first pick cannot serve raises from a file and is left out (named in `problems`) from the tables; `seed` returns `problems` and refuses only when the seed newly breaks a role edited here; an API edit is refused only for problems it newly causes; `problems` is in `GET /api/registry`; `PUT /api/roles/{key}` takes `needs`, `min_context`, `pinned`; `PUT /api/models/{key}` takes `capabilities`; `resolve` names the missing capability.
  - `db/models.py`, `migrations/20261215_7d1a3b5c9e68_role_matching.py` (**new**): `models.capabilities`, `roles.needs`, `roles.min_context`, `roles.pinned`.
  - `models.toml`: `judge-lesson` needs `json-schema`; its name removed from the 22 model lists, which carry `capabilities = ["json-schema"]`.
  - `tests/unit/test_registry.py`: matched, floor, pinned, tables and a stale role.
- **Design proposal: roles match models by capability (`docs/role-matching.md`, new)**: Jonathan, after a free model could not judge lessons and a stale row stopped the seed: models carry capabilities and a role says what it needs (or pins one model), instead of two hand-kept lists. Docs only, nothing built.

- **Role `svg-draw` (runtime `svg-draw`, `runtimes/svgdraw.py`)**: a description in words in, a checked SVG out (`valid`, `complete`, `problems`, `shapes`, tokens, seconds): the reply of a text-to-SVG model with its thinking and fences removed, a cut-off drawing closed in the right order, the namespace and viewBox added, and active or external content (script, event handlers, javascript: and outside links, foreignObject, DOCTYPE, embedded rasters) refused. Models, all llama.cpp Q4 GGUF on the card and each with its own instruction wording: `svgdraw-svgthinker-7b`, `svgdraw-introsvg-7b`, `svgdraw-svgen-coder-7b`. Role default is a placeholder until an eval picks. Used by strata-agent's `specialist_part` tool.
- **More specialist SVG models** (same day, after the first three): `svgdraw-internsvg-8b` (InternVL3 base, Q4_K_M, through the same `svg-draw` runtime; the SArena wording), `svgdraw-omnisvg-4b` (OmniSVG 1.1, which writes the drawing as coordinate and colour tokens, so it runs in the authors' code as a venv-worker, `workers/svgdraw_omnisvg.py`, venv `svgvlm` with their repo at a fixed commit; it loads in system memory first and then moves across, because their load needs ~1 GB more than a 12 GB card has free; text or image in), and, for role `vectorise`: `vectorise-unlimitedsvg` (Baidu, MIT; its 2048 px view needs a 6 GB allocation, so `side = 1024` here; remote code wants transformers 4.46.3, venv `unlimitedsvg`) and `vectorise-refinesvg-7b` (Qwen2.5-VL-7B in 4 bit that draws, looks at a render beside the target and a heat map of the difference, and corrects; a `draft_svg` param makes it correct someone else's drawing, so another model's or an agent's drawing can be its starting point). Tried and not added: StarVector-8B (4-bit load fails on a meta-tensor error inside its remote code; its StarCoder2 backbone is also hard-wired to flash attention).
- **Evals for the specialist SVG models** (Jonathan: these are standard runs, so they go through the eval system and its persistence): spec `svg-draw-briefs` (five text-to-SVG candidates, baseline SVGThinker, blind judged with a vision model judge beside; metrics `svg_valid`, `svg_complete`, `svg_shapes`) on dataset `svg-draw-briefs` (`scripts/evals/svg_draw_briefs.py`: the words of strata-agent's diagram briefs, no labels), and Unlimited-SVG and RefineSVG (with and without its correction round) added to `vectorise-plates`. The `svg-draw` runtime and the OmniSVG worker now keep each valid drawing in the data folder by content with a PNG of it (`out`, `path`, as `vectorise` does), which is what the Judge tab and the model judges look at.
**The judge-lesson role (`claude/judge-lesson-role`)**
Asked for: a judge for the lessons strata-agent writes from the curriculum, able to check each claim against the programme's passages. A role beside the story roles, no new code path.
- `src/stratamodels/models.toml`: role `judge-lesson` (Sonnet 5.5 first pick, unmeasured), added to every model that serves `judge-story`; `catalogue.toml`: its token estimate and the same role lists.
- `src/stratamodels/runtimes/presets/lesson-judge-v1.md` and `.schema.json` (**new**): the preset, context `{spec, lesson}`; claims `supported|unchecked|contradicted`, wrong versions `really_wrong`, examples, `teaches_skill`, verdict.
- `tests/unit/test_lesson_judge.py` (**new**): preset takes the context and carries the schema the gate reads; the role resolves to a model that serves it.
- `docs/stories.md`: a judge-lesson section. Review fixes: the schema is closed (`additionalProperties: false`) with every field required, and `ok` on an example means one thing everywhere (preset, docs, role description).

**`describe-story` asks for `fix` and `change` links**
Jonathan, after strata-python gained the two relation kinds: the reading prompt only knew cause, feeling, position and contains, so no story carried the links the new rounds read.
- `presets/story-structure-v2.md` and `.schema.json`: relation kinds gain `fix` (a problem event, then a later event that mends it) and `change` (a thing, the event that changes it, detail `before>after` with two different story words). Same preset name, so callers need no change.
- `stories.py`: `structure_checks` checks both kinds as strata-python does (`_change_words`); `structure_supports` unchanged.
- `tests/unit/test_stories.py`: a fix/change test.

## 2026-12-14

**A model's context size in the catalogue (`context_tokens`)**
Jonathan, after asking whether compaction is needed: the catalogue held no context size per model, so an agent could not tell when its history would fill a small model. Models gain `context_tokens` (models.toml, `PUT /api/models/{key}`, the model's JSON as `context_tokens`; migration `models.context_tokens`): the entry's own, else the `ctx` a llama model is loaded with, else null. Set for Savant (4,000,000); the others stay unknown until their vendors' figures are read, not guessed. It is not part of the settings hash, so no cached result is made again.
- `registry.py`: `Model.context_tokens` and `Model.context`; `db/models.py`, `server/app.py`, `migrations/20261214_6c8e0f2a4b57_models_context_tokens.py`.

## 2026-12-13

**A NUL character in a job's params no longer stops the queue**
Jonathan, from a review that "did not finish in 900 s": nothing ran from 07:49 to 09:00 UTC (159 jobs queued, no model called). Job 698283 (a strata-agent review whose tool read a PDF) had a NUL in its prompt; Postgres cannot read `\\u0000` as JSON, so the queue query that takes the scheduler's keys out of every queued job failed on each tick (shown only as "worker error" events) and the dispatcher picked nothing.
- `store.py`: `clean` strips NULs from a job's params on submit (`add`, `add_many`); `repair_nul` cleans the jobs that already hold one (found by the text of their params, changed as Python values), and `_light_rows` runs it and reads again when the database refuses a light read, so an old job heals the queue instead of stopping it. `tests/unit/test_store.py`.
**describe-story writes every cause pair and every position**
Jonathan chose "Tune the prompt": readings of the six new stories carried one cause relation where the text had two "so" pairs, so no story could build Cause and effect.
- `runtimes/presets/story-structure-v2.md` (same preset name, so strata-python's caller needs no change): every because/so pair becomes an event for the cause and one for the effect and its own cause relation; one position relation for every sentence that says where a thing is; contains for every named container. Review (CodeRabbit): only a causal "so" counts (not "so happy"); a cause and its effect may share one sentence, so `structure_checks` accepts the same sentence as well as a later one; a position without a preposition takes the place word itself as its detail. Tested on the isolated service: six of six new stories gave two cause relations and could build the cause round; nothing in the older 13 got worse in what it supports (hen-seed, goldilocks, rain-inside, ticket-two, red-hood-basket, jack-sneeze compared).

**The free order scores speed per token, not per call**
Jonathan: "take token count into consideration for the timings, so we don't penalise a model that gets larger requests". Over a day of the ledger a cloud call's seconds follow its output tokens (correlation 0.6 to 0.98 per model; input costs about 1/50 of an output token), and the models differ 10 to 50 times in request size (Ember 5k input, Mistral 50k).
- `routing.py` (`call_weight`, `typical_weight`, `speed_s`, `health_score`, `free_order`), `store.py` (`call_health` returns `s_per_kw` and `median_weight`), `tests/unit/test_store.py`, `test_groups.py`. A model with no token data is scored on its median seconds as before.
**A free group never spends on a paid key**
Jonathan: "what was calling gemini?" The Gemini models are in the `free` group through their free key, but their `keys` also name the paid one, and a free-key 429 on the group's last model, or a spent free day, fell to it: $6.13 on the paid key in a day of review replays (strata-agent, 989 calls on the paid key since 12-07).
- `runtimes/cloud.py` (`FREE_ONLY`), `scheduler.py` (set for every call of a free-group job, the last model too), `runtimes/gemini.py` (the paid key leaves the queue), `tests/unit/test_cloud_runtimes.py`. A call to the model by name still uses the paid key as before.

**A chat history that repeats a tool call id is made unique before it is sent**
Jonathan, from the free-group monitor during the full replay (10 min: 426 of 1,264 calls failed): 46 Muse Ember and 50 Ember-through-OpenCode calls were refused with `400 Duplicate tool response for tool_call_id='call_0'`. Gemini gives no call ids, so its calls are named by position and a long review repeats `call_0`; the other providers refuse that history once a run fails over from Gemini to them.
- `runtimes/cloud.py` (`unique_tool_ids`, applied in `parse`), `tests/unit/test_cloud_ids.py`. A repeated id becomes `<id>-<n>` on its assistant turn and on the tool results that follow it.

## 2026-12-12

**Free groups hold only named OpenRouter models: the `openrouter/free` router is out**
Jonathan: replace the OpenRouter models in the free group with explicitly named free ones, and take out any that need prompts shared into public datasets (training on them is fine). The router picked a random free model per call, so the model that saw a prompt could not be chosen or checked against the data policy in advance (the ledger did record the one that answered).
- `src/stratamodels/catalogue.toml`, `models.toml`: the `openrouter-free` offer and `openrouter-free-api` model are gone; the named Gemma 4 31B, Gemma 4 26B-A4B and Flint v1.1 stay. A named model whose only endpoint OpenRouter refuses under the data policy (404 "Filter by Data Policy") is taken out, as the two Nemotron ones were in #334.
- `catalogue.toml`: the OpenRouter backend note now describes named models and the data-policy 404 caveat.
- `tests/unit/test_openrouter.py`: the router-registered test is now a test that only named models are registered, in both the registry and the catalogue.

**Optional date of death on people (`death_date`, `death_precision`, `death_source`)**
Added symmetric optional date-of-death profile fields alongside `birth_*` on face identities (validated in `strata-python>=0.7.18,<0.8`, rejecting a death date strictly before birth date), displayed in the People table (`Died` column) and editable in both the People quick date editor and the Person details disclosure.
- `pyproject.toml`, `uv.lock` (`strata-python>=0.7.18,<0.8`), `docs/database.md`, `web/src/faces.ts` (`readDeath`, `readDateSource`, `datedFields`), `web/src/components/PersonPage.tsx`, `web/src/components/FacesPage.tsx`, `tests/unit/test_faces_store.py`, `tests/unit/test_faces_api.py`, `tests/unit/test_stories.py`, `web/tests/integration/Faces.test.tsx`.

**Free SubQ Savant on OpenCode: tool history is sent as text, because the gateway refuses tool results**
Jonathan, from the free-group monitor: 402 of 448 calls to it failed in 24 h with `400 validation_error input/N/output`. Probed live: the gateway turns the chat into Responses-API items and rejects any non-empty `role: tool` message (an empty one passes), whatever its shape; a conversation with the same history as plain text answers.
- `runtimes/opencodeapi.py` (`flattened`, option `flatten_tools`), `models.toml` (set on the free Savant), `tests/unit/test_opencode_api.py`.

**Free group: a model that has just failed every call goes last, and 401/403/404 are no fault of the request**
Jonathan, from the free-group monitor at 24 replay workers (12 min: 1,341 calls, 760 failed): Gemini (monthly spending cap), NIM Nemotron 3 Ultra (429), Beam (429) and OpenRouter (data policy 404) were each given about 70-170 calls that all failed, because a model with no limit counts as having room and the 6-hour health score moves too slowly. Now `call_health` also counts the last 3 minutes, and a model whose latest 3 or more calls (in that window) all failed with no answer since (`routing.broken`, `recent_streak`) is tried after every other model; it is probed again once the window passes without a call. A 401, 404 or 410 (a refused key, a model or endpoint the provider does not have, the account's data policy; matched as a status) now counts as no capacity rather than a request fault, so these cannot add up to the three refusals that end a job.
- `src/stratamodels/store.py` (`call_health(recent_since)`), `routing.py` (`broken`, `free_order`), `server/app.py` (`HEALTH_RECENT_S`), `groups.py` (`GONE`); `tests/unit/test_groups.py`, `test_store.py`.
**A `describe-story` role: a story's structure as data, in strata-python's Story shape**
Jonathan: the stories themselves are just data, so build out the rest of the story work. The project thread asked for the reading in the shape of `strata_python.stories.model` so that `rounds.py` derives items from it with no translation.
- `runtimes/presets/story-structure-v2.md` + `.schema.json` (v1 removed): entities, events, facts, quantities, relations (cause, feeling, position, contains) and seeds, with the model's own field names and kinds; the program passes the sentences as `{"id": "s1", "text": ...}` (`stories.structure_sentences`) and the reading refers to them by id. The Story's sentences, level and title are the caller's.
- `stories.py`: `structure_checks` checks the reading against the text (entities named, references declared, events in order, a stated number equal to the number said, evidence and must-say words in the story, cause links forward and stated, wrong answers distinct); `structure_supports` for the round kinds a reading decides (order, scene, feelings, cause, maths, retell); `structure_match` against a hand-made reading.
- `models.toml`, `catalogue.toml`: role `describe-story`, added to every model and offer that serves `judge-story`. Model: `claude-haiku-5-5-low-api`, Haiku 5.5 at low effort (at medium effort a reading came back empty); call it with `max_tokens: 6000`.
- `evals/specs/story-structure.toml`, `scripts/evals/story_structure.py`: hand-made readings of four stories (hen-seed, pigs-washing, parcel-gate, button-bed). On them Haiku matches 0.99, Iceman 0.93, Ember 0.89, Sonnet 0.80, but on 4 items the intervals overlap, so the result is unclear and Haiku is chosen for cost as well; code checks are at ceiling (0.997 to 1.0) for all four. Report: docs repo `tech/code/strata-models/evals/2026-12-12-story-structure.md`.

**Two OpenRouter free models are taken out again: the account's data policy refuses them**
Tried live after the restart: Nemotron 3 Ultra and Nemotron 3.5 Lightning on OpenRouter answer 404 "No endpoints found matching your data policy (Free model training)", because their vendor trains on free-tier prompts and the account (and this service's `data_collection = deny`) refuses that. Flint v1.1 answers a tool call; the two Gemma models answered 429 (rate limited upstream) and fail over. Ultra stays available through NIM.
- `src/stratamodels/models.toml`, `catalogue.toml`, `tests/unit/test_groups.py`.

**A group's job goes on to the next model on any failure, a bad request included**
Jonathan: a 400 can mean a bad request for one model only, so every failure now moves the job on. Three different models refusing it for a reason of the request (4xx, validation, anything unclassified; capacity failures do not count) is taken to mean the request is bad and the job fails with the last error. Each `tried` entry now carries `fault` (capacity or request).
- `src/stratamodels/groups.py` (`fault`, `next_model`, `REQUEST_FAULTS`), `scheduler.py` (`_next_in_group`); `docs/routing.md`.

**Gemini 3: a function call another model made no longer gets the request refused (`thought_signature`)**
Jonathan: replays on the `free` group failed with Gemini's HTTP 400 "Function call is missing a thought_signature". A group such as `free` can answer one turn of a conversation with another model and the next with Gemini 3, which then sees tool calls with no signature. `_contents` now sends Google's documented fallback `skip_thought_signature_validator` for any function call without one; a call Gemini signed keeps its own.
- `src/stratamodels/runtimes/gemini.py` (`SKIP_SIGNATURE`), `tests/unit/test_gemini_tools.py`.

**A provider's 500, 502 and 504 move a grouped job on to the next model**
Only 429, 503, 529 and quota-like text counted as capacity, so a replay that hit Meta's `backend_connection_lost` (500/504) failed the job instead of trying the group's next model. A 5xx is the server's fault, so `is_capacity` now counts it; a 4xx stays the request's fault.
- `src/stratamodels/groups.py`, `tests/unit/test_groups.py`.

**Five free OpenRouter models are registered individually, beside the free router**
Jonathan: the router picks a different free model on every call, so a run cannot stay on one. Nemotron 3 Ultra, Nemotron 3.5 Lightning, Gemma 4 31B and 26B-A4B and Flint v1.1 (all with tool calling) are now models and offers of their own, so `free:<key>` can prefer one. Each is limited to 8 calls a minute and 300 a day here, because the account's free cap is shared.
- `src/stratamodels/models.toml`, `catalogue.toml` (priorities 17-22; Ultra is tier 4, so group medium, priority 66; families named as the same model's other offers, so eval verdicts are shared).
- A 410 Gone from a provider counts as no capacity (`groups.GONE`), so the retired NIM offers (Gemma 4 31B, Kimi K2.6, DeepSeek V4.1 Flash) fail over instead of failing a job.

**NIM models that can call tools join the chat pool** (tried 2026-12-12 against the NIM API: Nemotron 3.5 Super VL, Mistral Large 4 and Nemotron 3 Ultra answer a tool call in about a second; Gemma 4 31B, Kimi K2.6 and DeepSeek V4.1 Flash now return 410 Gone). The three get the `chat` role and the `tools` capability, and Ultra is registered (it had an offer and no model).

**OpenCode Go API models that call tools join the chat pool** (tried 2026-12-12 against `zen/go/v1`: all 31 chat models returned a tool call in 0.5-3.4 s)
Iceman gets the `chat` role and `tools`; the free variants of Muse Ember 1.1 and SubQ Savant 1.4 (a second route to each, when the direct key is busy) and Beam (contributor) are registered. The Go plan's paid models (GLM, Kimi, Qwen, MiniMax, GPT Luna and the rest) also call tools but spend the plan's windows, so they are not in the free pool. The CLI free models (`opencode run`) have no tool calling, and the API refuses the Zen free models.
- `src/stratamodels/models.toml`, `catalogue.toml` (priorities 23-25).

## 2026-12-11 (Cloudflare)

**Cloudflare Workers AI as a cloud provider (branch `claude/cloudflare-provider`)**

Jonathan: add Cloudflare as a provider, preferring its free allowance. Workers AI hosts open models (Gemma 4, GPT-OSS, Qwen, Llama, Nemotron, Moondream, ...) behind an OpenAI-compatible chat API, embeddings, Whisper, images and Cloudflare's own Clef decision models.
- `src/stratamodels/runtimes/cloudflare.py`: runtime `cloudflare-api` (`https://api.cloudflare.com/client/v4/accounts/<id>/ai/v1/chat/completions`): text, pictures as data URIs, schemas, tools, streamed, rate limits and `parallel` as for Meta and SubQ. Options `room` (extra output tokens for a model that thinks) and `efforts` (send `reasoning_effort`: only gpt-oss, whose levels are low/medium/high).
- Keys `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` (secrets file, chmod 600); provider `cloudflare`; settings `cloudflare_budget_usd`, `cloudflare_rollover` and `cloudflare_free_neurons` (default 10,000), in `/api/settings`, the CLI and the Cloud page.
- A free daily allowance (`spend.py`): Workers AI gives 10,000 Neurons a UTC day ($0.011 per 1,000, about 11 US cents) on both Workers plans. The ledger counts it at list price, a call is charged only for the part past what the day has left, and a call whose worst case does not fit the day's allowance plus the paid budget is refused (with no paid budget, anything past the allowance is refused, so a Workers Paid account cannot be billed by surprise). `GET /api/spend` and the Cloud page show the Neurons used and left today and when they come back (00:00 UTC). `state()` reports `left` as the free plus the paid remainder, and routing reads that.
- `models.toml`, `catalogue.toml`: backend `cloudflare-api` (order 2: after the GPU, NIM and the free Gemini key, before the paid keys) and eight chat models: small Gemma 4 26B-A4B, GPT-OSS 20B, Llama 4 Scout, Mistral Small 3.1; medium GPT-OSS 120B, Llama 3.3 70B fast, Qwen3.8 27B (all answered a live call on 2026-12-11, pictures too for Gemma 4 and Scout). Cloudflare's pricing page still lists Qwen3 30B-A3B and Nemotron 3 120B, which were deprecated on 2026-11-20, so they are not here; Llama 3.2 Vision needs a licence agreement submitted first; Moondream 3.1 answers empty through chat. Prices from the pricing page (tokens column), 300 requests a minute. The reply's `usage.neurons` is what is counted. Models that need Workers Paid or prepaid AI Gateway credits (Kimi K2.6/K2.7, GLM 5.x, DeepSeek V4.x, Inkling) are not listed. Tiers and groups are guesses: no eval has run on them.
- `src/stratamodels/runtimes/cloudflareembed.py`: runtime `cloudflare-embed` for role `text-embed` (`/ai/v1/embeddings`), the same params as the local llama-embed models (texts, query + docs, corpus + pick); `bge-m3-cloudflare` and `qwen3-embedding-0.6b-cloudflare`, $0.012 per million tokens, so the free Neurons cover about nine million tokens a day. Eval candidates, no role default.
- `tests/conftest.py`: a key in the developer's shell (`CLOUDFLARE_API_TOKEN`, ...) is no longer seen by a test.
- Not done here: Clef decisions (needs the decide contract of #318; follows as its own PR), Whisper and image models, and the models that need Workers Paid.
- Run live once (free Neurons, 2026-12-11): chat on the seven models, a JSON schema, a picture, and bge-m3 embeddings.
- Tests: `tests/unit/test_cloudflare.py` (load, endpoint, request bodies, the free allowance and its day boundary, the setting); sqlite and fakes only.

## 2026-12-12

**`GET /api/jobs` reads no prompts (`claude/jobs-light`)**

Jonathan, 2026-12-12: what calls /api/jobs, and is the table indexed? Only the Jobs page and `strata-models jobs` call it (the page opens a row with `GET /api/jobs/{id}`), and the id-ordered read is indexed (500 rows without params: 7-27 ms on the 626,000-row live table); the 1.4 s was fetching and parsing the params (0.55 s in the database, the rest in Python).
- `store.list(light=True)` takes only the `LIGHT_KEYS` of the params in the database; the list response uses it unless `full=true`. `params_summary` stays true on those rows.

**A group request can prefer a model: `free:<model>` tries that model first if the group still has it**
Jonathan: an agent should be able to keep one conversation on the model that answered its first call (the same provider's cache, and no mixed-model history). `split_preference` reads `<group>:<model key>` from a request's model (the shared client sends only a model name), `groups.prefer` moves that model to the front of the group's order when the group still has it, and the group's own order follows for a failover. Applies to the chat endpoint, `submit` and `submit_many`; a preferred model the group no longer has (or that cannot take the job) is ignored.
- `src/stratamodels/groups.py`, `scheduler.py`, `server/app.py`; `tests/unit/test_groups.py`, `test_chat_endpoint.py`.

**Dispatcher pass looks each model up once (`claude/dispatch-loop`)**

Jonathan, 2026-12-12: optimise the main loop. With 300 queued group jobs one dispatch pass took 13.2 ms; the CPU/wait pick asked the runtime whether a model waits (and its rate window) once per queued job.
- `_pick_cpu` keeps a per-pass memo of `_waits` and `_rate_full` by model, and takes the first runnable job of the (priority, id) walk. One pass is 9.2 ms; the rest is the light queue read.

**API lists and status show summaries; the queue scan reads no prompts; slow endpoints cached (`claude/api-summaries`, on top of `claude/api-threadpool`)**

Jonathan, 2026-12-12: only return summaries / top level of each item; cache slow endpoints that are called often. Measured on the live service: `GET /api/jobs?limit=500` was 86 MB (the full prompts), `GET /api/status` 6.3 MB, and the dispatcher's `queued()` scan parsed every queued job's params (15-45 ms at 12 jobs) at every step, holding the store lock and the interpreter.
- `GET /api/jobs` and the `running`, `queued` and `leases` of `GET /api/status` summarise params (`store.summarise`: a long string cut with its length, a big list or object noted by size; rows say `params_summary: true`). `GET /api/jobs/{id}` and `GET /api/jobs?full=true` return them whole. On the live ledger 500 jobs went from 94.8 MB to 0.42 MB.
- `store.queued(light=True)` reads only the params keys the scheduler decides on (`LIGHT_KEYS`) in the database, so the dispatcher, the batcher's `due()` (which then reads the few jobs it sends in full) and the status page no longer fetch or parse prompts.
- `TtlCache` (one computation per key, the answer kept a while) on `/api/allowances` (30 s; 4 s cold) and `/api/spend/series` and `/api/spend/groups` (20 s; 1.4 s and 2.8 s).
- Not changed: `/api/registry` (1 s) and `/api/route/{role}` (0.8 s), asked for rarely and edited often.
- Tests: `tests/unit/test_server.py` (summaries, the light scan against the full one, the cache computing a burst once).

**API waits no longer hold a thread (`claude/api-threadpool`)**

On 2026-12-12 after a restart `/api/health` took 2-22 s on and off: a chat completion held one of FastAPI's 40 pool threads until its job ended, and 14 running plus 26 queued chat jobs (strata-agent, reviewbench-judge) used all 40, so every other call waited for a thread. Jobs themselves were not delayed.
- `server/app.py`: one `await_job` (async: a short threadpool check, then `asyncio.sleep`, 50 ms backing off to 0.5 s) now serves every wait: `/v1/chat/completions` (blocking and streaming), `/api/run/{role}`, `GET /api/jobs/{id}?wait=` and `GET /api/leases/{id}?wait=`. A waiting request holds a socket and a coroutine, no thread. The client library is unchanged (it still blocks at its edge).
- The pool is also raised to 100 threads (`STRATAMODELS_API_THREADS`) as a margin for the handlers that still block.
- Tests: `tests/unit/test_server.py` (60 waiting chat requests, health answers in under a second; fails on the old code at 2.2 s).

- A free-group job no longer falls through to the paid Gemini key, and `call_health` leaves out batch calls (their seconds are the batch wait).

**The free group is for throughput: all free models equal, fastest and most reliable first, fail over at once (branch `claude/free-throughput`)**

Jonathan: a free group that uses every free / zero-cost model with equal priority, filtered only by capabilities; fail over fast without retrying a model; monitor latency and failure rate of model calls and prefer the fast and reliable ones, but only to the extent they have capacity (throughput most of all).
- `routing.group_members` for `free`, `free-small`, `free-medium`, `free-large`: tier and priority no longer order them. Models with room first (`load` below 1: `parallel` and `limits` windows), the best `routing.health_score` of them leading (success rate with a one-and-one prior over median seconds; a model with no calls counts as the typical speed), then the full models, least loaded first. Note: a `large` request with no `allowLarge` reason that falls to the free group now gets the fastest free model, not the strongest.
- `Store.call_health(since)` and `server.app.recent_health`: per model key, calls, failures and median seconds of the ledger's calls of the last 6 hours (a failed call that fell through to the next model is counted too), cached for 15 s; passed to the resolver.
- Fast failover: the scheduler sets `cloud.FAST` while a free-group job that has other models left runs. `cloud.tries(n)` is 1 then: Meta, SubQ (and Snap), NIM, OpenCode, OpenRouter and the free Gemini key give up at the first 429, and `sse.retrying` does not repeat a stalled call. Claude's SDK retries are not changed (Claude is not free).
- Stacked on the group queue (#324).

**A group queue: a waiting group job takes the first model with room (branch `claude/group-queue`)**

Jonathan: calls to a size group should wait in a queue for the group, not for the one model they were first given.
- `Scheduler._rebalance` (called from `_pick_cpu`): a queued job that asked for a group (`small`, `medium`, `large`, `free...`) whose model is full (its `parallel` calls under way, or a rate window of its `limits` used up) moves to the first of the group's other hosted models that is not. The model it leaves goes to the end of its fallbacks, so failure fallback still works. One free slot takes one job per dispatch pass (no backlog is dumped on a single model). A job that named its model, and a batched job, never move; a local (GPU) model is not rebalanced.
- Tests in `tests/unit/test_groups.py` (move, one slot one job, stays when nothing has room, rate window).

## 2026-12-11

**Decide: the design document's API, Gemini Decision 1 and local logit models as candidates (branch `claude/decide-evals`)**

Jonathan: build a universal decide API regardless of which models serve it, following the 2026-12-11 design document (docs `tech/code/strata-models/evals/2026-12-11-decision-models-design.md`), related roles apart.
- `runtimes/decide.py`: the request (state as parts or text, questions with ids, `source_ids`, `policy.privacy`) and the response envelope (`results` with `answer`, `distribution`, `probability`, `raw_confidence`, `execution`, `warnings`; statuses ok, unsupported, invalid, error). Native types boolean, choice, score; emulated multi_choice, compare, ranking/top_k, estimate, route/tool; extract, spans, structured, spatial and temporal regions answer `unsupported` (their own roles). Routing stays with the model groups.
- Runtimes meeting it: `subq-decide` (Snap, the role's model), new `gemini-decide` (Gemini Decision 1, free key first, pictures, audio, video, PDF) and `llama-decide` (any llama.cpp model: one token per question, probabilities from the top 20 logprobs). Snap rejects `criteria: null`: omitted.
- Eval `decide-kind` (292 hand-labelled book pictures, the image-kind dataset) with metrics `dkind_*`, `dgroup_right`, `dline_*` (accuracy, top-3, log loss, Brier, ECE; `evals/decide_metrics.py`). Result (docs `evals/2026-12-11-decide-kind.md`): keep Snap (81.5 % kind, 92 % group, 83 % line art); Gemini Decision 1 71 % (rejected), local Qwen3.5-9B, Gemma 4 12B and E4B 75-77 % on 100 pictures (unclear), and weak on yes/no.
- `liquid-decide` runtime (Liquid System One decisions, d1.3-ultra, d1.3, d1.2-ultra, d1.2; pictures and audio; big pictures downscaled to fit the patch limit) with a `liquid` key and budget (`LIQUID_API_KEY`, `liquid_budget_usd`). The key has little credit, so Liquid is tried after Snap despite its scores.
- Rotation evals `decide-orient` (asking "which clockwise turn") and `decide-orient-top` (asking "where is the top of the scene now") on 504 turned scans, baseline the strata-scan Savant prompt, metrics `orient_*`. Result: every model confuses the two quarter turns when asked for the turn; asked for the top, Liquid d1.3-ultra 89.9 % (adopt, +10.1 points over Savant's 79.8 %), Snap 83.9 % (unclear), Gemini 77 %, local Qwen3.5-9B 62 %, Gemma 4 12B 58 %, E4B 29 %. Reports in docs `evals/2026-12-12-decide-orient*.md`.
- `openrouter-decide` runtime and 37 registry entries for the decision models OpenRouter lists (Cloudflare Clef family, Perplexity Decider, Microsoft Decision, TypeSafe Jev, Baseten, HeyGen, Nace, Morph, Respan, ScaleDown, OpenAI Luna, Clairic); evals `decide-kind-or`, `decide-orient-top-or`, `decide-fields-or` (kind on 150 pictures, rotation on 160, fields on 120). Baseten Mammoth-1 leads decide-kind (85.3 %, +8 points on Snap); Cloudflare Clef-2 (88.7 %) and Jev 1.14 (87.2 %) lead rotation; none beats photo-fields' Qwen. Clairic is served on OpenRouter's /extractions only, Luna refuses pictures. The OpenRouter key hit its total limit part-way through the fields run (Mammoth, Bison and the Clef family have no field results yet).
- Eval `decide-fields` (the photo fields strata-stills tags, 120 photos, baseline today's `photo-fields-v2` call on local Qwen3.5-9B, 84.8 % agreement with Sonnet in 3.8 s): every decide model reads the same fields 2 to 3 points lower (Snap 82.5 %, Gemini 82.4 %, Liquid d1.3-ultra 81.8 %) but in 0.5 to 2 s; none clears the baseline, so `photo-fields` stays on Qwen. `qwen3.5-9b-vl` lists `decide` as an eval-candidate role for this baseline. The metric reads decide answers through `decide_metrics.flat_fields`. Report docs `evals/2026-12-12-decide-fields.md`.
- Catalogue notes and priorities set from the evals; no model dropped. `decide` is also an eval-candidate role on `subq-savant-1.4-api`.
- Models `gemini-decision-1-api`, `qwen3.5-9b-decide`, `gemma-4-12b-decide`, `gemma-4-e4b-decide` (eval candidates, small group). Not deployed.
**Story roles, round 2: judge v4 and v5, edit v4, a bigger planted-fault set; v1 stays the default, v5 is recommended for the judge (`claude/project-thread-bdlcvn`)**

Jonathan asked for a second round on the free Ember: fix the known prompt faults and see if v4 beats v1. It does not, so no default changes.

- `runtimes/presets/story-judge-v4.md`, `story-edit-v4.md` (+ schemas): **new**. Judge v4 may report sound-alike choices and long sentences (v1 listed them as "do not report" while the planted-fault eval needs them reported), counts every sentence and choice against the limits in step 2, and adds a set-level check (two questions settled by one sentence, one question giving away another, the question mix). Edit v4 caps new words as the patch validator does (6 new words in a reword, 3 in a split, none over the sentence limit), says how to make a patch validate first time, and asks for `evidence_updates` on order and sequence questions.
- `evals/specs/story-judge.toml`, `story-edit.toml`: `ember-v4` and `sonnet-v4` candidates.
- `scripts/evals/story_judge.py`: plants every fault that applies to a story, not three (`STORY_JUDGE_FAULTS` caps it): 92 items, 79 planted, from 53.
- Follow-up in the same PR: two planted faults were not what they claimed. `f_also_true` now says the wrong choice in the sentence that settles the question (or adds "... , too."), where it used to drop a bare story word among phrases; `f_sound_alike` checks `sounds_alike`; and `stories.faults_caught` counts a sound-alike report at any severity (`MINOR_OK`: the judge prompts call a rhyming pair minor, the metric counted blockers only). `tests/unit/test_stories.py` covers it.
- Judge v5 (`runtimes/presets/story-judge-v5.md` + schema, `ember-v5` candidate): v4 plus an exact `where` (`story`, `qN` or `set`; v4 wrote "story sentence 9", which no metric or program matches, so it lost real catches) and a report on any question answered only by supplying an unstated reason. The planted-fault set grew to 193 items: 13 clean, 79 faults v4 and v5 were written against and 101 new faults of the same kinds (`STORY_JUDGE_VARIANTS`, default 3). CodeRabbit's two also-true comments: the substitution matches the whole key phrase, and a noun-phrase wrong choice that cannot be said alone is not planted any more.
- Results on Ember, v1 / v4 / v5: held-out faults 91/101 (90 %) / 95/101 (94 %) / 100/101 (99 %); the 79 tuned faults 85 % / 90 % / 95 %; false alarms 4/13, 2/13, 1/13. Pooled fault_catch v5 +9.4 points over v1 (interval +5.0 to +14.4). No Sonnet confirmation (the isolated service's budget is spent). Confirmed on Iceman (held-out faults 87 / 96 / 98 of 101) and Haiku (64 / 74 / 90); false alarms equal or better on both. Jonathan chose v5 on 2026-12-12: `stories.JUDGE_PRESET` and the `judge-story` role text say v5, and a story spec's score readings are cached per judge preset (`score_key`), so old v1 readings are re-judged rather than mixed. Report: docs repo `tech/code/strata-models/evals/2026-12-11-story-judge-v5-ember.md`.
- Edit v4 on Ember: story_total +0.008 (below the 0.03 minimum), patch_valid 57 % to 54 %: v1 stays for edit. (The judge numbers above are the current ones: the first round's 72 % to 68 % was measured with the unfixed plants and a blocker-only count.)

**OpenRouter provider (branch `claude/openrouter-provider`)**

Jonathan: add OpenRouter as a cloud provider. One key and one OpenAI-compatible endpoint (openrouter.ai/api/v1) that routes to many vendors, so the new thing here is recording which vendor answered.
- `src/stratamodels/runtimes/openrouter.py`: runtime `openrouter-api` (text, pictures as data URIs, schemas, tools, effort sent as `reasoning.effort`), streamed through `sse.openai_chat`, with `limits`/`parallel` like Meta and SubQ.
- Key `OPENROUTER_API_KEY` (secrets file, chmod 600); provider `openrouter` with its own budget (`openrouter_budget_usd`, `openrouter_rollover`; $0 until set, so every call is refused), in `/api/settings`, the Cloud page and the CLI.
- Routing is bounded: each call sends `provider.data_collection = "deny"` (only vendors whose policy says they do not keep or train on the prompt; this is not zero retention, which needs `zdr` and the account's privacy settings; a model option `provider` overrides, e.g. `order`, `only`, `zdr`) and `provider.max_price` at `max_price_factor` (default 2) times the model's listed price. The budget reserves at that ceiling, so a dearer vendor cannot take the key past its budget; with `max_price_factor = 0` there is no ceiling and it reserves at the listed price, which a dearer vendor can exceed. The ceiling is built per attempt, from the price in force at that attempt. A schema job adds `require_parameters` so a vendor that would ignore it is skipped.
- Cost is what OpenRouter reports (`usage: {include: true}` gives `usage.cost`); the price table prices a call whose response has none, and gives `list_cost_usd`.
- Which vendor served: `api_calls.served_by` (migration `5b7d9e1f3a46`, run at the next restart), `served_by` in the job result, `strata.served_by` in the chat answer, and "Served by" on a call in the Cloud page. `sse.openai_chat` keeps the `provider` field of a stream.
- Free only (Jonathan): the one registered model is `openrouter-free-api`, model id `openrouter/free`, a router that picks a free model per request among those that support what it needs (pictures, tools, a JSON schema). Roles chat, text, summarise, write, vision-language, judge-text; small group, priority 15 (tried early, after Ember and SubQ). Price zero and a zero `max_price` ceiling, so it can never reach a paid endpoint. `limits` 20 a minute and 900 a day (OpenRouter's free cap is 1,000 a day with credit on the key, 50 without), `effort = "low"` (free reasoning models think inside max_tokens: without room a schema call came back empty), `idle_timeout = 30` and the new option `tries = 1`, so a 429 or a stall fails at once (no second attempt for a stall either; `sse.retrying(again=False)`) and the group's next model takes over. `groups.is_capacity` now counts a stalled call (`sse.Stalled`) as an availability failure for every runtime, so a model that goes quiet no longer fails the job when its group has others. With `data_collection = "deny"` the free pool was Google, NVIDIA and Recursive in trial calls. Perplexity routes for the `decide` evals are left to that work.
- Not served: the Responses endpoint, web-search plugins, `models` fallbacks, OpenRouter's own account endpoints (credit balance); the ledger and budget are the only count.

**OpenCode Go API as a runtime: `opencode-api`, `iceman-contributor-free` as an eval candidate (branch `claude/opencode-api`)**

Jonathan: opencode has an API we could use instead of the CLI; it also serves free `*-contributor` models (fine to send personal material to those).
- `src/stratamodels/runtimes/opencodeapi.py`: the Go (`/zen/go/v1`) or Zen (`/zen/v1`) OpenAI-compatible Chat Completions, streamed, with the key `OPENCODE_API_KEY` (secrets file). Probed live 2026-12-11: every Go request needs an `x-opencode-session` header (one id per call, else 400 MissingSessionID) and a non-urllib `user-agent` (Cloudflare answers 403 code 1010). Zen's own `opencode/*-free` models answer 429 "free usage limit" with an API key, so they stay on `opencode-cli`.
- No budget: Go is a flat plan. Calls are counted in the ledger under provider `opencode` (cost 0) and the model's backend is `opencode`, so it is held to the same Go windows as the CLI models.
- `models.toml`, `catalogue.toml`: `iceman-contributor-free-opencode-api`, tier and group guessed (medium), priority 1, no role's default until an eval says otherwise.
- Free groups: a job may name `free`, `free-small`, `free-medium` or `free-large` instead of a model (routing.GROUPS, `Offer.free`, tagged in `catalogue.toml`): the free hosted models that take what the job needs, strongest tier first, equal tiers in turn, capacity failures move to the next (docs/routing.md).
- A model also counts as free while its own price in `models.toml` is zero (`routing.zero_priced`: a promotional spell such as SubQ Savant's, or free for good); it leaves the free groups the day the price starts.
- The size groups (small, medium, large) try the group's free models first, then the rest in priority order; so a free model of the tier a job needs is used before a paid one. A `large` request with no reason that already starts on a free model needs none.
- Free models are exempt from `allowLarge` (`Scheduler.free_of`, `routing.model_free`); a `large` group request with no reason goes to the `free` group before it is refused. A named large model with no reason is still refused (no silent swap).
- Tests: `tests/unit/test_opencode_api.py` (load, request body, headers, ledger), faked gateway.

**SubQ API: Savant 1.4 as an eval candidate (branch `claude/subq-provider`)**

Jonathan: add subq as a provider. SubQ (Subquadratic) hosts Savant 1.4, a 4M-token always-reasoning model, behind an OpenAI-compatible API (api.subq.ai/v1, docs.subq.ai).
- `src/stratamodels/runtimes/subq.py`: runtime `subq-api` (text, pictures as data URIs, schemas, tools, effort). Differs from Meta's: `max_tokens` (it counts the reasoning), temperature is fixed at 1 so a job's is not sent, effort low/high/max (medium is sent as high), thinking cannot be turned off.
- Key `SUBQ_API_KEY` (secrets file, chmod 600); provider `subq` with its own budget (`subq_budget_usd`, `subq_rollover`; $0 until set, so every call is refused). Settings, `/api/settings`, the Cloud page and the CLI know the new key.
- `models.toml`, `catalogue.toml`: `subq-savant-1.4-api` (small, priority 1, no role's default) and backend `subq-api`, ordered last. Price list with dates: free to 2026-12-13 (subq.ai), then $0.10 in, $0.50 out, $0.01 cached per million. The docs' models page says "Free" without numbers, so confirm the rates at console.subq.ai.
- `priority = 1` in small for Savant (Jonathan: top of its group; tier 3, small after his correction). Models with equal priority now take turns in a size group (`routing.group_members(turn=)`, counted per role/group/needs in `server/app.py`'s resolver); the rest of the tied run stays the fallback. Among the tied, the least loaded goes first: open jobs as a share of the model's own limit (`parallel`, the vendor's concurrency limit: Savant 8 of SubQ's 10), `Scheduler.load_of`, `Store.open_by_model`. A 429 or a spent budget still moves a job on to the next model. Models with no number keep the cost order.
- `POST /v1/chat/completions` answers a group request with `strata: {model, group, tried}`: the registry model that served it and any that failed first (`model` is still the vendor's id, and falls back to the serving model's key, not the group name).
- After the second review: a bulk call to a group takes one turn per job (the first orders, up to the group's size, are asked for and the jobs go round them); one clock reading prices a call's reservation and its record (a call ending after a price change); an empty or unparseable answer is recorded as a failed call, charged; `SUBQ_API_KEY` and `META_MODEL_API_KEY` are scrubbed from the test environment.
- Rate limits: model option `limits = [{ calls = 250, per = "minute" }, { calls = 5000, per = "day" }]` (`per`: second, minute, hour, day, week or seconds; `rpm = 250` is short for one a minute) beside `parallel` (calls at once), read by `meta-api` and `subq-api`. `cloud.wait_turn` holds a call that would pass a window (rolling; counted in the process and filled again from the spend ledger the first time a model is used or balanced after a start, `cloud.seed`, `Store.api_call_times`, so a restart keeps a daily cap); a wait of over five minutes fails as a rate limit, so a group moves on to its next model rather than holding a job for hours. The largest share used of any window counts in the group load. Savant: 250 a minute, `parallel = 8` (SubQ's defaults 250 and 10). Meta's values are not set (not known here).
- After review: `routing._usd` read only `{in, out}`, so every registry model's `{input, output}` price was ignored in the cost order; it reads both. SubQ refuses picture links in a chat job (data URIs only); the no-usage estimate counts tool calls. A test goes through the default stream.
- Not served: the Snap models (see below) and the Responses endpoint.
- Role `decide` (Jonathan): SubQ Snap 1.3 through the Decisions API (`/v1/systemone`), runtime `subq-decide` (`runtimes/subqdecide.py`). It answers named questions about a state (text or JSON, up to 16 pictures) with probabilities: `noul` (yes/no), `choice`, `score`. Params `state`, `questions`, `images`; result `answers` (and `json`), input tokens only billed. Model `subq-snap-1.3-api` (parallel 50, 1,200 a minute), offer in `small` at priority 1 (joint top with Savant; it serves only the `decide` role). Free to 2026-12-13 23:59 PT: the docs give no rates, Jonathan gave the paid rates: text input $0.04, image input $0.08, output free per million tokens, from 2026-12-14 (a call with pictures is priced wholly at the image rate: the reply gives one input count). Run live once (the quickstart's three question types).
- Not yet run against the live API (no key at the time of writing): the request shape is from the docs, so the first call may need a tweak (for instance if `stream_options` is refused).
- Tests: `test_cloud_runtimes.py` (load, request bodies, run and ledger), `test_spend.py` (price list dates); all on sqlite and fakes.

**Libraries brought up to date, vendored stories code removed (`claude/project-thread-bdlcvn`)**

Jonathan asked for the latest libraries and for the vendored copy to go. strata-python moves from 0.5 to 0.7.4 (the range is `>=0.7.4,<0.8`), so `stratamodels/stories.py` now imports strata-python's `stories` module instead of carrying a copy.

- `pyproject.toml`, `uv.lock`, `client/uv.lock`: strata-python range and every Python dependency upgraded; ty 1.1 renamed two rules (`call-non-callable`, `unresolved-attribute`) and adds four more, which are off beside the others for the same reason (pyright still warns).
- `src/stratamodels/stories.py`: the vendored checks, scoring, patch and loop code deleted; the names are imported from `strata_python.stories`. What stays is the weights file, the word list from the data folder and the eval-only parts.
- `tests/unit/test_stories.py`: the vendored-code test now goes through the public `code_checks`.
- `web/package.json`, `web/package-lock.json`, `src/stratamodels/server/static/`: strata-react 2.4.6 and the other npm updates; web rebuilt.
- `docs/stories.md`: no longer says vendored.

**New roles `write-story`, `edit-story`, `judge-story` with evals (branch `claude/project-thread-bdlcvn`)**
Jonathan, 2026-12-11: roles for short early-years read-aloud stories with listening questions, evaluated on small models (free Muse Ember first). See `docs/stories.md`.
- `src/stratamodels/stories.py`, `story_scoring.toml` (**new**): the strata-python 0.7.4 `stories` module vendored (strata-models is still on 0.5) plus the eval-only parts; code checks (key-fact phrases, lengths, sound-alike and form of choices, British English), the composite (computed 0.50 + fixed judge reading 0.50, gate for a missing key fact), patch validation, planted-fault scoring. Word lists are a score only.
- `runtimes/presets/story-{write,edit,judge}-v1..v3` (+ schemas); `models.toml`, `catalogue.toml`: the three roles on the 20 models that can write and judge text; defaults stay `claude-sonnet-5-5-api`, preset v1.
- `evals/core.py`, `evals/metrics.py`: `[score] story = true`, metrics `story_total`, `story_computed`, `patch_valid`, `fault_catch`, `false_alarm`.
- `evals/specs/story-{write,edit,judge}.toml`, `scripts/evals/story_*.py`: 12 candidates each (Ember, Spark, Haiku, Sonnet x 3 prompts). The fixed judge of the write and edit evals is Muse Ember (free), re-run from the Sonnet-judged first pass with the same decision. Result: nothing beat Sonnet by the minimum effect; Ember (free until 2026-12-15) is level on write and edit. Reports in the docs repo, `tech/code/strata-models/evals/2026-12-11-story-*.md`.
- `tests/unit/test_stories.py` (**new**).

## 2026-12-09

**New role `colour-set-match`: set-target exposure (highlight roll-off) and optional MKL colour matching (branch `colour-set-match`)**
Jonathan, 2026-12-09: wire the measured `exp-set 0.7` and optional `set-mkl-keep` set matching into the colour studio. Measured on 49 real VHS shots (`exp-set 0.7` with BT.709 highlight roll-off cut Lab spread 5.40 -> 4.73, surface lightness 6.04 -> 5.70, neutral 4.03 -> 3.55, and clipped % 2.52 -> 1.21; adding `set-mkl-keep 0.5` reached 4.34 spread and 1.04 % clipped; p2/p98 contrast stretch worsened spread and is omitted).
- `src/stratamodels/runtimes/coloursetmatch.py` (**new**): per-member exposure stops toward the set's median linear luma (cap ±0.5 stops, night cap +0.25, tanh highlight roll-off above 0.6 linear), optional MKL `luma="keep"` colour statistics pull toward the set's equal-weighted pooled Lab pixels (capped at 12 Lab units), and optional trilinear composition with a shared `base_cube` look into one 33-point `.cube` per member.
- `src/stratamodels/runtimes/__init__.py`, `models.toml`, `catalogue.toml`, `store.py`: registered role `colour-set-match` (`colour-set-match-classic`) and added `base_cube` to `PATH_KEYS`.
- `tests/unit/test_colour_set_match.py` (**new**): registry resolution, exposure stops & roll-off bounds, MKL warm/cool pull with luma kept, base-cube composition, and parameter validation.

**New role `camera-motion`: how a clip's picture moved (branch `claude/project-thread-jbso5x`)**
Jonathan, 2026-12-09: a still should be able to shake as a handheld clip did. strata-python's `camera` effect (0.7.1) plays a `MotionTrack` back; this measures one. CPU, OpenCV (already a dependency).
- `runtimes/cameramotion.py` (**new**): Lucas-Kanade features and a RANSAC similarity fit per step, composed into a track from the first frame (dx, dy, zoom, roll), optional high-pass, clipped to MotionTrack's limits; answer has `peak`, `lost`, `clipped`.
- `runtimes/__init__.py`, `models.toml`, `catalogue.toml`: the role `camera-motion` and model `camera-motion-lk`.
- `tests/unit/test_camera_motion.py` (**new**): real videos written with OpenCV: a pan, a zoom and turn, shake over a pan with the high-pass, a person walking through a still shot, a flat clip, window and rate, limits, bad params.
- `tests/gpu/test_real_runtimes.py`: the registered role end to end.
- `README.md`, `docs/progress.md`: the role and what is and is not measured.

**colour-estimate also reads the light of each shot (branch `claude/project-thread-qsqk8k`)**
Jonathan, 2026-12-09: a colour studio in reels that gives clips and stills one look, taking account of their different cameras and lighting; plan stage 2 asks the estimator for the light each shot was taken in. Classical numbers and two plain words, no model; the constants are not measured on footage from several cameras yet.
- `runtimes/colourestimate.py`: each shot's answer gains `light` (`light_of`): `cct` (kelvin, McCamy from the shades-of-grey colour of the picture as it is, null more than 0.05 (u, v) from the black body locus), `tint` (the signed distance from the black body locus in (u, v), so a warm or cool light is a temperature and not a tint: green positive, magenta negative), `mean_luma`, `spread`, `clipped`, `crushed`, `warmth` (warm below 5000 K, cool above 7500 K: a grey picture reads 6500 K), `exposure` (low-key, normal, high-key) and `confidence` (lower when one hue fills the picture, which a small coloured object in a grey shot does not, or few pixels speak of the light); null for a black shot. The grade is unchanged; `VERSION` 3 so reels asks again and stores the new field.
- `tests/unit/test_colour_estimate.py`: warm and cool scenes order by temperature, green and magenta tints, exposure words, confidence falls for a one-hue picture, a black shot has no light, `temperature_of` limits.

**Muse Ember is priced 0 while it is free, then at list price (branch `claude/ember-free`)**
Jonathan: Ember is free (to 2026-12-15), set its price to 0. The ledger counted its list price, and a day of ReviewBench runs and parallel reviews used up the $5 Meta budget, so Ember calls were refused (judge 422s, the live review model too).
- `models.toml`: `muse-ember-1.1-api` has a dated price list (spend.py already took `from` dates): free from 2026-01-01, the list price ($0.07 in, $0.35 out, $0.002 cached) from 2026-12-16, so nothing needs restoring by hand. Test in `tests/unit/test_spend.py`.

**Hosted API models run many calls at once (branch `claude/api-parallel`)**
Jonathan, 2026-12-09: Muse Ember is free until 12-15, use it to the maximum, run PRs in parallel. Found: the CPU lane allows one job per model, so every call to `muse-ember-1.1-api` (and every Claude, Gemini and NIM model) was served one at a time across all apps (13 Ember calls queued behind one running while ten reviews ran).
- `runtimes/claude.py`, `gemini.py`, `meta.py`, `nim.py`: `waits()` is true, so their jobs go to the wait lane (up to `wait_jobs`, 128), where one model's jobs overlap.
- `scheduler.py`: `WAIT_PER_MODEL = 16` and the model option `parallel` cap one model's overlapping jobs (a vendor's rate limit); `_wait_capped`.
- `models.toml`: Ember 1.1 `parallel = 12` (free tier limit 150 requests and 3M tokens a minute).
- Test in `tests/unit/test_batches.py`.

**Claude chat calls cache the conversation so far (branch `claude/claude-rolling-cache`)**
Jonathan: improve the review agent on ReviewBench, including its use of the prompt cache. Measured on 19 reviews by Haiku 5.5: 3,443,641 of 77,216,309 input tokens (4.5 %) were cache reads, because only the system prompt and the last tool were marked, so a tool loop paid full price for its whole history on every turn.
- `runtimes/claude.py`: new `_mark_rolling_cache` puts `cache_control` on the last block of the last message when the request has more than one message (3 of the 4 breakpoints allowed). Single-message jobs are left alone: nothing reads that prefix later and the write costs 1.25x.
- `tests/unit/test_chat_endpoint.py`: the breakpoint is on the last block only.

**Sonnet before Spark in the medium group (branch `sonnet-before-spark`)**
Jonathan: Sonnet should come before Muse Spark. `catalogue.toml`: `agy-claude-sonnet-5-5` priority 20 → 3 (the plan's allowance, no cost) and `claude-sonnet-5-5` 110 → 4 (the API, paid), Spark stays 5.

**Gemini Batch API, automatic for bulk jobs (half price; branch `claude/gemini-batch`)**
Jonathan: batch mode for the Gemini and Muse APIs, used the same way as Claude's.
- `runtimes/gemini.py`: `batch_*` (a JSONL file through the Files API, the paid key only), priced at half in the ledger, same result as a call made at once plus `batch`.
- Which jobs: a model whose keys name the paid key (Argon, Neon, Carbon, and 3.8 Flash, 3.6 Flash, Hydrogen, which try the free key first) as Claude: all but a single high priority job; free only (3.5 Flash-Lite) never. Jonathan, 2026-12-09: the free tier is about 20 calls a day, so these were mostly paid at full price.
- Muse: no change. Meta documents no batch API and `POST /v1/batches` answers "batch API not enabled" for our key.

**Model calls are streamed, and a quiet one is cancelled (branch `stream-by-default`)**
Meta's Muse went silent on about 1 call in 50 and the job sat for 600 s and failed. Jonathan: stream by default on all models, with a
parameter that cancels a stream after X seconds without data, and keep what had arrived when it is still usable.
- `runtimes/sse.py` (new): Meta, NIM, Gemini and llama-server calls are streamed and put back into the reply shape they gave before; `claude.py` streams through its SDK.
- `idle_timeout` (job param, `/v1/chat/completions` field, or model option; seconds, 0 for none): default 180 s cloud, 300 s Meta (it sends nothing while it thinks), 600 s llama-server. Never more than 1,800 s in all.
- A cut answer is kept if it has a whole tool call, or text (valid JSON where a schema asked for it): the result says `partial`, finish `idle_timeout` (`length` on the chat endpoint). Otherwise the call is sent once more, then fails. Its tokens are estimated in the ledger when the vendor never said.
- Jonathan: Muse Spark 1.3 now thinks `medium` (`models.toml`).
- Not streamed: batches, the subscription CLIs, embeddings. The chat endpoint still sends its own clients the whole answer at once.

## 2026-12-08

**Meta Model API: Muse Ember 1.1, Spark 1.3 and Wonder 1.0 as eval candidates (branch `meta-model-api`)**
Jonathan: add Meta API support. Meta's Llama API is gone; its hosted API is now the Model API (api.meta.ai/v1, OpenAI-compatible).
- `src/stratamodels/runtimes/meta.py`: runtime `meta-api` (text, pictures, schemas, tools, effort); `cloud.py` takes the OpenAI tool-call reader from `nim.py`.
- Key `META_MODEL_API_KEY`; provider `meta` with its own budget (`meta_budget_usd`, `meta_rollover`; $0 until set, so every call is refused).
- `models.toml`, `catalogue.toml`: three models (small, medium, large), backend `meta-api` ordered after the other paid keys; no role's default changes. Jonathan then asked for the Spark 1.3 and 1.2 `-contributor` models too (about a twelfth of the input price, and Meta trains on what they are sent): medium, tried just before the Claude API.
- Calls with the key answer 402 until billing is set up on the Meta team, so no answer has come back yet.

**Ember and Spark first; default thinking levels (same branch)**
Jonathan: Ember 1.1 and Spark 1.3 highest priority; Ember and Spark think high, Claude Sonnet and Haiku medium, Opus low.
- `catalogue.toml`: Ember 1.1 priority 5 (first in small), Spark 1.3 priority 5 (first in medium).
- `models.toml`: `effort` on the Meta and Claude API models; the agy Sonnet is now `claude-sonnet-5-5-medium` (agy Opus was already low).
- `runtimes/meta.py`: thinking room added on top of `max_tokens` (at high, Ember and Spark both came back empty within 2048).
- `runtimes/gemini.py`: a model can name a default `effort` (none does yet).

**A priority number for each model in its size group (same branch)**
Jonathan: within each model group we should have a priority order number.
- `catalogue.toml`: `priority` beside `group` for the language and vision models, lower tried first, spaced by 10. The order is as before, except Qwen3.5-9B now leads the local small models (FLUX's prompt upsampler was first for `text`, by name) and Ember is last in small.
- `routing.group_members` sorts by priority, then backend order and price as before.
- `model_config.priority` (migration `9a2f6c1d4b7e`), editable on the Model config page, which now lists models in the order they are tried.

**Colour transfer eval, built (branch `claude/project-thread-f8rzs2`)**
The eval that chooses the `colour-transfer` method. Each item is footage, a reference made by putting a known look on ANOTHER source's frames, and the answer: the footage with that look put on directly. Scored automatically, no one marks anything. Not yet run: it needs the clean VHS stills and clips on omarchy.
- `scripts/evals/colour_looks.py` (**new**): dataset `colour-looks` from the same folder as `colour_shots.py`; `--tape` spoils the footage too.
- `src/stratamodels/evals/colour.py`: `LOOKS` (warm, teal, faded-film, and the non-linear `stand-in`), `apply_look`, `load_transfer`.
- `src/stratamodels/evals/metrics.py`: metric `colour_transfer_de` (CIEDE2000 from the footage graded by the candidate's cube to the footage graded directly with the look).
- `evals/specs/colour-transfer.toml` (**new**): eight candidates (a cube that moves nothing; Reinhard, MKL and quantile each with luma kept and matched; MKL with the earlier 25-unit cap).
- `tests/unit/test_colour_transfer_eval.py` (**new**): builder pairing, one source refused, a real run beats the identity cube and keeping luma beats matching it on a colour-only look, unreadable cubes score none.

**Colour transfer role: a look from a reference still (branch `claude/project-thread-f8rzs2`)**
Jonathan (2026-12-08): his second colour goal is footage from other sources graded to match a reference. A new CPU role `colour-transfer` takes frames of the footage and of the reference and returns a 33-point `.cube` that strata-reels applies as the project's look. Not yet measured: the eval `colour-transfer` is next.
- `src/stratamodels/runtimes/colourtransfer.py` (**new**): methods `reinhard`, `mkl` (Monge-Kantorovitch covariance map) and `quantile`, in Lab; luma `keep` (default) or `match`; a per-colour cap on the move (`max_shift`, 25); an optional `fix` grade applied to the footage first, as the render does.
- Default `max_shift` is 12, not 25: the first omarchy measurement (footage clean, a look from another scene's frame) scored dE 7.94 at 25 against 5.57 with no look, and 5.05 with a tighter cap, eight reference scenes and half strength. Several reference frames fit better than one still.
- `src/stratamodels/colourmath.py` (**new**): sRGB to Lab and back, a trilinear 3D table lookup and a `.cube` reader, moved out of `evals/colour.py` (which imports them).
- `src/stratamodels/runtimes/__init__.py`, `models.toml`, `catalogue.toml`: the role and its model `colour-transfer-classic`.
- Review fixes: an entry whose moved colour left sRGB is shortened until the clipped entry keeps its lightness (under luma `keep`) and stays within `max_shift`, instead of being clipped; `shift` reports the capped move; `.cube` with no size is a `ValueError`; `store.PATH_KEYS` learns `source`, `reference`, `cube` so a transfer job's files are recorded; `colour_looks.py --tape` writes its own frame files; a registered-role smoke test in `tests/gpu`.
- `tests/unit/test_colour_transfer.py` (**new**): each method closes a known yellow gap, luma keep leaves lightness, the cap binds, identity when footage equals reference, `fix` is honoured, bad params refused.

**A bulk-priority chat stream is held open while it waits (branch `claude/chat-keepalive`)**
Found on omarchy checking #284 for ReviewBench's judge: nothing was sent until the job finished, and the judge's SDK (Node) gives up after 300 s of silence and sends the call again, which a batch would bill again (5 requests in 25 minutes against a slow server).
- `src/stratamodels/server/app.py`: with `stream: true` and priority `normal` or `low`, headers go at once and an SSE comment every 5 s until the answer; a failure is then an `error` event in a 200. High priority and non-streaming requests are unchanged.
- `tests/unit/test_chat_endpoint.py`: the held stream, answered and failed.

**Chat endpoint: streaming, OpenAI finish reasons, answer limits, thinking, temperature, batch (branch `claude/project-thread-6yz62i`)**
Found by running ReviewBench's judge through `POST /v1/chat/completions` on omarchy; Jonathan asked for each gap to be fixed rather than worked round.
- `src/stratamodels/server/app.py`: `stream` and `stream_options` answer as server-sent events; `chat_finish_reason` maps `end_turn`, `max_tokens`, `tool_use`, `STOP` and the rest to OpenAI's words; `max_completion_tokens` is read and an unset limit is 8192 (was the cloud default, 2048); `reasoning_effort` becomes the job's `effort`; `temperature` is passed on to Gemini; `priority` and `timeout` (body, or `X-Strata-Priority` and `X-Strata-Timeout`) let a caller that can wait use the Claude batch API. Defaults are unchanged for a caller that sets none of them, except the limit.
- `src/stratamodels/runtimes/cloud.py`, `claude.py`, `gemini.py`: a chat job's `temperature` reaches Gemini; Claude ignores it (the Anthropic SDK in use has no such argument; CodeRabbit found the first version would have failed every Claude call with one). Prompt jobs still ignore it.
- `tests/unit/test_chat_endpoint.py`: finish reasons, the SSE chunks (text, tool calls, usage), limits, effort, temperature, priority, and the vendor requests.
- `docs/progress.md`: the entry. Not run: a real batch (no key in the cloud session).

**Transcribe comes in sizes: `small` Parakeet, `medium` Cohere 2.0**
Jonathan: offer the models as size options of the capability, not per app. A request with no size still gets the role's default, Whisper turbo.
- `catalogue.toml`: the two tagged with their size and the `audio` capability, so `model="small"` or `"medium"` resolves. Neither is `large`, so no `allowLarge`.
- `workers/asr.py`: takes Whisper's request (`vad_filter` with Silero; tuning knobs accepted and unused; `word_timestamps` on by default) and answers with sentence segments from both engines. Cohere now defaults to `transcript_mode=clean`.
- `scripts/setup_worker_venv.sh asr-cohere`: adds `silero-vad`. Rebuild the venv before deploying.

**colour-estimate: white balance only by default, measured (branch `claude/colour-neutralise-eval`)**
Jonathan: the fix is a flat base for a LUT, so pick by measurement on the clips, not by eye.
- `src/stratamodels/runtimes/colourestimate.py`: levels stretch, saturation lift and dominant-hue halving are now options (`levels`, `max_lift`, `halve_dominant`), off by default; VERSION 2.
- `src/stratamodels/models.toml`: the options written on `colour-classic`, so the settings hash changes and strata-reels grades a tape again.
- `scripts/evals/colour_neutralise.py`: **new**; the measured comparison and its rule.
- `docs/evals.md`, `docs/progress.md`, `README.md`, tests: to match.

**Colour neutralise eval, built (branch `claude/project-thread-f8rzs2`)**
Jonathan (2026-12-08): auto neutralise is the main colour job, so the estimator's guessed constants need measuring. The research document he supplied suggested scoring neutralisers on spoiled copies of clean footage, where the right answer is known, before spending anyone's time on blind pairs; this is that automatic half. The judged half on real VHS shots is still owed.
- `src/stratamodels/evals/colour.py` (**new**): applies a `colour-estimate` grade the way strata-python's `grade.fix_filters` does (levels, channel gains, saturation), spoils a clean picture by a known cast, fade or loss of colour, converts to Lab, CIEDE2000 (checked against published pairs), a fixed stand-in look, clipped share.
- `src/stratamodels/evals/metrics.py`: metrics `colour_de` (distance left to the clean picture), `colour_look_de` (the same after one look on both: does neutralising make a look land where it does on the clean picture) and `colour_clipped` (values newly crushed or blown).
- `src/stratamodels/runtimes/colourestimate.py`: job params `power` (Minkowski power of the white estimate: 1 grey-world, 6 shades of grey, 20 near white-patch) and `max_cast` (the cap), so the eval can vary them; defaults unchanged, `VERSION` unchanged.
- `scripts/evals/colour_shots.py` (**new**): builds dataset `colour-shots` from a folder of clean pictures and clips (sub-folders name the content: grass, sky, faces), each spoiled seven ways and kept as is.
- `evals/specs/colour-neutralise-auto.toml` (**new**): seven candidates (none, grey-world, shades-6, max-RGB, half amount, 8 % and 25 % caps) against the identity grade; what it cannot say is written in the spec.
- `src/stratamodels/evals/metrics.py`, `colour.py`: two measures that need no clean twin, for the goal of a flat output to put a look on (Jonathan, 2026-12-08: pick the neutraliser that measures best across the clips, not by what looks better): `colour_neutral` (how far a graded shot's average colour is from neutral) and `colour_spread` (how far apart the untouched shots' graded average colours are). `colour_clipped` is now a share (the report multiplies by 100; it printed 100 times too big).
- Review fixes (CodeRabbit): unique source ids in the builder (lawn.jpg and lawn.png no longer share frames), a corrupt picture is not scored, reference-free measures no longer need a clean twin, newly-clipped counts positions, non-finite params refused, eval name in docs.
- `tests/unit/test_colour_eval.py` (**new**): the arithmetic, the three metrics, the builder, and the estimator's new params.
- `docs/progress.md`: entry. Not run: no clean footage in this session; run `scripts/evals/colour_shots.py` on clean material, then `./strata-models eval run colour-neutralise-auto`.

**Boolean grain on the card (branch `claude/grain-gpu`)**
Jonathan asked whether the Boolean grain could run on the GPU, so it can be tried at full resolution on all eight clips (the CPU version took about 17 s a frame, so the spec ran it on a coarser grid, which is not a fair test of the physical model). The same algorithm is written in torch; a test on the RTX 3060 ran full resolution at about 0.3 s a frame and under 1 GB.
- `src/stratamodels/workers/film_grain_torch.py` (**new**): `boolean_grid` on a torch device; same cell hash and statistics as numpy, a different Monte Carlo pattern for a seed. Checked against the numpy grid on flat grey on the CPU (mean and spread agree) and in `tests/gpu` on the card.
- `src/stratamodels/workers/film_grain.py`: the Boolean renderer takes `device` and dispatches to it.
- `src/stratamodels/workers/video.py`: the grain engine passes the model's `options.device` (never a request's) to the renderer.
- `src/stratamodels/models.toml`, `catalogue.toml`: **new** model `video-grain-gpu` (2 GB, `device = "cuda"`).
- `evals/specs/film-grain-look.toml`: two full-resolution Boolean candidates (`boolean-full-fine-4`, `boolean-full-medium-4`).
- `pyproject.toml`: `film_grain_torch.py` joins the coverage omit list (GPU stack, covered by `tests/gpu`).
- Review (CodeRabbit): the grain engine refuses a GPU device on a model registered with no VRAM (a job's options merge over the model's, and the scheduler runs such a model in its CPU lane), and the `tests/gpu` test loads the worker files by path instead of changing `sys.path`. CodeRabbit's second round (read in full this time, the outside-diff finding was in the review body): the grain engine reports the card's peak memory when its model's device is the card, instead of 0.0.

**One-shot code-review eval: which model and prompt finds the bugs in a diff (branch `claude/review-oneshot-eval`)**
Jonathan: rather than the agentic reviewer, first give a model the diff once and see whether it finds the bug, so many models and prompt variants compare cheaply, in strata-models' evals framework. The agentic back-test found 0 of 16 CodeRabbit Majors.
- `scripts/evals/review_oneshot.py`: **new**. Builds datasets `review-oneshot-full` and `review-oneshot-file` from CodeRabbit's Critical and Major comments on merged PRs (the diff at the commit it reviewed, numbered new-file lines).
- `src/stratamodels/evals/metrics.py`: **new** metrics `bug_recall`, `bug_file_recall` (ratio, higher) and `findings_n` (mean, lower); `review_findings` reads the answer tolerantly (fenced, bare list, malformed means no findings).
- `src/stratamodels/runtimes/presets/review-oneshot-v1..v4.md` and `.schema.json`: **new** prompts (plain, checklist, analysis first, high recall) and the findings schema.
- `evals/specs/review-oneshot.toml`, `review-oneshot-file.toml`: **new**. Role `text`; baseline Gemini 3.8 Flash with the plain prompt; prompts on Flash, the checklist prompt on Flash-Lite, Haiku and Sonnet (40 items) and three local models; guard `findings_n` at 3x.
- `tests/unit/test_eval_metrics.py`, `tests/unit/test_shipped_specs.py`: scoring (near, far, wrong file, failed, empty, unparseable), tolerant parsing, and that every preset a spec names exists and carries `{context}`.
- `docs/evals.md`: a section on it. Not run yet: the datasets are built on the machine that has the data folder.
- CodeRabbit's findings on #274, all real: reference bug lines come from `original_line` (and `original_start_line` for a range), the coordinates of the commit reviewed, not the line after later pushes; comments on deleted lines (side LEFT) are left out; the file sections are named by their `+++` path (a path may contain ' b/' or be quoted); a rate limit or server error on the compare call stops the build instead of leaving a shorter dataset; the item cap is on the numbered prompt (100,000 characters), and the `-small` datasets (36,000) hold what the local candidates (16k window, answers capped at 3,000 tokens) can read, named in their `items`; the four schemas close their objects (`additionalProperties: false`, which Claude's structured output needs). `tests/unit/test_review_oneshot_builder.py`: **new**.

**`colour-estimate`: a shot's colour fix from a few frames (branch `claude/colour-estimate`)**
Jonathan wants each shot neutralised before the project's look is laid on, on by default (strata-reels, colour work). Strata-reels has no image libraries and the design put the classical estimator here. A new role with no model: levels, white balance and a saturation lift, bounded, as the parameters of strata-python's `Grade`.
- `src/stratamodels/runtimes/colourestimate.py` (new): the runtime; `estimate` is pure. Constants are first guesses, marked UNMEASURED.
- `src/stratamodels/runtimes/__init__.py`, `models.toml`, `catalogue.toml`: runtime, role and model `colour-classic` (CPU, `vram_gb = 0`).
- `tests/unit/test_colour_estimate.py` (new): known casts, fade, dark shot, caps, `amount`, bars and borders, unreadable frames, bounds.
- `README.md`, `docs/progress.md`: the role and what is not measured.

**Correct the grain cap's comment (branch `claude/grain-cap-comment`, follow-up to #269)**
CodeRabbit's review of #269 had one finding in its body that I missed before merging: the comment on `_MAX_GRAINS` said a mean of 1.5 grains a cell at u = 0.9999 and 99 % of cells at four or fewer. The mean is 1.5 at u = 0.99; at 0.9999 it is 2.9, and 66 % of cells are at three or fewer. The cap's effect is small (about 0.001 to 0.003 in linear light in the highlights), so the cap stays and the comment now gives the right figures and the size of the bias.
- `src/stratamodels/workers/film_grain.py`: the comment only.

## 2026-12-07

**Four more Gemini API models: 3.6 Flash, 4 Hydrogen, 4 Neon, 4 Carbon**
Jonathan: "we should have access to far more gemini models". The AI Studio key lists them; only 3.8 Flash, 3.5 Flash-Lite and 4 Argon were registered. 3.6 Flash and Hydrogen try the free key first and then the paid one, like 3.8 Flash; Neon and Carbon have no free tier. Google may use free-tier prompts, so private pictures want a paid-only model. Neon and Carbon are group `large` (they need `allowLarge`). Argon is deprecated and Google routes it to Carbon from 2026-12-15.
- `src/stratamodels/models.toml`: the four models, with prices read 2026-12-07.
- `src/stratamodels/catalogue.toml`: an offer for each, with tier and size group.
- `tests/unit/test_groups.py`: their size groups.
- Deploy: they were first added on omarchy through `PUT /api/models/{key}`, so run `POST /api/registry/seed?follow=model:KEY` for each to make the rows follow `models.toml` again.

**`film-grain-look` eval: grain on the finished enhancement, three renderers (branch `claude/project-thread-ai6tzw`)**
Jonathan wants a subtle film grain as the last step of a reel, so a restored VHS tape reads as higher-definition film, and wants candidates compared before one is built into the render. Grain is not a model, so it gets no role: it is a CPU engine of the existing `video-enhance` worker that works on another candidate's finished output (`from`, as `video-refine` does), which lets the eval's blind judging, similarity ordering and readings apply unchanged. The winner is then ported into `strata_python.render` as a typed option; nothing in strata-python or reels changes yet.
- `src/stratamodels/workers/film_grain.py` **new**: `gauss` (white noise on luma, what ffmpeg's `noise` does), `shaped` (noise blurred to a grain size, scaled in linear light by the Boolean model's variance), `boolean` (Newson et al. 2017, pixel-wise Monte Carlo, written from the paper: Lesne et al.'s neural renderer is licensed for academic research only and is not used). Strength is the same unit (std in 0..255 on mid grey) for all three.
- `src/stratamodels/workers/video.py`: engine `grain` (params `sources` = one output, `grain = {method, strength, size, ...}`), a seed per frame, finished like any engine.
- `src/stratamodels/models.toml`, `catalogue.toml`: `video-grain` (group `small`). `evals/specs/film-grain-look.toml` **new**: an unjudged `source` (the enhancement), a `clean` baseline (the same engine at strength 0, so it gets the same re-encode) and six grains, all made from `source`, judged blind, `pairs = "all"`. The grain engine checks its settings before starting ffmpeg, owns both ffmpeg children in one cleanup scope and skips the tape's VapourSynth stage (CodeRabbit on #269).
- `tests/unit/test_film_grain.py` **new**, `tests/unit/test_video_worker.py`: the renderers' strength, bias, tone, size and determinism, and the engine's frame loop and refusals. `docs/evals.md`, `docs/progress.md`.

**Music recognition: ShazamIO is the default, with time to sit out rate limits**
Asked for by Jonathan after the first real run, on a home recording with one released song and the 30-query budget, on both the separated music stem and the full mix. ShazamIO named the song from 6 queries (the first was its 7th) with no wrong names; AudD named nothing, and matched only when a clip was slowed to cancel the 1.5% by which the song on the recording runs fast. AudD accepted the WAV the runtime sends. ShazamIO is slow: Shazam answers 429 and the library retries inside the call, so 13 of 58 clips took over the old 60 s timeout, which would have failed the whole job. A run with the longer timeout but no pause between clips still failed (one clip passed 600 s), so clips are now spaced.
- `src/stratamodels/models.toml`: role `music-recognise` uses `shazamio` (was `audd`); its `timeout_s` is 600 (was 60) and it has the new `pause_s` 15; `used_by` follows the default.
- `src/stratamodels/runtimes/musicrecognise.py`: model option `pause_s`, a wait between clips (0 when unset, so AudD is unchanged).
- Review (CodeRabbit, two Minor): `load` refuses a negative or non-finite `pause_s` (it would only have failed at the second query), with a test.
- Deploy: the default now needs the `recognise` worker venv; run `scripts/setup_worker_venv.sh recognise` on the host before the first default `music-recognise` job (jobs naming `audd` do not need it). Already built on omarchy.
- `tests/unit/test_music_recognise.py`: the pause falls between clips only.
- `docs/progress.md`: the figures.

**`gemini-4-argon-api` is tagged large, so it needs an `allowLarge` reason**
The allowLarge gate (#256) fires only for models the catalogue gives group `large`, and the paid Argon API model had no catalogue offer, so it had no group and a request for it went through unchecked (a review dry run used it). Corrects the claim that every large-class model needs a reason: only tagged ones did.
- `src/stratamodels/catalogue.toml`: **new** offer `gemini-api-4-argon` (tier 5, group `large`).
- `tests/unit/test_groups.py`: Argon API and Opus API are both group `large` in the real catalogue.

**A model with no size group is refused; every untagged model is now tagged**
Jonathan: reject untagged models so each has to be classified. 123 models had no group (specialists, embedders, whisper, the vectorise and video-enhance variants, `qwen3.5-9b-chat`, `gemini-3.5-flash-lite-api`...).
- `src/stratamodels/scheduler.py` (`_allow_large`): a request for a model with no group raises a `QueueError` that says to tag it.
- `src/stratamodels/catalogue.toml` (`[local]`): **new** entries, every one `small` except `pagebuild-opus-layout` (large: it drives Opus) and `doctr-sonnet-fix` (medium: a Sonnet call). Recorded eval outputs serve nothing and need none.
- `tests/unit/test_groups.py`: every registry model but a recording has a group, so a model added to `models.toml` fails here until it is tagged.

**vtracer 1.0 API in the vectorise runtime (PR #241)**
vtracer 1.0.0 removed `convert_raw_image_to_svg`, which failed the vectorise integration test. `vtracer_svg` now builds a `vtracer.Config(clustering=...)` and calls `convert_bytes`; same options as before.
- `src/stratamodels/runtimes/vectorise.py`: the call.
- `pyproject.toml`, `uv.lock`: vtracer 1.0.0 (dependabot).

**`gemini-3.8-flash-api` and `gemini-4-argon-api` get the `chat` role**
`gemini.py` already turns tools into function declarations and reads function calls back; the models lacked the role, so `/v1/chat/completions` refused them (since #254), and the PR reviewer could not use Gemini. Asked for by Jonathan.
- `src/stratamodels/models.toml`: the `chat` role on the two models.
- `src/stratamodels/runtimes/gemini.py`: a chat answer says `stop`/`length` (not `STOP`/`MAX_TOKENS`) and returns `cache_read` at the top level, where the chat endpoint reads it (CodeRabbit on #266).

**Qwen4-35B-A3B added as an eval candidate (`qwen4-35b-a3b-vl`); no role moves**
Released 2026-12-04. On the 12 GB card the UD-Q4_K_M quant loads in 11-28 s, holds 10.6 GB of VRAM with about 1 GB of private RAM (the rest is memory-mapped), and writes about 30 tokens/s (Qwen3.5-9B: 55), reading a 5.7k-token prompt at about 530 tokens/s (9B: 1900). Its built-in speculative head made no useful difference here, so it is off.
- `src/stratamodels/runtimes/llama.py`: a model may name its own llama.cpp `build` (`<models>/bin/llama/<build>/`), so an architecture newer than the common build does not move the other models; a split GGUF is fetched with all its parts.
- `src/stratamodels/models.toml`, `catalogue.toml`: the model, group `small`, capability `images`. Not on `chat`, so no job reaches it unasked.
- `runtimes/__init__.py`, `routing.py`: a model with its own build is callable only when that build is installed.
- Install: unpack llama.cpp b13046 (`ubuntu-cuda-12.8-x64`) into `<models>/bin/llama/b13046/`; the weights (36 GB) are fetched on first load.
- `tests/unit/test_llama.py`: the own build and the split files.

**Music recognition follow-up: bounded memory, the worker fallback, and no network in the unit suite (after #260)**
The review findings CodeRabbit raised after #260 merged, which Jonathan asked to be fixed in a follow-up.
- `src/stratamodels/runtimes/musicrecognise.py`: `music_blocks` works 60 s at a time (`CHUNK_BLOCKS`), so a two-hour track no longer holds its spectra at once (about 1.5 GB by estimate). The ShazamIO venv falls back to `worker` as `runtimes/worker.python_of` does, then to `recognise`; an explicit `venv` still wins. `listen` takes an optional `recognise` stand-in for the service, so the planner is tested in the unit suite without a network.
- Review on this PR (CodeRabbit, two Minor findings, both fixed): the missing-venv error names the folder `load` checked and says the setup script builds only its listed names; `listen` uses the supplied recogniser whenever it is not `None`, so a falsy callable is still called.
- `tests/unit/test_music_recognise.py`: no loopback server and no subprocess. The venv choice is tested for the default, a `worker` folder and an explicit `venv`.
- `tests/integration/test_music_recognise_runtime.py`: the HTTP cases moved here: AudD sends the token and the clip, a refusal (HTTP 500) is named, the query budget stops the planner over real HTTP. The ShazamIO failure uses a stand-in probe that exits 1, so it no longer depends on whether `shazamio` is installed.

**Music recognition: which song plays in a track, found by asking about the windows that hold the most music first**
Asked for by Jonathan for strata-reels: a whole track with music in it goes in, and the songs it names come out, without asking a service about every window of a two-hour tape. The track is cut into 0.1 s blocks, a block counts as music when it is loud and tonal, and 12 s windows every 6 s are queried in order of their music coverage, skipping any that overlaps a song already named, up to a budget of 30 queries. Two backends behind one role, so the eval can compare them: AudD (its standard endpoint, the key in `AUDD_API_TOKEN`) and ShazamIO (unofficial, in its own venv). Nothing is measured yet: this build machine has no AudD key and no route to either service, so the role's model is a provisional default (see `docs/progress.md`).
- `src/stratamodels/runtimes/musicrecognise.py`: **new**. Each service call gets one 12 s clip (the window cap is 12 s: ShazamIO signs 12 s and finds nothing from 15 s; AudD's standard endpoint is documented for short clips, its long-file mode is the enterprise endpoint, not used here). The runtime `music-recognise`: decoding (ffmpeg, mono 16 kHz), the music blocks (rms above -40 dBFS and spectral flatness of 100-4000 Hz under 0.25), windows, coverage, the priority order and the skip rule, the AudD call (standard library only, a multipart POST) and the ShazamIO call (one clip per process in the venv); a backend failure raises rather than answering "no music".
- `src/stratamodels/workers/shazam_probe.py`: **new**. One clip through ShazamIO, printing the song as JSON; a one-shot process so an unofficial client's failure costs one clip.
- `src/stratamodels/runtimes/__init__.py`: the runtime registered; `available()` reports a missing ffmpeg.
- `src/stratamodels/catalogue.toml`: backends `audd` and `shazamio`, kind `api`, `leaves = true`: a private track's clips are sent to these services, so routing never picks them for a private job (CodeRabbit, PR #260).
- `src/stratamodels/keys.py`: `audd` is `AUDD_API_TOKEN` (read from the environment or `secrets.env`, never printed).
- `src/stratamodels/models.toml`: role `music-recognise` (provisional model `audd`); models `audd` and `shazamio` (both `music-recognise`, options `backend`, `window_s`, `hop_s`, `min_coverage`, `max_queries`).
- `scripts/setup_worker_venv.sh`: the `recognise` venv (`shazamio`).
- `tests/unit/test_music_recognise.py`: **new**. Block flatness on tones, noise and silence; windows and coverage; priority order; the skip rule; the multipart body; AudD's answers (match, no match, refusal); AudD over real HTTP to a local server (token sent, HTTP 500 named); a missing key named at the job; load refusals.
- `tests/integration/test_music_recognise_runtime.py`: **new**. Real ffmpeg decode of a 60 s WAV (noise, then a 30 s chord, then noise), a local server that recognises only the chord: the chord is named with at most 30 queries and fewer than the 9 windows; a silent music stem names nothing.
- `README.md`: the roles table row for `music-recognise`.
- `docs/progress.md`: what is and is not measured, and what the eval needs.

**Model groups: ask for `small`, `medium` or `large`, and the service picks a model and falls back down the group**
Each cloud and local model is tagged with a power group, by its catalogue tier: small is Haiku class (tier 3 and under), medium is Sonnet class (tier 4), large is Opus class (tier 5). A job that names a group runs on the group's cheapest served model that takes what the job needs (pictures for the picture roles, audio for the audio roles, tools when the request sends any). If that model is out of capacity (a rate limit, a quota, a budget, an overloaded server, a model that is not served), the job goes back on the queue for the group's next model, and the failure is kept in its params as `tried`. A bad request (4xx other than 429, malformed input, an auth failure) fails the job at once, as before.
- `src/stratamodels/groups.py` (**new**): what a request needs, and which failures move on. Tested in `tests/unit/test_groups.py`.
- `src/stratamodels/catalogue.toml`: `group` on every tiered offer and local model, `capabilities` (tools on the Claude API offers; images and audio on the local vision models). `nim-nemotron-parse` has no tier and is left untagged.
- `src/stratamodels/routing.py`: `group_members` (served models of a group for a role, cheapest first: backend order, then price per call); `Offer.group` and `Offer.capabilities`, also in `options()`.
- `src/stratamodels/scheduler.py`: a group name is resolved at submit (`submit`, `submit_many`); `_next_in_group` requeues on a capacity error. A name that a registered model already has keeps meaning that model.
- `src/stratamodels/server/app.py`: `group_resolver` hands the scheduler the groups, with the GPU's card size and the runtimes that are available.
- `docs/routing.md`: the groups section.
- **Model config: each model's size group and capabilities are stored in the database and edited on a page.** The `model_config` table (migration `4c1e0a7b9d2f`) holds the size and the capabilities of every registry model, seeded from `catalogue.toml` and then kept as edited. `GET /api/model-config` lists them with the catalogue's tags; `PUT /api/model-config/{key}` changes one and refuses a size or capability the table does not take. Routing and the scheduler read the table on every job, so an edit applies to the next job. The page is `#/model-config`. `modelconfig.py`, `db/models.py`, `routing.py` (`model_tags`, the `config` override), `server/app.py`, `web/src/components/ModelConfigPage.tsx` (**new**), `web/tests/integration/ModelConfig.test.tsx` (**new**), `tests/unit/test_modelconfig.py` (**new**).
- **Gemini tool calling; large-class models need allowLarge; GLM 5.3 medium** (earlier entry, same PR).
- **Large-class models need a reason with the request.** A request to a `large` model (by name, by the `large` group, or through a variant of one) is refused unless it carries `allowLarge="<reason>"` (a non-empty string): a job, each job of a bulk call, the chat endpoint's `allowLarge` field. The reason is stored with the job for later validation and never reaches the runtime. (Jonathan, 2026-12-07.) **Breaking for callers that name a large model**: send `allowLarge`. `scheduler.py`, `server/app.py`, `tests/unit/test_groups.py`.
- **Gemini tool calling**: the `gemini-api` runtime sends a chat job's `tools` as `functionDeclarations` (the schema as `parametersJsonSchema`), `tool_choice` as `functionCallingConfig`, and returns the answer's function calls as the Claude runtime does (`tool_calls`, `stop_reason`, `resolved_model`). A tool result is sent back under the function's name, with Gemini 3's thought signature kept. The Gemini 3.8 Flash offers are tagged `tools`. `runtimes/gemini.py`, `catalogue.toml`, `tests/unit/test_gemini_tools.py` (**new**).
- **GLM 5.3 (OpenCode Go) is medium**, not large: Jonathan, 2026-12-07, Sonnet class.
- `routing.py`: the cost of an API offer reads the price table that applies now (`spend.price_now`); a price with `from` dates crashed the routing and groups reads.
**Multi-turn chat and function calling on `llama-server`, and a `qwen3.5-9b-chat` model for the PR reviewer**
So a local model can be tried as the reviewer. `llama.py` passes `messages`, `tools` and `tool_choice` to llama-server and returns `tool_calls` as the cloud runtimes do. `qwen3.5-9b-chat` is the existing 9B weights with a 64k context and `--jinja` (the model's tool template). Not run on a GPU here: it needs the review back-test before anyone relies on it.
- `src/stratamodels/runtimes/llama.py`: the chat branch of `request`, `_tool_calls`, an answer with only tool calls is not "empty".
- `src/stratamodels/models.toml`: `qwen3.5-9b-chat` (role `chat`).
- `tests/unit/test_llama.py`, `tests/unit/test_chat_endpoint.py`: tools sent as given, calls parsed; the chat-model runtimes list.

**Cloud APIs page: groupings of the calls by app, request size, model and day over a chosen period**
Asked for by Jonathan: see what the requests went out as, over a custom period, grouped by source, request size, model and similar. The ledger already held every call's app, model, tokens, cost, outcome and batch; the page only had the charts and the log. The counting is generic and went to strata-python (`groups`, PR #148) and the table to strata-react (`GroupTable`, PR #486); this repo keeps the model-specific parts (the size bands, which keys exist).
- `src/stratamodels/spend.py`: `GROUP_BY` (app, model, size, provider, sent, outcome, day), `SIZE` (request size in input tokens with cache: under 1k, 1k to 10k, 10k to 100k, 100k and over), `groups(rows, by)` counting calls, failures, tokens, cost and batch share per group. Sizes come out smallest first.
- `src/stratamodels/store.py`: `api_rows(since, until, ...)`, the ledger's columns for those groupings, filtered like `api_log`.
- `src/stratamodels/server/app.py`: `GET /api/spend/groups?by=app,model&since=&until=` (one or two keys; `days` back when no `since`; 400 for an unknown key or until before since).
- `web/src/components/CloudPage.tsx`: a Groups section with From and To dates and `GroupTable`; the choice is kept in the URL (`by`, `from`, `to`). `web/src/api.ts`: `spendGroups`, `SpendGroup`. `web/tests/utils/server.ts`: the handler. `web/tests/integration/Cloud.test.tsx`: the grouping and the dash for a call with no app.
- `tests/unit/test_spend.py`, `tests/unit/test_server.py`: the groupings over the ledger, the endpoint and its refusals.
- Pins: strata-python 0.5.6 (`groups`) in `pyproject.toml`, strata-react 2.3.6 (`GroupTable`) in `web/package.json`.

**Function calling and multi-turn chat for NVIDIA NIM models (`nim-nemotron-3.5-super-vl`, `nim-mistral-large-4` get the `chat` role)**
So the PR reviewer can run on a free model while the Claude budget is spent. NIM speaks the OpenAI dialect, so messages and tools pass through unchanged and the reply's tool calls come back in the result shape `claude.py` uses.
- `src/stratamodels/runtimes/nim.py`: `messages`/`tools`/`tool_choice` params; `tool_calls` (arguments parsed, bad JSON becomes `{}`), `stop_reason`, `resolved_model` in the result.
- `src/stratamodels/models.toml`: the `chat` role on the two models. Not yet checked against the live API: run a review on each before relying on them.
- `tests/unit/test_cloud_runtimes.py`: tools sent as given, calls parsed.

## 2026-12-06

**`/v1/chat/completions` refuses a model it cannot serve instead of answering with another**
An eval asked for `gemini-4-argon-api` (no chat role) and was silently answered by Claude Haiku, so its Gemini numbers were Haiku's. A named model that is unknown or has no chat role is now a 400 that lists the chat models; no model still means the role's default.
- `src/stratamodels/server/app.py`: the check and its message. **Breaking for callers that relied on the fallback**: name a chat model or none.
- `tests/unit/test_chat_endpoint.py`: a `fake-text` model without the chat role; both refusals are asserted.

**`music-analysis`: tempo, bars, key and loudness of a track, for strata-tunes' auto-DJ mixes**
strata-tunes joins uploaded tracks into one seamless mix, which needs each track's beat grid, bar lines, key, loudness and where its sound starts and ends. No role served that, so this adds one (signal processing, no trained weights, so tests run on synthetic tracks); the mixing arithmetic is `strata_python.mix`.
- `src/stratamodels/workers/music.py` **new**: spectral-flux onset strength in five bands (bass weighted most: with one broadband sum the tracker followed off-beat hats at half a beat's offset, found by the first test), tempo by autocorrelation with a preference for 120 BPM, Ellis's beat tracker, a straight-line beat grid where the track is steady (drum machines do not drift, so neither does the grid), the bar's first beat by kick energy, key by mean chroma against Krumhansl-Schmuckler as a Camelot code (null under 0.55 correlation), LUFS through ffmpeg's ebur128, energy and a per-second curve, sound bounds.
- `src/stratamodels/models.toml`: role `music-analysis`, model `music-classic` (venv-worker, `audio` venv, 0 VRAM).
- `tests/unit/test_music_worker.py` **new**: synthetic tracks at 100, 126 and 140 BPM (beats within 30 ms, bar lines on the loud kicks), A minor and C major chords, noise and silence, bad params. Not run: `tests/gpu` (no real-track eval yet; the eval against Beat This! on real music is the next step).
- `README.md`: role table row.
- **Beat This! (asked for by Jonathan the same day)**: `workers/music.py` engine `beat-this` (`T["tracker"]`, `from_tracker`): the learned tracker supplies beats and bar lines, which go through the same straight-grid rule as the classic ones; key, loudness and energy stay classic. `models.toml`: model `music-beat-this` (not the role's default until an eval on real tracks says so; `vram_gb` 0.6 is a guess and its checkpoint licence is not checked). `scripts/setup_worker_venv.sh music-beat-this` (`beat-this==1.1.0`, torch 2.8). Not run: the real model (no GPU or checkpoint here); the unit tests use a fake tracker and fake libraries.

## 2026-12-04

**`video-keep`: the local face arm of `video-enhance-vhs-refs` (KEEP, ECCV 2024)**
SVFR was probed off the 12 GB card conclusively (a single 16-frame window OOMs wanting ~2 GB more — the peak is
window-shaped, not clip-shaped, so neither shorter clips nor the #246 tiling pattern can bring it here), which
opened the question of what DOES fit: KEEP (NTU S-Lab, ECCV 2024) — Kalman feature propagation for video faces,
VQGAN-based (no diffusion), 0.63 GB of weights. Probed on the 3060 with the engine's own flags (2x, realesrgan
background, face upsampling): **10.86 GB peak / 172 s on a 2 s clip AND 10.04 GB peak / 663 s on an 8 s clip**
(both fit with ~1.5-2 GB spare; not monotonic at these sizes; KEEP stacks every face on the GPU in one tensor and
holds outputs till the end, `max_length` bounds model calls not those — lengths beyond the eval's 8 s would need
external chunking, `workers/tiling.py`'s pattern; face-only mode is 9.1 GB, the realesrgan background at 2x costs
the rest) — where SVFR does not fit at all. Blind (no identity references) and
single-track by design (`only_keep_largest` is hardcoded): the face its Kalman track holds is the one restored,
pasted back over a realesrgan-upscaled background; a clip with several faces gets its main face.
- `src/stratamodels/workers/video.py`: engine `keep` — `inference_keep.py` from `<models>/src/keep`, the work folder
  as `-o` (its result nests one folder deeper, which the engine output search now picks up), the prepared clip's
  own rate through `--save_video_fps` (the writer's 15 fps default would slow the result by half), `engine_cmd`
  taking the clip's fps.
- `models.toml`: `[models.video-keep]` (vram 11.0, measured 10.86 with the background upsampler; NTU S-Lab License 1.0:
  non-commercial, the family archive qualifies).
- `scripts/setup_worker_venv.sh`: recipe `keep` — recursive clone (the gmflow submodule), the repo's own pins
  (`huggingface_hub==0.25.1`: basicsr imports HfFolder, gone from newer releases; `diffusers==0.11.0`,
  `pydantic==2.10.6`), all weights from the GitHub release into `weights/` and `weights/facelib/`. No pip install
  from the repo: basicsr's setup.py imports torch at build time, and running from the folder finds the vendored
  `basicsr/` anyway.
- `evals/specs/video-enhance-vhs-refs.toml`: candidate `keep` on the six clips with a face region (01 and 08 hold
  nothing for it) — `eval run video-enhance-vhs-refs --candidate keep` runs it alone, leaving the recorded LTX
  candidates untouched until their Colab outputs are home.
- `tests/unit/test_video_worker.py`: the keep engine's command (the fps flag, the store_true face_upsample, args
  merged over defaults) and `engine_cmd`'s new fps parameter.

**The P3 specialist engines served: `vectorise-hatch`, `vectorise-strokes`, `vectorise-hybrid` on the vectorise role and over MCP**
P4's seam: the deterministic backends the harness arms have to beat are now callable the way the architecture requires — as engines of the `vectorise` runtime, reachable through `vectorise_image` over `POST /mcp` (Keel agents call them; strata-agent hosts no domain tools), and as candidates of `vectorise-plates`.
- `src/stratamodels/runtimes/vectorise.py`: engines `hatch-field`, `width-strokes`, `hybrid-select` dispatching to `evals/engraving_specialists.py` (imported at call time; they trace at the picture's own pixels, so the `scale` knob stays potrace's), and their acceptance knobs (`min_component_px`, `hatch_min_lines`, `stroke_accept_iou`, `select_tol`) added to the runtime's params.
- `src/stratamodels/models.toml`: one model per engine, CPU-only, `roles = ["vectorise"]`; the role's chosen model is unchanged (an eval decides that, not this change).
- `evals/specs/vectorise-plates.toml`: candidates `hatch`, `strokes`, `hybrid` — the deterministic baseline beside the tracers and the LLM arms, so the blind judge and the vec_* metrics can say what the specialists are worth on the books' own plates.
- `tests/unit/test_vectorise_runtime.py`: the engines draw their structure and trace the remainder (potrace faked with the suite's `boxes`), accept their knobs, reject unknown ones, and invent nothing on a plain plate.

## 2026-12-03

**Review fixes (cubic on #244): two bugs in #234's OpenCode call, the hybrid's exact winner, one-sided residuals**
Every point from the AI review, taken — the OpenCode half against #234's merged implementation, which superseded this branch's own OpenCode commit and carried two of the same defects:
- `src/stratamodels/evals/cloud.py`: a run's usage is the **sum** of its `step_finish` events (#234 was reporting only the last step's tokens and cost on a multi-step run); the phantom `["-"]` argument is gone — `opencode run` has no stdin sentinel, the piped message *is* the prompt (that `-` was codex's convention; verified against `opencode run --help`). #234's read-only guard and schema-in-the-prompt are kept as merged.
- `src/stratamodels/evals/engraving_specialists.py`: `hybrid_svg` now emits exactly the candidate that won the measured comparison — a hatch pick emits that one family (not every family touching the component), and a strokes pick keeps the family lines it was scored with — so the final SVG is never more than what its fidelity and node counts were measured on. Re-measured: the benchmark table is unchanged.
- `src/stratamodels/evals/engraving_metrics.py`: `_dt` on an empty mask is all-infinity (a one-sided residual can no longer read as near opposing ink that does not exist).
- `scripts/evals/engraving_specialists.py`: `--synthetic-only` summarises both synthetic groups (clean *and* degraded), as the Phase 2 script does.
- `src/stratamodels/models.toml`, `src/stratamodels/catalogue.toml`: Nemotron serves `write` as the routing docs say it does; the OpenCode backend sits at order 1 with the other free-but-limited backends, not beside codex's kept-in-reserve allowance.
- `docs/routing.md`, `scripts/evals/record_cloud.py`: the allowance claim is exact (the Go windows are readable through OpenCode's own server; a free-model call carries no readable allowance and fails on the CLI's own quota answer), and the record script's role guide names the third CLI.
- `tests/unit/test_record_cloud.py`, `tests/integration/test_subscription_cli.py`, `tests/unit/test_engraving_specialists.py`, `tests/integration/test_engraving_specialists.py`: the multi-step usage sum and no `-` (in #234's event-stream test and its stand-in-CLI integration test alike), the skeleton-is-a-subset assertion, pixel counts (not stroke counts) in the soup check, no `sys.path` hack (the package is installed), and the traced remainder asserted by potrace's own `fill="#000000"`.
- `docs/evals.md`, `docs/progress.md`: the fallback is a native-pixel trace, not "the tuned baseline"; `parallel-hatch-curved`'s tracer count is the measured 122, not "thousands"; the dev split is 3 archetypes × clean+degraded; the prose's 0.999 matches the table's 1.000 for potrace-default.

**Phase 3 specialist candidates: hatch families, width-aware strokes, and the measured deterministic selection baseline**
The engraving programme's §12.5 step: hatch/width/topology candidate tools benchmarked on the dev splits beside the tuned tracers, each isolated with graceful fallback, so P4 can ask whether an agent earns its turns over the deterministic controller.
- `src/stratamodels/evals/engraving_specialists.py` **new**: `hatch_svg` (globally-clustered regular families, curved measured-width centrelines in per-family `<g>`s), `strokes_svg` (junction-split, collinear-merged centrelines with measured widths), `hybrid_svg` (per-component measured selection: fidelity within tolerance, then fewest nodes — the controller an agent has to beat), with strata-agent's fitters ported and upgraded (global family clustering, curvature-preserving cubics, junction-pairing that survives dense cross-hatch).
- `src/stratamodels/evals/engraving_metrics.py`: `residual_report`, the §13.1 classes (explained boundary, incidental noise, missing structure, excess geometry, ambiguous) per connected component — why two equal-F1 candidates differ.
- `scripts/evals/engraving_specialists.py` **new**: the dev benchmark (synthetic dev + engraving-dev crops, native resolution, residual columns) writing `specialists.jsonl` + a summary table.
- `tests/unit/test_engraving_specialists.py` **new** (geometry, clustering, selection, residuals; potrace faked), `tests/integration/test_engraving_specialists.py` **new** (real potrace fallback, end-to-end on the parallel-hatch archetype).
- `pyproject.toml`: both eval modules onto the strict-type ratchet.
- `docs/evals.md`: "The engraving programme: corpus, native metrics, specialist candidates (P1–P3)"; `docs/progress.md`: the measured dev benchmark (hybrid-select holds potrace-default's fidelity, 0.999 against its 1.000, at 43% fewer gzipped bytes and zero unexplained residuals; the hatch family draws in 68 nodes where the tracer needs 122).

**The P1 and P2 entries, added after their merges (#229, #231)**
- `src/stratamodels/evals/engraving_corpus.py`, `scripts/evals/engraving_corpus.py` **#229**: the P1 corpus — schema v1 manifests with rights, evaluator-only separation (`strip_evaluator_only`, `verify_no_leakage`), grouped dev/test splits with the Punch & Judy pilots pinned to dev, native crops, and the deterministic Synthetic-Geometry suite (6 archetypes × clean/degraded, exact ground truth).
- `src/stratamodels/evals/engraving_metrics.py`, `scripts/evals/engraving_baselines.py` **#231**: the P2 native-resolution metrics (missing/extra ink apart, chamfer, p95, ink ratio, 4x enlargement, bytes/nodes) and the tuned Potrace/VTracer baselines the specialists are measured against.

**OpenCode as a third subscription CLI (`opencode-cli`: the free models and the Go plan)**
Jonathan, 2026-12-03: OpenCode's free models (and later the Go plan) should stand in evals and serve roles beside agy and codex, called only through the vendor's own CLI.
- `src/stratamodels/models.toml`: added `deepseek-v4.1-flash-free-opencode` (text-only), `nemotron-3.5-super-vl-free-opencode` (pictures; also `ocr` as an eval candidate) and `glm-5.3-opencode-go` (Go's flagship, text only; `min_left = 0.10` keeps a tenth of every Go window) on runtime `opencode-cli`.
- `src/stratamodels/catalogue.toml`: added the `opencode` backend (order 2, freely) and an offer per model, price 0.
- `src/stratamodels/runtimes/subscription.py`, `src/stratamodels/runtimes/__init__.py`: `opencode-cli` in `CLIS`/`MIN_LEFT` and the available-names check.
- `src/stratamodels/routing.py`: `SUBSCRIPTION_RUNTIMES` maps `opencode-cli` to the `opencode` backend.
- `src/stratamodels/evals/cloud.py`: `call_opencode` (`opencode run --archived --format json --agent plan`, prompt on stdin, pictures with `--file`, JSON event stream read for the answer and token usage) and `usage_opencode` (the Go rolling/weekly/monthly windows from `opencode api GET /api/experimental/usage/limits`, no model call or API key; `opencode stats` is local token history, not the plan). A schema call spells the schema out in the prompt (opencode has no `--output-schema`) and extracts the fenced JSON with `parse_json`, so like codex and agy the answer text is bare JSON.
- `scripts/evals/record_cloud.py`: `opencode` beside `agy`/`codex`.
- `tests/unit/test_record_cloud.py`: the event stream, the CLI's argument shape, key-free environment, and quota/error paths. `tests/unit/test_subscription_runtime.py`: the shipped-models test knows the third runtime.
- `README.md`, `docs/routing.md`: the three plans, their reserves and what each needs on the service's PATH.

**Evals: the writing pilot's Gemini judge uses the paid key (branch `claude/project-thread-l0qkez`)**
Jonathan: "Use Gemini pay key". The `gemini-flash` judge went through agy, whose allowance ran out, so it had judged none of the pilot's pairs.
- `evals/specs/writing-pilot-like.toml`: `gemini-flash` runs on `gemini-3.8-flash-api` through the queue (free key, then the paid one) instead of `cli = "agy"`.

**`video-enhance-vhs-refs`: reference-guided video restorers against SeedVR2-3B, with the Colab arms prepared**
The next question after `video-enhance-vhs` (whose answer was SeedVR2-3B, adopted over plain lanczos): does the purpose-built archive restorer beat SeedVR2-3B on the same clips, judged blind? LTX-2.5-22b IC-LoRA Restore (Lightricks 2026-09, its card's settings: 4:3 canvas 1440x1088, 960x544 tiles, 97-frame windows) needs ~70 GB of bf16 weights and runs on Colab — decided with Jonathan 2026-12-03: sibling spec (the first experiment stays as it ran), the family clips may go to Colab (deleted from Drive afterwards), and a Colab-only winner means the archive's restore pass runs through the notebook, not a role switch. SVFR (CVPR 2025, SVD-based video face restoration) was probed locally first: the first 16-frame pass fits (~9.3 GB), the identity-conditioned pass needs ~2 GB more than the 3060's 11.67 GiB even with the unused CLIP encoder off the card — upstream's 16 GB recommendation is honest, so it became the notebook's third arm instead of a local candidate.
- `evals/specs/video-enhance-vhs-refs.toml` **new**: baseline `seedvr2-3b` (its outputs cached from the first eval: same role, model, params and items, so nothing reruns), `primary = "judged"`, `min_effect = 0.1`, and a loud note that a recorded candidate fails (and caches the failure) unless its JSONL exists — run only after the Colab outputs are ingested.
- `models.toml`: `video-ltx25-restore-recorded`, `video-ltx25-restore-ref-recorded` (`recorded` runtime, `by = "path"`, LTX-2.x Community License: free for personal use).
- `scripts/evals/colab_restore_pack.py` **new**: the upload pack — every clip prepared exactly as the worker prepares it (FFV1 + an h264 twin), and the face clips' people's C4 references (`POST /api/identities/{id}/references`, d17, Xmas 1989): face-tracks through the service, group-tracks for who is in the clip, crops at 512 px, the manifest recording capture type and age gap (within this archive every era-matched reference is a VHS frame: identity material, not extra sharpness).
- `scripts/evals/colab/ltx25-restore-colab.ipynb` **new**: pinned ComfyUI + ComfyUI-LTXVideo, the validated API prompt embedded, per-clip checkpointing to Drive (arm 1 plain restore, arm 2 restore + the card's reference image on a grey canvas, arm 3 SVFR face crops with its chosen crop box saved), int8 weights on a 40 GB card and bf16 on 80 GB, real seconds and peak VRAM into `manifest.jsonl`.
- `scripts/evals/comfy_workflow_api.py` **new**: ComfyUI's UI workflow format (subgraphs and all) to the API format `POST /prompt` takes — Lightricks ships only the UI format and the frontend, not the server, expands subgraphs. Widget slots are aligned by the class's own INPUT_TYPES (imported from the clones, the same call the server makes), boundary widget values inject into inner nodes, a wired widget keeps a stale value that the link beats, reroutes collapse and instance outputs rewire. The resulting prompt validates against a live ComfyUI with nothing but missing-weight complaints.
- `scripts/evals/colab_ingest.py` **new**: the Drive outputs home again as `recorded` candidates — the eval's own finish (lanczos 1440x1080, x264 crf 14, the source's audio), the worker's own `extras`/`quality` for the Judge tab's crops and readings, Colab's seconds and peak VRAM in `seconds`/`peak_vram_mb`.
- `tests/unit/test_comfy_workflow_api.py` **new**: the converter's rules on a synthetic subgraph (boundary fan-out, widget injection, output rewiring, reroutes, grouped names, CAG slot skipping).

**`face-restore-vhs-packs`: generated 5-pose packs against real VHS stills, directly on raw VHS**
The entry for #233, merged without one. On RAW VHS face crops (no SeedVR2 pre-generation), do generated reference packs beat real raw VHS stills or mixed refs in ReF-LDM without drifting from the tape?
- `evals/specs/face-restore-vhs-packs.toml` **new**, `scripts/evals/face_restore_vhs_packs_dataset.py` **new**: local-only dataset builder (`face-restore-vhs-packs-archive`; outputs under gitignored `data/evals/`, anonymous `p<id>` tags) comparing `raw_vhs`, `pack` (a complete pack's five poses, its cached pictures named by pack id so a newer pack never reuses an older one's) and `mix` conditioning pools; baseline `c5-blend-raw`.
- `src/stratamodels/workers/face_restore_ref.py`: `ref_mode`/`ref_sets` (pick a named reference pool per candidate) and `blend` (mix the restoration with the degraded input, validated before the model runs so a bad value is a `ParamError`, not a failed inference).
- `tests/unit/test_face_restore_ref_worker.py`: the new params' validation and the blend path.

## 2026-12-02

**Adopt VectorGym `VG-Sketch` evals and add `render_and_score_svg` + `judge_svg` MCP tools**
Adopts `ServiceNow/VectorGym` (`arXiv:2603.29852v1`, Apache 2.0) as a logical Sketch-to-SVG benchmark and exposes inference-time Rendering Feedback (RLRF) and VectorGym's 0-5 `VLMAJ` rubric over `POST /mcp`.
- `scripts/evals/vectorgym_sketch.py` **new**, `evals/specs/vectorgym-sketch.toml` **new**: stratified dataset builder (`Digital`, `Manual`, `Digital_Colorful Sketch`, `Manual_Colorful_Sketch`) and eval spec for logical vectorisation.
- `src/stratamodels/server/mcp_svg.py` **new**, `src/stratamodels/server/mcp.py`: added `render_and_score_svg` (pure-vector validation blocking `<image>` cheats, 1x-4x enlargement rendering, logical primitive counts, `evals.vector` scoring, and side-by-side comparison PNGs) and `judge_svg` (Scheduler-backed MCP Task applying VectorGym's 0-5 `VLMAJ` rubric).
- `tests/unit/test_mcp_endpoint.py`: added `test_mcp_render_and_score_svg_and_judge_svg` (7/7 passing).

**Evals: the written-voice pilot gains long replies (branch `claude/project-thread-l0qkez`)**
Jonathan wants the pilot to test his longer, semi-formal writing; strata-voice adds a fourth medium of replies of 100 words or more, so the
`writing-pilot` dataset grows from 30 items to 40 and each experiment by 70 pairs. Nothing a result key reads changes, so no verdict is lost.
- `evals/specs/writing-pilot-like.toml`, `writing-pilot-send.toml`: the dataset comment says what it holds now.
- `docs/evals.md`: the long replies, their `medium`/`form` tags.

**Expose `ocr_image` and `describe_image` over `POST /mcp` (MCP Tasks)**
Adds `ocr_image` (role `ocr`, default `tesseract-eng`, with optional `clean`/`lang`/`psm` and 8 KB text truncation) and `describe_image` (role `vision-language`, default `qwen3.5-9b-vl`) to the Streamable HTTP MCP server with `task_support="optional"` backed by `Scheduler` jobs so `strata-agent` can run OCR and local VLM inspection over MCP without hosting model runtimes.
- `src/stratamodels/server/mcp.py`: extracted shared `_parse_image_role_args()` / `_role_sync()` / `_role_start_task()` helpers and registered `ocr_image` and `describe_image`.
- `tests/unit/test_mcp_endpoint.py`: added `test_mcp_ocr_image_and_describe_image` covering sync, MCP Task polling, text truncation, validation errors, and `QueueError`.

**`GET /api/roles/{role}/models`: the models an app can pick for a role (branch `claude/project-thread-t3xqoh`)**
Jonathan: strata-voice's writer should offer a choice of model, and strata-models should have an endpoint listing them. `/api/route/{role}` already ranks every way to serve a role, but with costs, allowances and eval evidence an app's picker does not need.
- `src/stratamodels/server/app.py`: the endpoint answers `{role, current, models: [{key, name, backend, kind, tier, leaves, current}]}`, only the models a job can name by `model=` and that are callable here now (`routing.options`, recorded eval stand-ins and unregistered offers left out); `leaves` says whether the inputs leave this machine; an unknown role is 404. Listed in the module's API summary.
- `tests/unit/test_server.py`.

**Migrate `POST /mcp` onto `strata_python.mcp.McpServer` (MCP `2026-07-28` + Tasks)**
Migrates the Streamable HTTP MCP endpoint to the shared `strata_python.mcp.McpServer` implementation and exposes long-running `vectorise_image` and `classify_image_kind` jobs as durable MCP Tasks (`io.modelcontextprotocol/tasks`) backed 1-to-1 by `Scheduler` jobs (`job-<id>`), supporting `tasks/get`, `tasks/result`, `tasks/list`, and `tasks/cancel` without holding open HTTP requests during slow GPU runs.
- `src/stratamodels/server/mcp.py`: replaced local JSON-RPC/Origin/Content-Type boilerplate with `strata_python.mcp.McpServer`, declared `task_support="forbidden"` on `list_models` and `task_support="optional"` on `vectorise_image` and `classify_image_kind`, and mapped MCP Task handles directly onto `Scheduler` jobs.
- `tests/unit/test_mcp_endpoint.py`: updated protocol assertions for MCP `2026-07-28` (`resultType: "complete"` / `"task"`) and added end-to-end tests for Scheduler-backed MCP Tasks (`tasks/get`, `tasks/result`, `tasks/list`, `tasks/cancel`, and `QueueError` handling).
- `pyproject.toml`: bumped `strata-python` to `>=0.4.0,<0.5`.

**Speaker embedding eval & upgrade: TitaNet-Large and WeSpeaker ResNet34-LM (`speaker-embedding`, branch `speaker-id`)**
Extends `workers/speaker.py` to support `nvidia/speakerverification_en_titanet_large` (192-d, venv `diarize-nemo`) and `pyannote/wespeaker-voxceleb-resnet34-LM` (256-d, venv `diarize-pyannote`) alongside `ecapa-voxceleb`. On a 40-speaker benchmark across clean, VHS, short 1.5 s turns, music+SFX mixes, and BandIt v2 separated speech stems, `titanet-large` cuts EER 13× on separated speech (0.38% EER, 100% Top-1 vs 5.00% / 90% for ECAPA and WeSpeaker) and is promoted to default for `[roles.speaker-embedding]`.
- `src/stratamodels/workers/speaker.py`, `src/stratamodels/models.toml`, `docs/evals.md`, `tests/unit/test_speaker_worker.py`.

**Role `separate-speech` (TIGER-speech, MossFormer2-SS-16K, SepFormer WHAMR/WSJ0) and `separate-speech-mix` eval (branch `separate-speech`)**
Adds Stage 2 overlapping-speaker separation (24-bit 16 kHz mono FLACs) reusing existing worker venvs (`separate-tiger`, `clearvoice`, `speaker`, `audio`). On `separate-speech-mix` (40 clean & +10 dB noisy 2-speaker overlaps), `tiger-speech` wins overall (+11.95 dB PIT SI-SDR over time-masking, 14.28 dB clean, 10.09 dB min-speaker, 0.10× RTF, 0.28 GB VRAM), while `mossformer2-ss-16k` wins on noisy overlaps (10.19 dB vs 8.86 dB) with -43.5 dB crosstalk rejection. Also verified that `nemotron-3-diarization` achieves far lower DER on raw mixes (13.75%, 0.11% confusion) than on separated speech stems (23.91%), so `diarize` and `separate-audio` should run in parallel on the raw soundtrack.
- `src/stratamodels/workers/separate_speech.py` **new**, `src/stratamodels/models.toml`, `client/strata_models_client/__init__.py`: `[roles.separate-speech]` (default `tiger-speech`), 5 model entries, `separate_speech()` client helper.
- `src/stratamodels/evals/metrics.py`, `scripts/evals/separate_speech_mix.py` **new**, `evals/specs/separate-speech-mix.toml` **new**, `docs/evals.md`, `README.md`: PIT SI-SDR / SI-SDRi / min-speaker / crosstalk metrics + eval builder and results.
- `tests/unit/test_separate_speech_{worker,metrics}.py` **new**, `tests/integration/test_separate_speech.py` **new**.

**Role `separate-audio` (TIGER-DnR, BandIt v2, Demucs+DFN3, MossFormer2-SE) and `separate-audio-mix` eval (branch `separate-audio`)**
Splits any audio/video soundtrack into lossless 24-bit 48 kHz mono FLAC stems (`speech`, `music`, `sfx`, `residual` with ~119.4 dB reconstruction SNR) for downstream diarization, speaker ID, and multi-track remixing in `strata-reels` and `strata-360`. On `separate-audio-mix` (36 clean/VHS items from LibriSpeech + MUSDB18 instrumental + ESC-50), BandIt v2 (`bandit-v2-eng` 11.82 dB, `bandit-v2-multi` 11.67 dB clean mean SI-SDR) beats `tiger-dnr` (10.24 dB) on speech (+2.0–2.2 dB), music (+2.4–2.5 dB), speech leakage into SFX (-3.1 to -4.5 dB), and speed (1.6× faster); `demucs-dfn3` (5.73 dB) and `mossformer2-sep` (-6.20 dB) both leak +17–19 dB more speech into SFX.
- `src/stratamodels/workers/separate_audio.py` **new**: venv-worker serving `tiger`, `bandit`, `demucs-dfn3`, and `mossformer2` engines.
- `scripts/setup_worker_venv.sh`, `src/stratamodels/models.toml`, `client/strata_models_client/__init__.py`: `separate-tiger`, `separate-bandit`, `separate-demucs` venv recipes; `[roles.separate-audio]` (default `bandit-v2-multi`); `separate_audio()` client helper.
- `src/stratamodels/evals/metrics.py`, `scripts/evals/separate_audio_mix.py` **new**, `evals/specs/separate-audio-mix.toml` **new**, `docs/evals.md`, `README.md`: per-stem SI-SDR, speech leakage, reconstruction SNR, and RTF metrics + synthetic 3-stem eval builder and results.
- `tests/unit/test_separate_audio_{worker,metrics,builder}.py` **new**, `tests/integration/test_separate_audio.py` **new**.

## 2026-12-01

**Phase 2: `POST /api/faces/estimate-ages` and `Guess ages` UI on `PersonPage` (branch `faces-estimate-ages`)**
Wires the F7-winning `mivolo-v2` age model into the face store and `/faces/people/:id` so undated faces can be estimated in batch and grouped into age bands for bulk confirmation; also bumps `strata-react` to `2.1.23` (compact `YYYYMMDD`/`YYYYMM` DOB input without hyphens).
- `src/stratamodels/workers/face_age.py`: batch `items` mode decoding each distinct image once.
- `src/stratamodels/faces/store.py`, `faces/api.py`: `faces_missing_age()`, shared `_resolve_face_crop_item()` helper, and `POST /api/faces/estimate-ages`.
- `web/src/faces.ts`, `web/src/components/PersonPage.tsx`, `web/package.json`: `Guess ages (N)` button for undated faces, `Guess age` in `BulkBar`, and `strata-react@2.1.23`.
- `tests/unit/test_face_age_worker.py`, `tests/unit/test_faces_api.py`, `web/tests/integration/Faces.test.tsx`.


**HTTP push endpoints for external app eval datasets and recorded outputs (branch `feat/evals-http-push`)**
Lets external apps (`strata-agent`, `strata-voice`, `strata-scan`, etc.) publish versioned eval datasets and pre-computed / multi-turn candidate outputs over HTTP without touching `<data>/` or `models.toml`, immediately unlocking paired stats, Markdown write-ups, and blind judging.
- `src/stratamodels/evals/core.py`: added `save_dataset()` (safe-name and item validation backed by `write_dataset`) and `record_outputs()` (upserting `EvalResult` rows keyed by `result_key`).
- `src/stratamodels/evals/api.py`: added `PUT /api/evals/datasets/{name}` and `PUT /api/evals/{name}/outputs/{candidate}` with automatic summary refresh.
- `tests/unit/test_eval_api.py`, `docs/evals.md`.

**Role `face-age` (MiVOLO v2, FAHR-FaceAge, InsightFace genderage) and F7 age-estimation eval (branch `face-age-eval`)**
Implements visual-research F7 / D9 dedicated chronological facial age estimation and benchmarks three open-weight models on local archive faces with DOB + capture dates (digital + Xmas 1989 VHS): `mivolo-v2` wins across every age band, source, and face size (`3.15–3.17 y` MAE vs `6.26–6.36 y` FAHR-FaceAge and `13.43 y` InsightFace genderage).
- `src/stratamodels/workers/face_age.py` **new**: venv-worker serving `insightface`, `fahr`, and `mivolo` engines with optional 5-pass TTA spread (`age_std`) and estimated upper-body crop (`use_body`).
- `scripts/setup_worker_venv.sh`, `src/stratamodels/models.toml`: `face-age` venv recipe, `[roles.face-age]` (default `mivolo-v2`), `[models.insightface-genderage]`, `[models.fahr-faceage]`, `[models.mivolo-v2]`.
- `src/stratamodels/evals/metrics.py`, `evals/specs/face-age.toml` **new**, `scripts/evals/face_age_dataset.py` **new**: F7 metrics (`age_mae`, `age_abs_bias`, `age_within_3`, `age_within_5`, `age_tta_std`), eval spec, and local stratified dataset builder.
- `tests/unit/test_face_age_worker.py` **new**, `tests/gpu/test_real_runtimes.py`.

**Bump `strata-react` to `2.1.22` for `PartialDateField` keyboard input fix (branch `bump-strata-react-2-1-22`)**
Upgrades `web/` from `strata-react@2.1.19` to `2.1.22`, picking up the removal of `inputMode="numeric"` on `PartialDateField` so mobile keyboards can enter hyphens (`YYYY-MM`, `YYYY-MM-DD`).
- `web/package.json`, `web/package-lock.json`, `src/stratamodels/server/static/`.

**Faces DOB quick entry, age-band/decade grouping and bulk age confirmation (branch `faces-dob-age-ui`)**
Phase 1 of longitudinal age management: makes entering birth dates fast on `/faces` and adds append-only per-face age assertions (`human` or `model`) plus age-band / decade grouping and bulk age confirmation on `/faces/people/:id`.
- `src/stratamodels/db/models.py`, `migrations/20261201_7bf350176ce7_face_age_assertions.py` **new**: append-only `face_age_assertions` table.
- `src/stratamodels/faces/store.py`, `faces/api.py`: `set_face_ages()`, `POST /api/faces/ages`, and enriched `faces_of` (`taken_at`, `taken_precision`, `capture_type`, `age_years`, `age_source`, `age_model`, `implied_age_years`, `effective_age_years`, `age_band`).
- `web/src/faces.ts`, `web/src/components/FacesPage.tsx`, `web/src/components/PersonPage.tsx`: `Born` & `Relatives` columns, "Missing DOB only" filter, inline `Set DOB` editor using `PartialDateField`, `Group faces by` (`Best detected` / `Age band` / `Decade`), tile age/year captions, and bulk `Confirm age` in `BulkBar`.
- `pyproject.toml`, `uv.lock`: bump `strata-python>=0.2.39,<0.3`.
- `tests/unit/test_faces_api.py`, `web/tests/integration/Faces.test.tsx`.

**Fix `faces_missing_embedding` Postgres bind-parameter limit on large archives (branch `fix-backfill-pg-params`)**
On archives with >65,535 faces, `faces_missing_embedding` passed every face ID into `_current(s, face_ids)` and exceeded Postgres's 65,535 bind-parameter limit.
- `src/stratamodels/faces/store.py`: compute status from `_current(s)` and query chunked IDs up to `limit` (and apply SQL `.limit(cap)` when `status is None`).

**C4 reference selector (`POST /api/identities/{id}/references`), `face-restore-ref` (ReF-LDM) and evals F14/F15 (branch `face-restore-ref`)**
Milestone 5 of longitudinal face composition (`visual-research/design/faces/system.md` D15–D17, D24–D25; `experiments.md` F14, F15): adds verified, consent-checked, event-deduplicated reference selection ranked by AdaFace quality `norm` × native `iod_px` × age kernel × pose diversity, the `face-restore-ref` ReF-LDM + C5-blend worker emitting D15 evidence masks and D24 C2PA provenance sidecars, and evals F14/F15.
- `src/stratamodels/faces/select.py` **new**, `faces/api.py`: `select_references()` and `POST /api/identities/{id}/references`.
- `src/stratamodels/workers/face_restore_ref.py` **new**: venv-worker serving `ref-ldm` and `c5-blend` with `compute_evidence_mask` and `write_provenance_sidecar`.
- `scripts/setup_worker_venv.sh`, `src/stratamodels/models.toml`, `README.md`: `face-restore-ref` venv recipe, `[roles.face-restore-ref]`, `[models.ref-ldm]`, `[models.face-restore-c5-blend]`.
- `evals/specs/face-restore-ref.toml` **new** (F14), `evals/specs/face-restore-sibling.toml` **new** (F15).
- `tests/unit/test_face_select.py` **new**, `tests/unit/test_face_restore_ref_worker.py` **new**, `tests/gpu/test_real_runtimes.py`.

**Role `face-restore-blind` (C0 classical + C1 CodeFormer / GFPGAN v1.4) and eval F13 (branch `face-restore-blind`)**
Milestone 4 of longitudinal face composition (`visual-research/design/faces/system.md` D15, D16, D25; `experiments.md` F13): adds honest C0 observed baselines (`passthrough`, `lanczos`, `denoise`) and C1 blind generative comparators (`codeformer` across fidelity `w` ∈ [0, 1], `gfpgan-v14`) with strict D15 `evidence_class` tagging (`observed` vs `synthesised`) and the F13 drift eval spec.
- `src/stratamodels/workers/face_restore.py` **new**: venv-worker serving `classical`, `codeformer` and `gfpgan` engines.
- `scripts/setup_worker_venv.sh`: `face-restore-blind` venv recipe (pinned `sczhou/CodeFormer`, `codeformer.pth`, `GFPGANv1.4.pth`).
- `src/stratamodels/models.toml`: `[roles.face-restore-blind]` (defaults to C0 `face-restore-lanczos` until F13 decides) and `[models.face-restore-lanczos]`, `[models.codeformer]`, `[models.gfpgan-v14]`.
- `evals/specs/face-restore-blind.toml` **new**: F13 eval comparing C0 baselines, CodeFormer `w` sweep and GFPGAN v1.4 scored with `face-judge` D23 identity metrics.
- `pyproject.toml`, `uv.lock`: bump `strata-python>=0.2.38,<0.3`.
- `tests/unit/test_face_restore_worker.py` **new**, `tests/gpu/test_real_runtimes.py`.

**WP0 face-restoration oracle dataset builder (`scripts/evals/face_oracle.py`, branch `face-oracle-builder`)**
Milestone 3 of longitudinal face composition (`visual-research/design/faces/experiments.md` Common Rules, F13–F15): adds a local-only oracle test-set builder for `strata-reels` people, with per-person readiness reporting and event-disjoint synthetic-VHS (`x4`/`x8`/`x16`) and real-VHS dataset export under gitignored `data/evals/`.
- `scripts/evals/face_oracle.py` **new**: `readiness` and `build` subcommands; deterministic VHS degradation (`degrade_crop`), event-disjoint target/reference splitting (`split_targets_and_references`), `consent.allow_compose` enforcement, anonymous `p<id>` dataset tags, and optional `face-judge` embedding precomputation (`--embed`).
- `tests/unit/test_face_oracle.py` **new**: unit tests for alignment, degradation determinism/monotonicity, event-disjoint splits, consent and sharpness filtering.

**Role `face-judge` (AdaFace IR-101 WebFace12M), embedding backfill and D23 face identity eval metrics (branch `face-judge-role`)**
Milestone 2 of longitudinal face composition (`visual-research/design/faces/system.md` D4, D17, D23): adds an untouched second face recogniser (AdaFace) that never steers selection or generation, returns pre-normalisation quality `norm` alongside 512-d embeddings, backfills confirmed faces in the face store, and exposes D23 identity metrics for evals.
- `src/stratamodels/workers/face_judge.py` **new**: venv-worker loading `mk-minchul/AdaFace` (`ir_101`, WebFace12M); 5-point Umeyama similarity alignment to 112×112 BGR (or padded box fallback), AdaFace normalisation, batched inference returning `{embedding, norm}`.
- `scripts/setup_worker_venv.sh`: `face-judge` venv recipe (clones `mk-minchul/AdaFace` at pinned commit, downloads `adaface_ir101_webface12m.ckpt`).
- `src/stratamodels/models.toml`: `[roles.face-judge]` and `[models.adaface-ir101-webface12m]`.
- `src/stratamodels/faces/store.py`, `faces/api.py`: `faces_missing_embedding`, `POST /api/faces/embeddings`, `POST /api/faces/backfill-embeddings` (scales `kps`/`box` when falling back to the medium copy).
- `src/stratamodels/evals/metrics.py`: `face_id_truth`, `face_id_copy`, `face_sibling_margin`, `face_id_input` delegating to `strata_python.clients.faces.face_identity_metrics`.
- `tests/unit/test_face_judge_worker.py` **new**, `tests/unit/test_faces_api.py`, `tests/unit/test_eval_metrics.py`.

**Face capture metadata, embedding quality norm, native geometry and identity profile details (branch `face-metadata`)**
Milestone 1 of longitudinal face composition: store capture typing and date precision on indexed pictures, pre-normalisation feature norms on embeddings (for AdaFace quality), native pixel size / inter-ocular distance on faces, and validated birth date, relatives and compose consent on global identities.
- `src/stratamodels/db/models.py`, `migrations/20261201_385fb48b81d3_face_capture_metadata_and_embedding_norm.py`: `capture_type`, `taken_precision`, `taken_source` on `face_images`; `norm` on `face_embeddings`.
- `src/stratamodels/faces/store.py`, `faces/api.py`: store and return capture metadata and embedding `norm`; `save_embeddings` for second-recogniser backfill; expose `width_px`, `height_px`, `iod_px` on faces via `strata_python.clients.faces.face_geometry`; validate `birth_date`, `birth_precision`, `birth_source`, `relatives` and `consent` on `POST/PATCH /api/identities` via `strata_python.clients.faces.validate_identity_fields`.
- `web/src/faces.ts`, `web/src/components/PersonPage.tsx`: Details disclosure on each person's page using `PartialDateField` from `strata-react` for birth date, a relatives picker and a compose-consent toggle.
- `tests/unit/test_faces_store.py`, `tests/unit/test_faces_api.py`, `web/tests/integration/Faces.test.tsx`, `web/tests/utils/faces.ts`.

**Evals: the written-voice pilot's A5 redrafted with the person's layout; the judges look at spacing (branch `claude/project-thread-l0qkez`)**
Jonathan: blank lines are a tell of his ("i tend to use blank lines a bit more to spread stuff out"); he chose to redo A5 in place (strata-voice's companion PR measures his layout and gives it to A5).
- `evals/specs/writing-pilot-like.toml`, `writing-pilot-send.toml`: A5's params gain `drafted = "2026-12-01-layout"`, so its new drafts are new results and verdicts on the old ones stop counting; the `like` judges' criteria (`local`, `gemini-flash`, `closest`) name how a reply is spread out.
- `docs/evals.md`: why A5 carries `drafted`, and that the `like` judges judge again.

## 2026-11-30

**Phonics evals: the Claude respellers get room to answer (branch `claude/project-thread-3mhxib`)**
The first live run of phonics-respell and phonics-syllables failed 30 to 70 % of the Haiku and Sonnet rewrites with an empty answer (finish max_tokens): 64 tokens left no room once the model reasoned first. The Claude stages now ask max_tokens 2048 at effort low; the local Qwen3.5 and Gemma 4 stages, which never failed, keep 64.

**Diarize: what the first run on the GPU machine found (branch `claude/project-thread-8xtijk`, #185)**
The evals ran on omarchy: pyannote community-1 10.9 % DER and DiariZen 11.7 % on `diarize-vhs-mix`, so the baseline stays; DiariZen ran out of memory in the worker and Nemotron 3 did not load.
- `src/stratamodels/workers/diarize.py`: DiariZen scores `options.batch_size` windows at once (default 8; its config's 32 took more than 10 GB past a 93 s clip, 8 peaks near 3 GB). `hf_token()`: HF_TOKEN, else the token a `hf auth login` saved (the runtime moves HF_HOME, which hid it), set for every engine's downloads.
- `src/stratamodels/models.toml`: measured memory, pyannote 2.5 GB (was 1.5, a guess), DiariZen 3.5 GB at batch 8 (was 6.0, its paper's); DiariZen's `batch_size = 8`.
- `scripts/setup_worker_venv.sh`: `diarize-nemo` installs NeMo from main at a fixed commit, since 3.0.0 on PyPI refuses Nemotron 3's `rope` attention; move to 3.1 when it is released.
- `client/strata_models_client/__init__.py`, `workers/diarize.py`: `out_dir` is the runtime's, whatever a caller sends, so the client no longer offers it; the answer's `tracks` paths are where the files are.
- `docs/evals.md`: the first run's numbers: Nemotron 3 6.3 % DER (4.6 points under pyannote, the eval says adopt), DiariZen 11.7 %. `tests/unit/test_diarize_worker.py`: the batch size and the token.

**Role `diarize`: who spoke when, one track per voice, and two evals on VHS sound (branch `claude/project-thread-8xtijk`)**
Jonathan, after the who-is-speaking research (voice-research `spoken-speaker-recognition.md`): "let's do evals on diarization using the three options and for strata reels vhs audio. i think it would be useful for that project to have audio tracks split by speaker regardless". Nothing was run on a GPU here (no card, no Hugging Face access from the cloud session): the venvs, the runs and the tape's marks are for omarchy.
- `src/stratamodels/workers/diarize.py` **new**: one worker, three engines in venvs of their own: pyannote community-1, DiariZen-Large-s80-v2 and Nemotron 3 Diarization (NeMo, offline settings from its card). Every engine gets the clip as 16 kHz mono; voices come back as S1, S2, ... in order of first speech, with each voice's seconds, the overlap and, with `tracks`, one FLAC per voice from the source's own sound (rate and channels kept, silent outside that voice's turns padded by 0.15 s with 20 ms fades), written a block at a time so an hour of tape is never in memory. pyannote's telemetry is turned off. Each job's tracks go in a folder of their own, so a second job on the same file the same day cannot overwrite them, and every ffmpeg read takes the first audio stream (`-map 0:a:0`), the one the probe reads, not the widest (review on #185).
- `src/stratamodels/models.toml`: role `diarize` (pyannote community-1 serves until the evals decide) and the three models; `scripts/setup_worker_venv.sh`: venvs `diarize-pyannote`, `diarize-diarizen` (DiariZen at a fixed commit, its torch 2.1.1 and its own pyannote) and `diarize-nemo`.
- `src/stratamodels/evals/metrics.py`: `der`, `der_miss`, `der_false`, `der_confusion` (ratios over the reference speech, 10 ms grid, Hungarian mapping, overlap scored, optional `ignore` stretches and `collar_s`) and `speaker_count_err`.
- `scripts/evals/diarize_mix.py` **new**: dataset `diarize-vhs-mix`, conversations of 2-5 LibriSpeech readers with known turns, clean and through a simulated VHS soundtrack. `scripts/evals/marked_speakers.py` **new**: dataset `diarize-vhs` from a real tape marked in Audacity, and `draft` to start the marks from a candidate's answer.
- `evals/specs/diarize-vhs-mix.toml`, `evals/specs/diarize-vhs.toml` **new**: the three candidates, DER primary, pyannote the baseline, 2 points the least change worth making.
- `client/strata_models_client/__init__.py`: `diarize(path, app, ...)`.
- Tests: `tests/unit/test_diarize_worker.py`, `tests/unit/test_diarize_builders.py` **new**, DER cases in `tests/unit/test_eval_metrics.py`, `tests/integration/test_diarize_tracks.py` **new** (real ffmpeg), `tests/gpu/test_real_runtimes.py` (each model on the GPU, with its memory and time).
- `README.md` (roles), `docs/evals.md` (Diarization section), `docs/implementation-plan.md` (M5b).
**Phonics sounds, syllables and stretched words: four evals, one per technique (branch `claude/project-thread-3mhxib`)**
Jonathan: the speak role makes a phonics sound "as a sort of noise, probably valid as part of a word but doesn't make sense on its own"; other TTS models may do better, or a language model could turn the request into a word or spelling that gives the long drawn-out sound; evals for the techniques. speak-consonants (#111) covered Kokoro's carrier cut on the 25 consonants only.
- Datasets (`scripts/evals/phonics_sounds.py --set sounds|syllables`): `phonics-sounds-44`, all 44 sounds of Letters and Sounds (the 19 vowel sounds added), each with its letters, a word, a hand-made spelling ("shhh", "eee") and the carrier spelled ("shah"); `phonics-syllables-40`, 32 syllables and real, part and made-up words said as one word and 8 words stretched as a teacher blends them ("mmmaaannn"). `--recordings` takes the vowels too (ee.wav, oo-look.wav).
- `workers/phonics.py`: `VOWEL_SOUNDS`, `SPELLINGS` (word, spelling, carrier spelled), `LENGTHS` and `length_range` (how long each kind should last alone), `pieces` (separate sounds in a clip, in `measure`).
- `workers/tts.py`: `sound` on an engine with no IPA (Chatterbox, Qwen3-TTS) says `say`, the carrier spelled, and makes the same cut; a vowel is said as spelled.
- `evals/metrics.py`: `one_sound` (no gap of 0.12 s: not "the sound ... mmm", not vowel-hiss-vowel) and `length_ok` (the item's min_s/max_s, or by the sound's kind: held 0.3 to 2 s, a stop at most 0.3 s).
- Presets `phonics-respell-v1`, `phonics-respell-v2` (how speech models read text, worked examples) and `phonics-syllable-respell-v1`.
- Evals: `phonics-engines` (Kokoro, Chatterbox, Qwen3-TTS given the same spelling), `phonics-respell` (Haiku, Sonnet, Qwen3.5, Gemma 4 rewriting the request, against the hand-made table, for Kokoro and Qwen3-TTS), `phonics-cut` (the carrier cut on every engine, and the vowels), `phonics-syllables` (text, IPA, rewrites, other engines; Whisper's tts_wer). Each is judged blind by people and by Gemini Flash (audio judge, every candidate against the baseline), Kokoro the baseline. A final eval of the best of each follows the results.
- Tests: `test_phonics.py`, `test_tts_worker.py`, `test_eval_metrics.py`.

**Every line of a rebuilt page kept inside its box (branch `fit-lines-to-box`)**
Jonathan, on the 1874 book's Helmbold advert: "i'd much rather we used proper text and compromised on correct face / sizing so it fits than fall back to an image of text". Words placed by a font fit (their `x`) are never fitted by the renderer, and a fit to ornate display type set "Pure Drugs and Chemicals" off the page and "SOAPS, POMADES" at twice its height; a corrected line of another number of words, set at its words' median size, ran past its box too.
- `runtimes/pagebuild.py`: **new** `fit_lines`, run before drawing (unless `fit` is false): each line is measured in its own faces (a standard face in `FALLBACK`'s metrics, fetched only when needed); one that ends more than `FIT_SLACK` (2 %) past the right edge of the page's text (its blocks together, or its own box if further: a misread line's box, and its block's, can be one word of it) is condensed as a whole, its placed words kept in proportion from where it starts, down to `CONDENSE` (0.7), and its type made smaller for the rest; a size over `TALLEST` (1.5) times its box's height is brought down to it. A line that fits is left as it is.
- `tests/unit/test_pagebuild.py`: condensed into its box and smaller when condensing is not enough; placed words in proportion; a line that fits untouched; a tall size capped; the fallback face fetched once.
- Review (Codex on #186): a line is measured as the renderer draws it, each run after the one before unless it has a place of its own (`cover_glyphs` leaves the runs after a split word to follow), and condensing scales a span's tracking with its glyphs (the renderer's tracking is an advance on the page).

**Evals: a value too deep to lay out is a JSON tree, on strata-react 2 (branch `claude/project-thread-l0qkez`)**
Jonathan: a full JSON viewer, a collapsible tree with syntax colours, as the fallback where the readable view cannot lay a value out; "use strata react release". strata-react 2.1.16 ships it as `JsonView` (jburnhams/strata-react#443).
- `web/package.json`, `web/package-lock.json`: strata-react `^1.3.22` to `^2.1.16` (supersedes Dependabot's 2.0.1 bump, #180). The 2.x default look (petrol and marigold, Instrument Sans) now comes with `strata.css`; no code change was needed.
- `web/src/components/ValueView.tsx`: past four levels a value is a `JsonView` (one level open, named by its key) instead of a `<pre>` of JSON.
- `web/tests/integration/Evals.test.tsx`: the deep value is a tree row. `src/stratamodels/server/static/`: rebuilt.

**Evals: every output is shown as text and fields, not JSON (branch `claude/project-thread-l0qkez`)**
Jonathan: "for the judging, currently the results are json - can you extract and display in an easier to read form? This should perhaps be a universal change in strata models". Every role answers an object, so the Judge tab showed a written reply as `{"text": "..."}`.
- `web/src/evalfmt.ts`: `mainText` (a string, joined segments, or the first of `text`, `answer`, `reply`, ...), `outputFields` (the rest, with a structured `json` answer opened and its serialised `text` dropped, its own main text leading; how it was made, `MADE_KEYS`, kept apart), `keyLabel`; `outputText` uses `mainText`.
- `web/src/components/ValueView.tsx` **new**: an output laid out as its main text, then labelled fields (lists, nested objects, numbers through `format`, JSON only past four levels), and "How it was made" in a closed disclosure; `blind` leaves that out.
- `web/src/components/EvalPage.tsx`: every text output goes through `ValueView`, blind on the Judge tab (a model's name or cost would give the candidate away).
- `web/tests/unit/logic.test.ts`, `web/tests/integration/Evals.test.tsx`: the main text, fields, blind leaving-out and the depth fallback.
- `src/stratamodels/server/static/`: rebuilt. To move into strata-react once settled: jburnhams/strata-react#442.

**strata-models: the written-voice pilot judges a learnt arm, A5 (branch `claude/project-thread-l0qkez`)**
Jonathan chose to have the drafts learn what gave them away (strata-voice's companion PR); its arm is judged here beside the others.
- `evals/specs/writing-pilot-send.toml`, `writing-pilot-like.toml`: candidate A5 and the pairs A5-A3 and A5-R.
- `docs/evals.md`: the two new contrasts, and that A5 is exported before the spec runs it.

**Evals: named pairs, judges that leave a candidate out, an item's context on the Judge tab, and the written-voice pilot (branch `claude/project-thread-l0qkez`)**
Jonathan, on strata-voice's written-voice pilot (which had built its own blind pairs, judge and results): "that sounds like an evals task tho? that supports human judging". The pilot's drafts move here to be judged; what it needed that evals lacked is added, and his idea of asking a model which draft is closest to his real reply becomes a judge.
- `src/stratamodels/evals/core.py` `offers`: a judge in `pairs = "baseline"` stays baseline-only inside named pairs (found in review); `tests/unit/test_eval_judges.py` checks it.
- `evals/core.py`: `[decision] pairs` may be a list of named pairs (`[["a", "b"], ...]`), checked against the candidates; `Spec.offers(a, b, mode)` says which pairs the Judge tab and a judge's `all`/`baseline` modes offer, in one place.
- `evals/api.py`: the Judge tab's pairs through `Spec.offers`.
- `evals/judges.py`: `leave_out`, candidates a judge never judges; the "all" and "baseline" modes keep to named pairs.
- `web/src/components/EvalPage.tsx`: an item's `input.context` (the conversation a reply answers) shown on the Judge tab, the Outputs tab and a judge's disagreements, line breaks kept.
- `models.toml`: `gemini-3.8-flash-api` tries the paid key after the free one (Jonathan: "you can also use gemini paid api keys as a last resort"). Recorded model `writing-pilot-v1` (role write, `by = ["task", "arm"]`), the pilot's drafts and the real replies.
- `evals/specs/writing-pilot-send.toml`, `evals/specs/writing-pilot-like.toml` (**new**): the pilot's two questions over the same outputs, the five contrasts as named pairs, judges `local`, `gemini-flash` (agy, on judged pairs) and `closest` (shown the real reply, R left out).
- `docs/evals.md`: named pairs, `leave_out`, section "Written voice".
- Tests: `tests/unit/test_eval_api.py` (named pairs offered and no others; the pairs setting's errors), `tests/unit/test_eval_judges.py` (a judge keeps to named pairs and leaves a candidate out), `web/tests/integration/Evals.test.tsx` (the context on the Judge tab and in disagreements).

**agy and Codex as live runtimes: the subscriptions' strong models called like the API models (branch `claude/project-thread-mtp4zz`)**
Jonathan: "strata models should support agy and codex calls, both with strong models and higher limits", making them as easy to call as the others. The written-voice corpus's LLM judge had just run out of the free Gemini key (about 20 calls a day on gemini-3.8-flash). The CLIs were only reachable from `scripts/evals/record_cloud.py` and the eval judges; now any app reaches them through the queue.
- `runtimes/subscription.py` (**new**): runtimes `agy-cli` and `codex-cli` over `evals.cloud`'s `call_agy`/`call_codex` (the official binaries, API keys stripped). Same params and result as `runtimes/cloud.py`; reads the plan's allowance first (cached 2 min per quota group) and refuses the call at the reserve (agy 10 %, codex 30 %) or when it cannot be read; a quota answer fails the job and forgets the cached reading; `parallel` calls per CLI (default 2); cost 0, not in the spend ledger.
- Review (Codex on #175): one call count per CLI whatever its models' `parallel` (a semaphore per setting let a model with another limit start uncounted), and the allowance is read inside that gate, so a job that waited sees a quota answer given meanwhile.
- `runtimes/__init__.py`: the two runtimes; `available()` names a missing `agy` or `codex` command.
- `models.toml`: models `gemini-3.8-flash-agy`, `gemini-4-argon-agy`, `claude-sonnet-5.5-agy`, `claude-opus-5.5-agy`, `gpt-6.1-sol-codex`, `gpt-6.1-terra-codex` (roles text, summarise, write, vision-language, judge-text, judge-vision; no role's choice changed). Their slugs are catalogue.toml's offers.
- `routing.py`: an `agy-cli` or `codex-cli` model spends the `agy` or `codex` backend, so those offers are callable here, not "only recorded for evals".
- `runtimes/gemini.py`: the free tier's refusal names the agy model to use instead.
- `docs/routing.md` (section "The subscription CLIs"), `README.md`: how to call them and add one. Correction: routing.md said the subscriptions had no live runtime.
- Tests: `tests/unit/test_subscription_runtime.py` (**new**: options, params, answers, failures, the allowance gate and its cache, the shipped models against the catalogue), `tests/integration/test_subscription_cli.py` (**new**: stand-in `agy` and `codex` scripts run as real processes; skipped on Windows, which cannot run a shebang script as a command).

## 2026-11-29

**Presets scene-describe-v4 and chapter-name-v2: the people the family named, in the summary and the chapter (branch `describe-v4-names`)**
Jonathan, on a strata-reels tape after naming its people: a scene's summary called everyone "a woman" or "four children" though it knew who they were. v3 asked for the names but its summary came before "who", and the schema is the output's grammar, so the summary was written before the model had named anyone; chapter-name-v1 forbade names outright.
- `runtimes/presets/scene-describe-v4.md`, `.schema.json` (**new**): v3 with "who" first and the summary written from it, by name. On six of a real tape's scenes through the live service: five summaries name people (v3: none).
- `runtimes/presets/chapter-name-v2.md`, `.schema.json` (**new**): v1, but a name in a scene's `who` is the family's and is used in the summary (and the title when the chapter is about one or two people); nobody else is named. On three chapters, those whose scenes name people say who does what.
- `models.toml`, `README.md`: the roles' descriptions. `tests/unit/test_llama.py`: v4's field order, v2's wording.

**Multi-turn chat, tool calling, and OpenAI-compatible `/v1/chat/completions` (for `strata-agent`)**
Added multi-turn chat and tool-calling support to `claude-api` (shared by both direct calls and the Claude Message Batches API) plus an OpenAI-compatible `POST /v1/chat/completions` endpoint for `priority="high"` interactive runs.

- `src/stratamodels/models.toml`: added `[roles.chat]` (default `claude-haiku-5-5-api`) and added `"chat"` to `claude-haiku-5-5-api`, `claude-sonnet-5-5-api`, and `claude-opus-5-5-api`.
- `src/stratamodels/runtimes/cloud.py`: accepted `messages`, `tools`, `tool_choice`, and `model` in `parse()`, and redacted inline base64 `image_url` data URIs before writing multi-turn requests to the spend ledger.
- `src/stratamodels/runtimes/claude.py`: translated OpenAI-style `messages` (system, base64 vision blocks, assistant `tool_calls`, grouped `tool` results), `tools`, and `tool_choice` to Anthropic wire format with `cache_control` breakpoints; returned `tool_calls`, `resolved_model`, `stop_reason`, `cache_read`, `cache_write`, `usage`, and `batch_id` on chat jobs (both direct and batched) while preserving single-turn job output shapes unchanged.
- `src/stratamodels/server/app.py`: added `POST /v1/chat/completions` routing `priority="high"` chat jobs through the scheduler and returning OpenAI `chat.completion` JSON (mapping context-length errors to HTTP 400).
- `tests/unit/test_chat_endpoint.py` **new**: unit tests for multi-turn vision/tool calls (direct + batched) and `/v1/chat/completions`.

**Posterised drawings keep small washes, and a sepia print stays grey (branch `vectorise-colour`)**
Follow-up to #171 (both made from Jonathan's "vectors should support colours - perhaps slightly exaggerated - ie posterised"). Compared on the eval's plates: #171's channel-spread test took Cruikshank's sepia engraving (the 1828 book's page 12) for colour and drew it brown in 12 MB, and its median cut spent every ink on shades of paper and ink, so the third book's page 112 lost its blue dress and red coats and page 105 its reds.
- `runtimes/vectorise.py`: `has_colour` is now `colour_share` >= `COLOURED` (1 %): the share of a picture's printed pixels whose colour lies `HUE_OFF` (25, Lab a-b) from its paper's; ink and browned paper share a hue, a wash does not (every grey plate of the eval scores 0, the hand-coloured ones 0.013 to 0.13). `colour_tones_svg` finds its inks by k-means in Lab (chroma weighted twice), half among the picture's own hues and half among its paper and ink, each the mean colour of its pixels; default 8 inks; the picture median-filtered first (no specks of colour). #171's paper flattened to white, `vivid` and the stacking stay. **new** `_lab` (PIL's Lab with a and b signed), `_kmeans`. On the plates: page 112 5.9 MB in 9 s and page 105 7.2 MB in 13 s (with #171's: 6.4 MB in 28 s, 9.3 MB in 18 s), the 1874 colour plate 9.2 MB in 18 s (11.9 MB in 55 s).
- `tests/unit/test_vectorise_runtime.py`: a sepia print is not colour and one small wash is; Lab's a and b signed; two small washes each keep an ink of their own.
- Review (Codex on #172): the inks are found in a median-filtered copy and every pixel of the picture itself is given one, so a coloured plate's hairlines, hatching and small lettering are kept (the filter had erased one- and two-pixel strokes; the drawings are larger for it: 6.8 to 14.6 MB on the eval's coloured plates); `colour_share` counts every pixel `PRINTED` (20) darker than the paper, not only the darker 60 % (a bright wash in a mostly black picture went unseen); the inks are split between hues and the paper's only when the paper's hue holds `NEUTRAL` (5 %) of the inked pixels (a few smoothed edge pixels took an ink from two colours). Tests: a bright red in a mostly black picture is colour; a hairline over a wash is in the darkest ink.

**potrace-tones keeps a picture's colour, posterised (branch `claude/project-thread-sxtvfs`)**
Jonathan, on the first drawings strata-scan made with the new default: "vectors should support colours - perhaps slightly exaggerated - ie posterised, but in this case the background is a reddish shade but is output as black". potrace-tones cut lightness only and drew its darkest step black, so a red ground became black.
- `runtimes/vectorise.py`: a picture whose ink has colour (`has_colour`: 90th percentile of the inked pixels' channel spread over `CHROMA`, yellowed paper alone not counting), or `colour = true`, is drawn by `colour_tones_svg`: the paper flattened to white keeping hue (`_flat_colour`), the paper (`PAPER`) left out, the rest cut to `colours` inks (6) by median cut, each `vivid` (1.25) times more saturated, traced lightest first as everything at least as dark, so each layer covers the gaps under it. Params `colour` ("auto", true, false) and `vivid`. Grey pictures are drawn as before.
- Tests: `tests/unit/test_vectorise_runtime.py` (the red kept and brighter, lightest first, greys unchanged, the checks), `tests/integration/test_vectorise_runtime.py` (a red wash drawn red by the real potrace).

## 2026-11-28

**image-kind reads with Qwen, vectorise draws potrace-tones by default (branch `claude/project-thread-sxtvfs`)**
Jonathan said yes to making the evals' winners the defaults. Results: docs repo `tech/code/strata-models/evals/2026-11-28-pictures/`. Eval image-kind's own verdict names clip-l14, because its failure guard rejects Qwen for 1 failed item out of 292; on the numbers Qwen is far ahead (80 % kind right against 43 %).
- `models.toml`: new models `image-kind-qwen` (engine vlm, Qwen 3.5 9B), `image-kind-flash-lite` (the free Gemini key, for when the card is busy) and `vectorise-potrace-tones` (three grey levels); roles `image-kind` and `vectorise` point at the first and the last.
- `runtimes/delegate.py`: a GPU model is asked as its own job on the service, as Claude is, instead of being refused inside a runtime: the asking job waits in the wait lane, Qwen runs on the card in its turn. `tests/unit/test_delegate.py` follows.
**Take strata-python 0.2.28's bounded Postgres pool (branch `claude/project-thread-vxhse0`)**
strata-python 0.2.28 (PR #97) bounds every Postgres pool (2 idle, 30 at most, a 10 s wait) and has the shared server end a session left idle in a transaction for 2 min, after the reels People tab ran the server out of connections. Jonathan asked for every app on the shared database to take the same pool and the same database-free file links. Audited for a transaction held across model work: none found. The face crop route still looks the face up on each request and was left so: a face's box can change when its picture is indexed again, and a deleted face must stop showing, which a signed link to a file on disk would not do. The crop answers with a 7 day `max-age`, so a grid costs one lookup per face the browser has not seen.

- `pyproject.toml`, `uv.lock`: `strata-python[db,pdf,images]>=0.2.28,<0.3` (locked at 0.2.29).

**group-tracks: suggestions from one read of the named faces; face-tracks says its embeddings' model (branch `faster-group-tracks`)**
Jonathan: strata-reels' People tab is very slow to load. Of its 15 s, 14 were `group-tracks`: a `search(named=True)` per group, and each search is an exact scan of all 225,000 faces (the scope's filters keep Postgres off the vector index; EXPLAIN: 0.47 s).
- `faces/store.py`: `_named_nearest` (**new**) reads the confirmed faces in scope once (vectors, through the scope, the bar, sharing tags and the newest decision not undone, in chunks) and answers every group's nearest in numpy; `group_tracks` uses it. On omarchy's store, 31 groups: 1.9 s against 7.9 s for 31 searches, the same faces for all 31.
- `runtimes/facetracks.py`: the answer carries `embedding_model`, the face pack's name (`buffalo_l`): the face store keys embeddings by it, and strata-reels had indexed a tape's stills under `buffalo_l-tracks` (the registry name, the answer's `model`), where no other app's search could find them.
- `tests/unit/test_faces_store.py`: `_named_nearest` answers as `search(named=True)` does (scope, bar, undone decisions, opt-in). `tests/unit/test_facetracks_runtime.py`: `embedding_model`.

**`nsfw` role: a 0-1 sensitive score per picture (branch `nsfw-sensitive-role`)**
The role was listed with NudeNet but had no runtime, so no app could ask the service. Chosen by looking at 341 real photos (see docs/progress.md): NudeNet's box score is not a fraction (0.45-0.7 on everyday pictures, 0.38-0.44 on explicit ones), Marqo's classifier is near 0 or 1.
- `runtimes/nsfw.py`: **new**, runtime `nsfw` (timm and torch, the gpu group): `paths` or `path` in, `sensitive` per picture out; the model's own 384 px centre crop (squeezing the whole picture was measurably worse); a corrupt file fails its own item, not the job. `models.toml`: model `nsfw-marqo-384` (Apache-2.0, 0.3 GB), now the `nsfw` role's default; `nudenet-320n` stays listed for strata-stills, which runs it itself.
- Tests: `tests/unit/test_nsfw_runtime.py`; real run: `tests/gpu`.

**A picture eval asking Claude goes as one batch, not one batch per picture; pictures sent as the type they are (branch `claude/project-thread-sxtvfs`)**
After the deploy, image-kind's Sonnet and Opus runs on the 100 hard pictures went at about one answer a minute: the CPU lane runs one job per model at a time, so each picture's delegated Claude call was queued alone and waited out a 2-minute batch of its own (about 3 hours for the run). One picture also failed both models: "The image was specified using the image/png media type" for an export whose bytes are a JPEG. Corrects the earlier entry's claim that a candidate's jobs "go as one batch" for image-kind and vectorise: that held only for models with a batch API themselves.
- `scheduler.py`: a wait lane beside the CPU lane for jobs whose runtime says they only wait on another model (`waits(options)`), up to `wait_jobs` (`WAIT_JOBS`, 128) at once and many per model, so their delegated calls reach the batcher in the same tick; the model is busy (never evicted) while any runs, loads once (`_loads`, a lock per model) and waits for a load asked from the Models page; `/api/status` `slots.wait`.
- `runtimes/imagekind.py`, `vectorise.py`: `waits` (engine `vlm`, engines `llm*`); the delegate is made once under a lock, as jobs now share the handle. `runtimes/fake.py`: option `waits` stands in for one.
- `batches.py`: `Batcher.one_lot(model)` and `asks_batched`: a model that waits on a batched one is queued whole by an eval too; `evals/core.py`: `SchedulerExecutor.batchable` and `_batchable` use them.
- `runtimes/cloud.py`: `sniff` reads the picture's type from its first bytes, not its name; a type no vendor takes as it is (TIFF, BMP) is redrawn as PNG.
- Tests: `tests/unit/test_scheduler.py` (the wait lane, its cap, one load), `test_batches.py` (`one_lot`), `test_cloud_runtimes.py` (a .png that is a JPEG).

**Every Claude call batched, evals included; Haiku first; Codex and Gemini judges (branch `claude/project-thread-sxtvfs`)**
Jonathan, on hearing that the picture evals' $8.49 of Claude calls went at full price: "that's really bad. it often only takes a few minutes for bulk" and "fix so all models and evals use batch. only thing allow single run is individual high priority calls". Evals had turned batching off (`batch=False`, waiting on 32 jobs at a time), a bulk call under 20 jobs and any job queued on its own ran at once, and a runtime's own Claude call (image-kind's reader) never reached the batcher.
- `batches.py`, `scheduler.py`: every job on a model with a batch API is marked for the batcher, however it was queued (`submit`, `submit_many`), except one job at high priority; `Batcher.decide(model, n, priority)`; `min_jobs` and the call's `batch` flag are gone (the flag is accepted and not read). `server/app.py`, `client/strata_models_client`, `README.md`: say so. **Correction**: the README said a bulk call of fewer than 20 ran at once and `batch=False` never batched.
- `evals/core.py`: executors queue in bulk (`submit_many`, no `batch=False`); `_chunks` puts all of a candidate's (or a stage's) jobs on a batch API in one call, the rest 32 at a time; `_send` groups a chunk by role, model and options. `cli.py`: `--local` refuses a GPU model in `submit_many`.
- `evals/judges.py`: a queue judge on a batch API asks `PARALLEL` (64) verdicts at once (threads), so they go as one batch; CLI judges stay one at a time.
- `runtimes/delegate.py`: a model with a batch API is always asked as a job (low priority, so batched), never called from inside a runtime; `options` loads a variant through the service. `runtimes/vectorise.py`, `imagekind.py`: `llm_options` / `vlm_options` pass it.
- `evals/specs/image-kind.toml`: Jonathan: "use haiku for all and only doing a few in sonnet and opus": Sonnet and Opus run on `image-kind-hard`, built by `scripts/evals/image_kind_hard.py` (**new**) from Haiku's misses and 10 it got right. `evals/specs/vectorise-plates.toml`: `qwen-32k` (Jonathan: "can qwen be allowed more tokens?": a 32k-context variant, 28k for the SVG; 7 of Qwen's 8 drawings had been cut off) and judges `gpt-codex` (codex CLI) and `gemini-agy` (agy's Claude quota ran out after 9 of 120 pairs; Jonathan: codex, agy and the free Gemini key may be used freely).
- `scripts/evals/image_kind/labels.toml`: 52 labels made on the full-size export: 29 files that had none and 23 where a page labelled whole gave its kind to a figure of another kind.
- Tests: `test_batches.py` (the new rule), `test_eval_core.py` (`_chunks`, `_send`, the executors), `test_eval_judges.py` (verdicts asked together), `test_delegate.py`, `test_vectorise_runtime.py`, `test_imagekind_runtime.py`, `test_cli.py`, `test_image_kind_hard_builder.py` (**new**).

**Pictures in books: what kind each is (`image-kind`) and line art redrawn as SVG (`vectorise`), with their evals (branch `claude/project-thread-sxtvfs`)**
Jonathan: "detect which images are drawings (not photos) and then vectorise; both strata-models capabilities; as many kinds as possible, grouped broadly as photo or illustration; research the options fully (I have a feeling a powerful LLM to SVG may do best, perhaps with libraries), and try everything with evals". A third group, `other`, holds what is neither (a marbled endpaper, a binding, handwriting, a stamp, a crop that is mostly type), rather than forcing those into photo or illustration.
- `runtimes/imagekind.py`: **new** runtime `image-kind`: 20 kinds (`KINDS`: kind, group, line art), engines `rules` (numpy features: tone, colour apart from the paper's tint, a halftone screen's spectral peak, edges), `clip` (zero-shot open_clip on the CPU, three caption-like prompts a kind) and `vlm` (any vision-language model of the registry with preset `image-kind-v1`). The CLIP engine is `runtimes/imagekind_clip.py` (**new**), left out of unit coverage like faces.py and whisper.py (`pyproject.toml` `omit`): it needs the gpu group and runs in tests/gpu.
- `runtimes/vectorise.py`: **new** runtime `vectorise`: engines `potrace` (the potrace command on the paper-flattened picture, enlarged, cut at Otsu's threshold or a share of the way from ink to paper), `potrace-tones`, `vtracer` (defaults set for book plates: 8 colours, specks under 8 px; VTracer's own made a 28 MB SVG of one coloured page in 68 s), `lines-colour`, and the model engines `llm` (with `refine`), `llm-plan`, `llm-colour` (no call for a picture without colour) and `llm-clean` (traces under 60 KB only). The SVG goes to `<data>/vectorise/<hash>.svg` with its rendering beside it as `path`, so the Judge tab shows it (written with `newline=""`, so on Windows its size is still `bytes`); `flat_grey` never whitens a solid black wider than pageclean's flatten window (a woodcut's).
- `runtimes/delegate.py`: **new**, the model a runtime asks in turn (image-kind's reader, vectorise's drawer), loaded here or sent to the service as a job (`via = "service"`, or every one under `eval run --local`). A model with VRAM is never loaded in a runtime (it would hold the card outside the scheduler's budget): it is asked only as a job.
- `runtimes/presets/`: **new** `image-kind-v1` (+ schema of the kinds), `vectorise-llm-v1`, `vectorise-refine-v1`, `vectorise-plan-v1` (+ schema), `vectorise-colour-v1`, `vectorise-clean-v1`.
- `runtimes/__init__.py`: the two runtimes; doctor names the potrace command when it is missing.
- `models.toml`: roles `image-kind` (placeholder `image-kind-rules`) and `vectorise` (placeholder `vectorise-potrace`) until their evals decide; models `image-kind-rules`, `-clip`, `-vlm`, `vectorise-potrace`, `-vtracer`, `-llm`.
- `evals/vector.py`: **new**, a drawing scored against its picture with the paper made white: `vec_ink_f1`, `vec_ssim`, `vec_tone`, `vec_colour`, `vec_kb`, `vec_nodes`. `evals/metrics.py`: those, and `kind_right`, `group_right`, `line_right`, `kind_f1`, `group_f1` (macro F1s, as the books are mostly engravings).
- `cli.py`: `eval run --local` runs an eval's jobs in the CLI's own scheduler, on a database of its own: CPU and cloud candidates of a branch, measured beside the deployed service without restarting it. A model with vram is refused; a model a job's model asks goes to the service as a job.
- `evals/specs/image-kind.toml`, `evals/specs/vectorise-plates.toml`: **new**. `scripts/evals/book_pictures.py`: **new** builder from a folder of strata-scan's figures and picture pages; `scripts/evals/image_kind/labels.toml`: **new**, 121 pictures of the three books labelled by eye (30 marked to vectorise). Jonathan then asked for more varied pictures too (strata-stills' photos and the Takeouts): `--other` takes a label file of pictures by path, kept out of git as the pictures are personal.
- `pyproject.toml`, `uv.lock`: vtracer and resvg-py (wheels for Linux, macOS and Windows). `integration.yml`: potrace installed on all three runners (apt, brew, the author's Windows build).
- `docs/evals.md`, `README.md`: the two roles and evals, and the options left out with why (autotrace centreline, StarVector, OmniSVG, InternSVG, VectorArk, LIVE/DiffVG).
- Tests: `tests/unit/test_imagekind_runtime.py`, `test_vectorise_runtime.py`, `test_vector_metrics.py`, `test_delegate.py`, `test_book_pictures_builder.py` (**new**; potrace's part played by a box per mask, the real command in integration), `test_cli.py` (`--local`), `tests/integration/test_vectorise_runtime.py` (**new**, the real potrace), `tests/gpu/test_real_runtimes.py` (the CLIP engine).
**Face store: an opt-in tag can lend its named faces to every search (branch `claude/project-thread-l890x5`)**
Jonathan, after naming the faces on a family tape in strata-reels: "let named tape faces help elsewhere". Reels keeps its tapes' faces under the opt-in tag `strata-reels` (other people's children are on them), so a face confirmed there as Hannah did not help find Hannah in strata-stills. The person page's review and the merge suggestions already used every confirmed face; `search` (and with it `group-tracks` suggestions and apps' own lookups) did not.
- `db/models.py`, `migrations/20261128_e8c2206d9638_face_tags_share_named.py` (**new**): `face_tags.share_named`, false by default.
- `faces/store.py`: `search` lets in the pictures of opt-in tags that share, and answers only their confirmed faces (never their unnamed or suggested ones), asking the index for more so the answer is still `k` long; asking for the tag still gives all of it. `set_tag(..., share_named=)` (left as it was when not given) and `tags()` report it.
- Review (Codex): a sharing tag's unnamed faces are left out before the index's nearest-neighbour limit, not after it, so many of them close to the query never crowd out a face that can be answered (`_shared_named`, its faces' decisions read in chunks).
- `faces/api.py`: `PUT /api/faces/tags/{tag}` takes `share_named`.
- `web/src/components/FacesPage.tsx`, `web/src/faces.ts`: the Tags table's "Named faces" switch, on an opt-in tag only; `src/stratamodels/server/static/` rebuilt.
- `docs/database.md`: Tags.
- `tests/unit/test_faces_store.py`, `tests/unit/test_faces_api.py`, `web/tests/integration/Faces.test.tsx`, `web/tests/utils/faces.ts`.

**font-match: four times faster, and a fit kept for the same call (branch `faster-fits`)**
Jonathan: reuse model work where possible; see if the GPU can help, or optimise any other way. A page's fit took about two minutes of CPU, one face after another, and strata-scan sets pages one at a time: a book's rebuild took hours.
- Profile of one page (36 lines, 5 faces): 79 s, of which a third was PIL's MaxFilter (the ink measure's dilation) and two fifths rendering words (FreeType, through Pillow, which holds Python's lock: threads made it no faster, measured). Neither is GPU work worth moving: the glyphs are drawn by FreeType one word at a time.
- `evals/ink.py` `dilate`, `erode`: OpenCV's (the same result but at the picture's edge): 79 s to 59 s.
- `runtimes/fontfit.py`: **new** `fit_faces` fits a page's faces in `WORKERS` (4) spawned processes, each face independent: 51 s to 22 s, the same faces and scores. `run` keeps each fit (data dir `cache/fontfit/`, named by the params, the picture's size and time and `_code_key`: this module, fonts.toml and the ink measure) and gives it again for the same call, while its files are there; a call with its own `out` is never kept.
- `__main__.py`: the CLI only when run as the main module, not when a worker process imports it as its parent's.
- Review: a kept fit is named by its picture's and OCR file's bytes, not the picture's size and time (a picture rewritten within a second, an OCR file corrected in place, are fitted again); `dilate` and `erode` fall back to PIL's filters where OpenCV is not installed (it is in the dev and gpu groups only).
- `tests/unit/test_fontfit.py`.

**page-build: a stray word put back on its line (branch `stray-words`)**
Jonathan, on strata-scan's third book (page 14): "secretly," was set at two thirds size and started over the word after it. The fit word by word had matched it to a patch of the scan beside it.
- `runtimes/pagebuild.py`: **new** `steady`, used by `line_maker` on a line set word by word: in a line of 4 words or more of one size of type, a word fitted more than `STRAY` (20 %) from the line's median size, or with its left edge more than half its width from Tesseract's box, takes the line's median size and baseline and starts at its box; in a line of several sizes on purpose (an advert's) only where it starts is put right.
- `tests/unit/test_pagebuild.py`.

## 2026-11-27

**Faces: group a video's tracks into people; scene-describe-v3 names them (branch `claude/project-thread-l890x5`)**
Asked for strata-reels' people stage: a tape's face tracks are named a group at a time, then the scene describer says who does what. The grouping is here, not in reels, since every choice in it (threshold, how tracks seen together are kept apart) is face recognition and is the evals' to tune.
- `faces/store.py`: `FaceStore.group_tracks` groups tracks an app sends (key and embedding each) by average linkage at `CLUSTER_THRESHOLD`, and `group_apart` keeps two tracks seen in one frame (`apart`) out of one group: the whole set is grouped as `cluster` does, and only a group holding such a pair is grouped again step by step with the pair forbidden, so its tracks still join whoever they are nearest. Each group gets a suggested person when 60 % (and at least two) of the 10 confirmed faces nearest its mean embedding, within 0.5, are one person (the face-tracks labelling script's rule), read through merges. A track that names its stored stills (`faces`) and has none over the store's bar is answered in `hidden` instead of grouped, so an app never judges tiny or doubtful faces itself. Nothing is stored.
- `faces/api.py`: **new** route `POST /api/faces/group-tracks` (400 for two tracks with one key or more than 5000 tracks).
- `runtimes/presets/scene-describe-v3.md`, `.schema.json`: **new**, v2 plus the people the family named (`context.people`: each name with the frames their face is in and where), whom it calls by name and nobody else, and a `who` list (person and what they do). v2 stays for what was asked with it.
- `models.toml`, `README.md`: the `scene-describe` role names v3 beside v2.
- `docs/database.md`: grouping tracks, under Faces.
- Tests: `tests/unit/test_faces_store.py` (two tracks seen together never in one group; a suggestion only when the nearest confirmed faces agree, hidden by an opt-in tag unless included, read through a merge), `tests/unit/test_faces_api.py` (the route and its 400).

**Face tracks eval: identity F1 per shot (branch `claude/id-f1-per-shot`)**
The first face-tracks-home run (2026-11-27) scored every candidate 0.28-0.39: `id_f1` paired each person with one track for the whole clip, but face-tracks ends every track at a cut by design, so a person in five shots could count only one of their five tracks. `id_f1` now pairs people and tracks one to one within each shot (the item's `cuts`, as `track_split` reads them); the whole-clip score stays as `id_f1_clip`, added to the spec beside it.
- Tests: `tests/unit/test_face_track_metrics.py` (two shots, one track per person per shot: 1.0 per shot, 0.5 over the clip; a switch exactly at a cut is clean per shot but still `track_mixed`).
- Re-scored the saved outputs (no new GPU runs): per-shot id_f1 fps5-iou-emb 0.665, fps2-iou-emb 0.615, fps10-iou-emb 0.777, fps5-iou 0.527, fps5-byte 0.669, **fps10-byte 0.820** (+0.155 [0.054, 0.278] over the first guess); `id_f1_clip` unchanged (0.28-0.39). Verdict unchanged: change to fps10-byte.
- **Served setting switched** (the owner's choice): `buffalo_l-tracks` options `fps = 10, tracker = "byte"` (was 5, iou-emb). Misses 0.09 % of labelled faces (3.2 % before), no track mixed two people; about 100 s for a 2-minute clip, twice 5 fps. The spec's baseline is now `fps10-byte`. README row and `facetracks.py` docstring updated.

**Text embeddings: `text-embed` now serves bge-m3 (decision of eval `mail-retrieval`)**
The eval (600 questions over email chunks and chat windows, 100-document pools) put bge-m3 and EmbeddingGemma 300M at the top (MRR 0.988; chat top-1 96 %), Qwen3-Embedding 0.6B at 0.980 (the former first pick) and the 4B at 0.983 for four times the time; the owner chose bge-m3 for its 8k-token window (0.6 GB, 0.05 s a question). Only the role's default changed; every candidate stays in the registry.

**Faces: one source at a time (branch `claude/faces-source-filter`)**
Jonathan: a way on Faces to see only the video ones to name. A **Source** picker (every tag of the store: an app's name or a tag it gave, with its picture count; held in the address as `?source=`) on People, Unnamed groups and a person's round of suggestions.
- `GET /api/identities?tag=`: only people with faces in pictures carrying the tag, counting those faces; `GET /api/identities/{id}/review?tag=`: only that source's suggestions (the person's model is still all their confirmed faces); Unnamed groups pass it as `cluster`'s `tags`.
- A person opened from a filtered list keeps the source, and "Every person" goes back to it.
- Switching source remounts the round (keyed by person and source), so the last source's faces are never left chosen and confirmable while the new ones load (Codex on the duplicate #155); a test holds the answer and checks there is no Confirm meanwhile.
- Tests: `test_faces_store.py`, `test_faces_api.py`, `web/tests/integration/Faces.test.tsx`.

**Text embeddings: a document longer than the model's context is cut, not fatal (`llama-embed`)**
In the first `mail-retrieval` run, 57 of 600 pools (9.5 %) failed for every Qwen3 and EmbeddingGemma candidate because one document in the pool was over the 2048-token context, and a failed pool counts as wrong. The runtime now embeds such a text alone and cuts it to 60 % at a time until it fits; the answer's `cut` says how many were cut. Other server errors still fail the job.

**Faces: the likeness picker from more than 40 confirmed faces (was 100) (branch `claude/faces-picker-40`)**
The owner's choice: two rounds of 48 should be enough before every suggestion above a likeness can be confirmed at once.
- `web/src/components/PersonPage.tsx`: `BULK_ABOVE = 40` (picker when confirmed > 40); `web/tests/integration/Faces.test.tsx`: 40 keeps rounds, 41 shows the picker; docs/database.md.

**Text embeddings: a retrieval pool can name its documents in a shared corpus file (`corpus` + `pick`)**
`llama-embed` takes `{query, corpus: <JSON list of strings>, pick: [indices]}` beside `{query, docs}`: hundreds of pools over one corpus no longer repeat every document in every dataset item (a 600-item mail-retrieval dataset was 100 MB that way). The corpus file is read once per loaded model.

**Fix: the `mail-retrieval` spec named a metric that does not exist (`peak_vram_mb`; it is `peak_vram_gb`), so the service refused to load it**
New `tests/unit/test_shipped_specs.py` parses every spec in `evals/specs/`, so a typo like this fails the gate instead of the page.
**face-tracks labels: stills stored with boxes in their own frame's pixels (branch `claude/project-thread-csasv3`)**
The first import (2026-11-27 01:30) showed non-faces on the Faces screens: face-tracks writes frames decoded at most 1600 px across but answers boxes in the video's pixels, and the store cuts crops from the file it is given in that file's pixels, so every still of a video wider than 1600 px was cut from the wrong place. `store` now scales each box and its landmarks by the frame's width over the video's and gives the frame's own size. Re-import: `unstore` then `store`.

**face-tracks labelling on the Faces screens instead of labels.toml (branch `claude/project-thread-csasv3`)**
Jonathan already names faces on the Faces screens, and the people named from photos can name most of the clips' faces for him; a text file of track groups could do neither.
- `scripts/evals/face_tracks_labels.py`: `store` puts each track's stills into the face store (app and tag `face-tracks-eval`, plus `face-tracks-eval:SET/clip-NN`, SET the proposal folder's name, which prefixes every ref so two sets never share a picture), one picture a still with the box and buffalo_l embedding face-tracks found. Storing alone suggests nobody (Codex), so each track's embedding is searched among confirmed faces and, when 60 % of its 10 nearest within 0.5 are one person, that person is suggested for its stills (their page's review); the rest are grouped with everything else; `--skip` clips stay out (tiny or unsure faces are the store's to hide: its faces_min_px and faces_min_score, PR #149). `unstore` takes a set out again (`POST /api/faces/images/delete`, #149). `build` reads the decisions back: confirmed is that person (`p<identity>`), rejected with nobody is not a face, anything else is ignored; a track whose stills are two people switches half way between them, so the generous setting's mixed tracks are labelled right. `regroup`, the contact sheets and labels.toml are gone.
**Faces: one bar for tiny and doubtful faces, kept by the store; deleting pictures (branch `claude/faces-bar-delete`)**
Jonathan: filtering tiny and low-confidence faces should be done here for every app, not left to callers; and the store needs a delete (to load a video eval's faces into the Faces screens and take them out again). Live store, read-only: of 100,436 faces, 13 % score under 0.7 and 10 % are under 40 px on their shorter side; every confirmed (3,236) and suggested (21,678) face is above both, since propose already left out faces under 0.7, but Unnamed groups and search had no bar.
- Settings `faces_min_score` (0.7) and `faces_min_px` (40), on the Settings page and in `PUT /api/settings`; `FaceStore.usable()` applies them in search, cluster, review, propose and merge suggestions. Faces under the bar are still stored, so a lower bar brings them back at once.
- `FaceStore.delete_images(ids, app, tag, dry_run=True)`, `DELETE /api/faces/images/{id}` and `POST /api/faces/images/delete`: a picture with its faces, embeddings, decisions, hints and its kept copy when no other picture shares it; counts first.
- Tests: `test_faces_store.py`, `test_faces_api.py`, `test_settings.py`, `test_server.py`, `web/tests/integration/App.test.tsx`.
**Text embeddings: role `text-embed`, runtime `llama-embed`, eval `mail-retrieval` (branch `mail-embed`)**
One vector per text for retrieval over kept email and chat messages; the model is chosen by an eval, like every other role.
- `runtimes/llamaembed.py`: llama-server with `--embedding` (same binary and files as the vision-language models), params `{texts}` (vectors, or an .npz via `out`) or `{query, docs}` (cosine scores in the documents' order); options `pooling`, `query_prefix`, `doc_prefix`, `dim` (Matryoshka truncation); vectors cached per loaded model, so the pools of a retrieval eval cost their new documents only.
- Models: qwen3-embedding-0.6b (the first pick), qwen3-embedding-4b, bge-m3, embeddinggemma-300m, nomic-embed-v1_5.
- Metrics `hit_at_1`, `hit_at_5`, `mrr` (rank of the item's `reference.answer` in the scored pool; ties count against it). Spec `evals/specs/mail-retrieval.toml` (candidates include no-instruction and 256-dimension variants of the first pick); the dataset is private and built outside this repo.
- Not deployed: the service needs a restart (by the deploys thread) to see the new role; the runtime was smoke-tested on CPU against the real binary.

## 2026-11-26

**Faces: suggested faces in rounds, most certain first, re-scored as a person confirms (branch `claude/faces-review`)**
One person had 5,583 suggestions: too many to look through. Measured first (read-only, live data): for the five people with most suggestions, the first round (top 50 by distance to the tightest group) sat 0.08-0.18 from it and every face Immich had clustered was in the person's main Immich cluster (46/46 to 50/50); a contact sheet of the largest showed one person throughout.
- `faces/store.py` `review`, `GET /api/identities/{id}/review?limit=`: the next round with each face's `distance`; basis `group` (cold start) or `confirmed` (3+ confirmed); rejected lookalikes left out; counts within 0.3/0.4/0.5.
- Once a person has 100 confirmed faces: a likeness picker (`NumberField`, `?min=` in the address, default 70 %) shows every suggestion at least that alike at once in the virtualised grid, with how many there are at each likeness (50-95 %), all confirmable in one action (`min_likeness` and `counts` on `/review`).
- Web: a person's page asks "Is this X?" with a round of 48, every face chosen, its likeness under each tile (`format.share`); Confirm N, or Confirm N and the unticked are not them; Undo while it waits; the full list moved behind "Browse every suggestion".
- Tests: `test_faces_store.py`, `test_faces_api.py`, `web/tests/integration/Faces.test.tsx`.

**page-build: a figure's own picture (branch `given-pictures`)**
strata-scan now sets every page of a book with no scans but its pictures and patterns, and keeps a coloured print (a cover, a hand-coloured frontispiece) in colour; `crop` cuts a figure from the scan in grey with its paper whitened.
- `runtimes/pagebuild.py`: a group's figure with an `image` (a picture file the app cut itself) is drawn from it, and `crop` leaves it alone. A path that is not a file is ignored and the figure is cut as before.
- `tests/unit/test_pagebuild.py`.

**Faces: confirm suggested faces on a person's page (branch `claude/faces-suggested`)**
The propose step (#143) writes `suggested` faces, but the People screen only showed confirmed ones.
- `faces/store.py`, `faces/api.py`: a person's `suggested` count beside `faces`; `GET /api/identities/{id}/faces` takes `offset`; `cluster` (and `POST /api/faces/cluster`) takes `suggested` (default true as before; false leaves out faces waiting on a suggestion).
- Web: a person's page has a Suggested section (200 a page, SelectableGrid; Confirm selected, Not this person, Confirm all gathered from every page; Undo while each waits); the People list has a Suggested column and the header counts them; Unnamed groups no longer show faces waiting on a suggestion; the photo panel moved up so a suggested face opens in its photo too.
- Tests: `test_faces_store.py`, `test_faces_api.py`, `web/tests/integration/Faces.test.tsx` (msw mock with suggested faces).

**faces: possible labels (`face_hints`) and proposing people from them (branch `claude/face-hints`)**
One global layer of decisions stays (owner, 2026-11-26); an app's possible labels sit beside it and only ever produce `suggested` faces.
- `db/models.py`, migration `7c41d9e2a0b3` (**new** table `face_hints`: app, picture, optional face, app_ref, name, status possible|confirmed, batch).
- `faces/propose.py` (**new**): the plan, pure numpy: seeds, densest-bunch centroid, who qualifies (10+ seeds, 85 % within 0.5; faces scored under 0.7 left out), one clearly closest face per person per picture, unnamed groups mostly in one person's pictures.
- `faces/store.py`: `add_hints`, `hints`, `propose` (dry run by default; a real run creates a person per unmapped app_ref and writes one undoable batch); `undo` takes hint batches; merge suggestions use suggested faces for a person with none confirmed (`basis_a`/`basis_b`).
- `faces/api.py`: `POST/GET /api/faces/hints`, `POST /api/faces/propose`.
- Tests: `tests/unit/test_faces_propose.py` (**new**), hints and propose in `test_faces_store.py` and `test_faces_api.py`.
- Docs: database.md#faces, progress.md (the measurements behind the thresholds).

**face-tracks labelling: name groups of tracks, not each track; blank ones are ignored (branch `claude/project-thread-csasv3`)**
The first generous pass on nine real clips (2026-11-26) gave 12 to 354 tracks a clip, 1,188 in all: too many to name one by one.
- `scripts/evals/face_tracks_labels.py`: `regroup` (run by `propose`, or alone on saved answers) groups each clip's tracks by embedding (average linkage at cosine 0.4; tracks seen together never share a group), one contact-sheet row a group with each track's best face and id; labels.toml names groups, with per-track fixes. A group or track left blank becomes `ignore` boxes.
- `evals/metrics.py`: an answered face on an `ignore` box that no label takes is not counted (MOT's "don't care" regions), so naming only the main people is enough.

**speaker-embedding is served: ECAPA in a worker venv of its own (branch `claude/project-thread-vao1r7`)**
strata-voice is getting an Upload screen for found recordings of its speaker, which hold other voices too; it keeps the sentences that sound like the speaker's studio takes, so it needs a voice embedding per sentence. The role was listed with runtime `speechbrain`, which nothing here ran.
- `workers/speaker.py` (**new**): SpeechBrain's `spkrec-ecapa-voxceleb` as a venv-worker. params `items: [{path, clip?}]` (a file named twice is decoded once); answer `{dim, embeddings, seconds}`, each vector L2-normalised, null for a stretch under 0.5 s, the middle 30 s of a longer one measured. Batches of 16.
- `models.toml`: `ecapa-voxceleb` runs as `venv-worker` (`worker`/`venv` `speaker`), used by strata-voice too; the role's description gives the params. The registry seed updates the row, as it did for Whisper's move.
- `scripts/setup_worker_venv.sh`: recipe `speaker` (torch and torchaudio 2.8 from PyTorch's CUDA 12.8 index, SpeechBrain 1.0.2 or later, numpy).
- `tests/unit/test_speaker_worker.py` (**new**, a fake encoder, and ffmpeg stood in for by a reader of generated WAVs: the unit runners have no ffmpeg and unit tests launch no processes; review, Codex); `tests/gpu/test_real_runtimes.py`: the real model on the test audio. Not yet run on the GPU machine.
- `README.md`: the role in "Roles served now".

**face-tracks: faces in a video followed from frame to frame (branch `claude/project-thread-csasv3`)**
A new role for strata-360 and strata-reels: one track per person per shot instead of a face per frame, so a person is named once per track and two tracks seen together are two people. Proposal: Claude Doc "Face tracks in video".
- `runtimes/facetracks.py` (runtime `face-tracks`, model `buffalo_l-tracks`): ffmpeg decodes the first frame at or after each tick of `fps` (yadif on interlaced frames only), buffalo_l finds and embeds the faces, a tracker joins them (`iou`, `iou-emb` the default, or `byte` with ByteTrack's second pass on unsure faces), ending tracks at `cuts` and after `max_gap_s`. Each face gets a quality (detection score x size x sharpness x frontal); a track's embedding is the quality-weighted mean; its best `stills` (at least `still_gap_s` apart) are saved as JPEG frames. Answers `together`, the pairs of tracks seen in the same frame.
- Baseline settings (5 fps, iou-emb, 3 stills) are first guesses: eval `face-tracks-home` is to choose them on labelled clips.
- Eval `face-tracks-home` (`evals/specs/face-tracks-home.toml`): fps 2, 5 and 10 and the three trackers, on real clips labelled with `scripts/evals/face_tracks_labels.py` (propose: a generous run, contact sheets and a labels file to fill in; build: the named tracks sampled every 0.5 s). Metrics `id_f1` (identity F1), `track_mixed`, `track_split`, `track_face_miss` in `evals/metrics.py`.
- Client `face_tracks`; tests in `tests/unit` and `tests/integration` (`test_facetracks_runtime.py`) and `tests/gpu`; added to pyright's strict list.

**shot-boundaries: shots down to 0.2 s (branch `shots-min-shot`)**
Eval `shots-vhs` rerun on omarchy after #129: `ffmpeg-scene-score` with `min_shot_s` 0.2 found all 50 cuts of the real tape with none false (cut_f1 1.000), 0.6 found 49 (0.991): the one left is a camcorder restart six frames after another. Jonathan: switch to it. One tape, nothing significant after Holm's correction; torn restarts made no extra cut there.
- `src/stratamodels/models.toml`: `min_shot_s` 0.6 to 0.2.

## 2026-11-25

**Normal and low work is queued in bulk; a single job is high priority; nothing is held for a batch (branch `claude/project-thread-ul9xch`)**
Six hours after the batch API went live nothing had been batched (434 Claude calls): every app sends a call and waits for it, so no burst ever formed, while each call sat 10 to 15 s in case more came (Opus calls waited 13.4 s on average, 1.7 s before).
- `batches.py`: no hold, no gap. Only a bulk call is batched: 20 or more on a Claude model (`batch=None`), always (`True`) or never (`False`). `Scheduler.submit_many` marks the jobs it batches (`batch = true` in their params); the batcher sends them at its next step. An item's own `batch` key, a preference's and a single job's are dropped.
- `POST /api/jobs` and `POST /api/run/{role}` are for one high priority job (someone waiting on it): any other priority is refused (400) with a pointer to `POST /api/jobs/bulk`, which takes normal and low work.
- Clients: `strata_models_client.submit` and `run` send a `high` job to `/api/jobs` and anything else to the bulk endpoint as a call of one; `run_many` is new. Evals queue their jobs in bulk with `batch=False` (they wait on each chunk and each verdict).
- Apps that queue many jobs should use `submit_many` and then wait on each id; they get the batch price only that way.


**A page of display type is set in each line's own face; missing symbols take a fallback face; no word set as a dot (branch `line-faces`)**
strata-scan's finished PDF kept 10 of the 1874 book's 25 set pages as scans. Eight are adverts, which hold five typefaces or more: one face for the page agrees with the scan's ink by 0.64 to 0.76.
- `runtimes/fontfit.py`: a page whose lines are of very different sizes (`is_mixed`: 90th percentile of x-height over 1.8 times the 10th) has each line screened in every face of the catalogue and fitted in full in its best three (`line_faces`); a face of its own must gain 0.02. Param `mix = false` keeps one face. Words carry their `face`. On three adverts the fit's F1 rose from 0.714 to 0.760, 0.679 to 0.785 and 0.705 to 0.810, in 51 to 103 s instead of 14 to 23. The test picks exactly the adverts and title pages among 26 pages of the 1874 book and 12 of the 1828 book, and no page of body type.
- `runtimes/pagebuild.py`: words are drawn in their own face; `cover_glyphs`: a character its face has no glyph for takes TeX Gyre Schola's, the rest of its word keeping the face (a footnote's dagger printed as a box or a blank; both pages of the 1828 book that lost theirs print them); `LEAST`: a word that overruns its box is set no smaller than 0.75 of its line ("a" boxed as a speck was a dot); `even_weight`: a block of body text in one face takes its median weight, so a line fitted lighter does not stand out.
- `tests/unit/test_fontfit.py`, `tests/unit/test_pagebuild.py`.

**font-match: a line whose capitals are measured as its x-height is not set half as big again (branch `line-sizes`)**
strata-scan's first finished PDF of a book had a line set 1.4 to 1.6 times too big on four of 25 pages ("Polly.-Whiskey!", "Dr.-Well sir I am a Doctor."), over the line above. A line's x-height is measured as the band of rows with over 40 % of its profile's peak ink; on a short line of tall letters that band reaches the capitals' tops (46 px against the page's 31), the fit starts from it, and it searches only 18 % either way.
- `runtimes/fontfit.py`: `_sizes0`: a line measured over `TALLER` (1.2) times the page's median x-height, and not in capitals, also tries the size at which that height is its capitals' and the page's own size (a line measured over two rows, 90 px, was set at 230 for 67), and the best fit wins. Only such lines: offered to every line, a misread line of body type ("name Poxca?") took the smaller size.
- 18 pages of the 1874 book in one face, old and new code: every page's F1 the same or better, 22 lines changed size by over 8 %. Three lines that changed fit slightly worse ("the well.)" from 0.80 to 0.77, which takes the size of the lines round it; the others by 0.006 and 0.002).
- `tests/unit/test_fontfit.py`: a set line that the old code sets at 52.8 px for 40, and when a second size is tried.

**shot-boundaries: no false cut on the second frame of a clip (branch `shots-clip-lead-in`)**
Eval `shots-vhs` run through the service on omarchy gave every ffmpeg candidate one false cut, 0.04 s into a window without cuts, which put TransNet V2 first; the whole tape has none there. yadif has no frame before the first it is given, so on fine stripes the second frame scores as a cut against it.
- `runtimes/scenes.py`: when deinterlacing, the second frame is never a cut (its score is still answered). A shot one frame long at the very start is not something to cut.
- `tests/unit/test_scenes_runtime.py`.

**Less held while idle: analyses in a process of their own, idle models unloaded, freed memory given back (branch `claude/idle-usage`)**
On omarchy the service sat with 10 GB of VRAM held by models unused for hours, 10.5 GB of its own RAM and one core at work for up to an hour after a restart.
- `evals/process.py`: **new**. A slow (or never run) analysis runs in a child process, nice 15, one numerical thread, no GPU: it does not hold the service's GIL and gives its memory back. Analyses under 1.5 s stay in the service. `Summaries.stop` ends it when the service stops.
- `evals/codehash.py`: **new**. A kept analysis is redone when the code that decides it changes: the functions reachable from `core.analyse` and the experiment's own metrics, by syntax tree (no comments, docstrings or layout). Before, any byte of five whole files redid every experiment, and `ink.py` and `similarity.py` did not count. The first start redoes them all once more, as the hash itself is new.
- Setting `idle_unload_min` (30; 0 = never; Settings page): a model no job has used for that long is unloaded, GPU and CPU models alike; one with a job queued stays.
- `memory.py`: **new**. At start glibc keeps at most 4 arenas and maps allocations from 1 MB up on their own; at most once a minute, after jobs or unloads, freed pages go back (`malloc_trim`, about 0.1 s). Measured on six real font-match pages: 1,508 MB resident at the end, 965 MB with a trim, 945 MB with both, in the same time (352 to 354 s). `GET /api/memory` shows what the process holds.
- `fontfit.unload` drops its caches of drawn words (up to 0.5 GB) and fonts: cleared and trimmed, the same process went to 62 MB.

**llama-server keeps at most 1 GB of old prompts in RAM (branch `claude/llama-cache-ram`)**
llama-server's prompt cache is 8 GB by default. On omarchy the Qwen3.5-9B server held 9 GB of RAM (6.6 GB resident, 2.7 GB swapped) after 100 jobs, and 8.5 GB 16 minutes after a restart, filled by 39 jobs whose photos rarely repeat.
- `runtimes/llama.py`: `--cache-ram 1024` (`CACHE_RAM_MB`) before the model's own `args`, so a model can still set its own. The reuse of a prompt's shared beginning inside the running slot is separate and stays.

**Claude Message Batches API, automatic for bulk jobs: half price (branch `claude/project-thread-ul9xch`)**
For bulk work that can wait (an archive of photos to caption, an eval's cloud candidates), the same Claude call costs half through the Batches API and comes back within 24 hours (most within one). It is automatic: jobs for a Claude model that keep arriving (less than 10 s apart) are held, and once they stop (or 10 000 are held, or the oldest has waited 5 minutes) 20 or more go as one batch; fewer run at once as before. `batch = false` in a job's params opts out, `batch = true` always batches, and a `high` priority job is never held. Nothing else changes for an app: it submits and waits as before, and gets the same result plus `batch` (the vendor's id).
- `src/stratamodels/batches.py`: **new**. The batcher holds those jobs out of the CPU lane (`gap_s` 10 s, `max_wait_s` 300 s, `min_jobs` 20, `max_jobs` 10 000, `max_bytes` 200 MB; the API takes 256), lets go the groups too small to batch, polls each open batch every `poll_s` (60 s) and finishes every job from its outcome. Jobs are `running` while in a batch, their `note` naming it; `/api/status` lists the open batches. On a model without a batch API the flag is dropped and the job runs at once.
- `runtimes/claude.py`: `batch_request`, `batch_submit`, `batch_poll`, `batch_results`, `batch_answer`; `run` split into `_request` and `_finish`, which the batch path shares. The worst case of an entry is bounded without `count_tokens` (that would upload every picture twice): a token per byte of text, 10 000 per picture, 2 000 of framing.
- `spend.py`: `cost`/`worst(batch=True)` at the batch discount (`BATCH` = 0.5, or the price table's `batch`); `reserve_many` checks a whole batch's worst cases against the budget once (jobs past what fits fail with OverBudget, the rest go); `hold` takes a hold back after a restart without a check. Every entry is still its own `api_calls` row, at the price it was billed, its request naming the batch.
- `db/models.py`, `migrations/20261125_3531dcac671a_…`: table `api_batches` (provider, model, jobs and their held worst cases, the vendor's id, status and counts). Applied when the live service next restarts.
- `store.py`: batch rows, `add_many`; `recover` leaves the jobs of an open batch running, and the batcher picks them up again at start (a batch written but never confirmed sent fails its jobs).
- `scheduler.py`: the batcher, stepped on its own thread every 5 s; `_run` drops the flag. `submit_many`: many jobs on one role in one call and one transaction, checked before any is queued (`POST /api/jobs/bulk`, client `submit_many`), decided at the batcher's next step instead of after the gap.
- Billing split: every ledger row says whether it went in a batch (`api_calls.batch`, the vendor's id). `/api/spend` gives each key's `batch_spent`, `batch_calls` and `batch_saved` (what those calls would have cost more made at once); the breakdown and the series carry `batch_calls`/`batch_cost_usd`; `/api/spend/calls?batch=true|false` filters the log. The Cloud page shows it under each budget, as a column of the breakdown, a "Spend in batches" chart, a "Sent" column and filter in the request log, and the batch id in a call's detail.
- `evals/core.py`: `batch` is left out of an eval's result keys (how it was sent does not change the output).
- `tests/unit/test_batches.py`: **new**, the vendor faked (`cloudfakes.FakeBatches`).

**Eval `shots-vhs`: the rival shot detectors as candidates (branch `claude/project-thread-avddmb`)**
#123 (rival detectors) and #124 (the real tape's eval) are both merged; this puts the one into the other, so the eval runner can score them on the tape as it did by hand.
- `evals/summaries.py`: the summaries' log goes to stderr, not stdout. CI on this branch failed `test_smear_kernel` because a server test's background warm-up printed "eval summary fake-pipe: 3.8 s" into the TOML that test captured from stdout; the line came from another test, so it fails at random on a slow runner.
- `evals/specs/shots-vhs.toml`: candidates transnetv2-0.5, transnetv2-0.3, adaptive-3 and adaptive-2. They have no search for stretches with no picture (the ffmpeg runtime's `blank`), so the tape's lost signal counts against them; the spec says so.

## 2026-11-24

**Role `chapter-name` and preset `chapter-name-v1`, for strata-reels' chapters (branch `claude/project-thread-fejz06`)**
strata-reels now groups a tape's scenes into chapters (runs of scenes of one occasion) with its own deterministic code, and asks for each chapter's title and summary. The prompt is model work, so it lives here as `scene-describe`'s does, and a role lets an eval change the model without touching the app. It reads text only: the scenes' descriptions and speech, never the frames again.
- `src/stratamodels/runtimes/presets/chapter-name-v1.md`, `chapter-name-v1.schema.json`: **new**. `{context}` is the chapter's scenes in order (start, length, summary, activity, setting, tags, guesses, people and speech). It answers `title`, `summary`, `inferred` (each guess with what it rests on: spec S4), `tags` and `mixed` (the scenes look like more than one occasion, so the app can show the grouping is doubtful). Real people are never named.
- `src/stratamodels/models.toml`: role `chapter-name` on Qwen3.5-9B (local: family tapes), and the role added to Qwen3.5-9B and Claude Haiku 5.5 so an eval can compare them.
- `tests/unit/test_llama.py`: the preset sends no image, fills the context and carries its schema.
- `README.md`: the role's row. Not measured: the eval needs chapters a person has named.

**shot-boundaries and scene-describe on a real VHS tape: threshold 0.2, the lost signal, preset v2 (branch `shots-vhs`)**
strata-reels' pipeline ran on a real 21-minute tape on omarchy; numbers in `docs/progress.md`.
- `runtimes/scenes.py`: stretches with no picture (`row_variation`, `blank_runs`, `widen_blank`; params `blank`, `blank_min_s`) count as black, and one that flashes is one stretch with no cut inside: the lost signal at a tape's end made 7 false cuts. One ffmpeg run, its frames split into the scored stream and 16x12 grey.
- `models.toml`: `ffmpeg-scene-score` threshold 0.3 to 0.2 (49 of 50 cuts of the tape against 46, 70 of 84 of the spliced race files against 54, none false). `min_shot_s` stays 0.6: 0.2 finds the fiftieth cut, but one tape is little to split torn restarts on.
- `scripts/evals/marked_shots.py`, `evals/specs/shots-vhs.toml`, `tests/unit/test_marked_shots_builder.py`: **new**. Eval `shots-vhs`: windows of one real tape whose cuts were marked by eye (private, in the data directory).
- `runtimes/presets/scene-describe-v2.md`, `.schema.json`: **new**, the role's preset now. v1 talked of tracking lines, so it found them in all 40 scenes; v2 says what each fault means and that the frames are of one scene the camera moves through, and does not count people in photographs. v1 stays for what was asked with it.
- Tests: `test_scenes_runtime.py` (unit and integration: a flashing, snowy stretch is one black shot), `test_llama.py`, `test_real_runtimes.py` (preset v2).

**Rival shot detectors: TransNet V2 and PySceneDetect beside the ffmpeg baseline, in eval `shots-spliced` (branch `claude/project-thread-avddmb`)**
Jonathan asked for TransNetV2 and PySceneDetect as competing shot-boundary detectors, scored against the ffmpeg scene score that serves `shot-boundaries` now. They run as one venv worker, so torch, OpenCV and PySceneDetect stay out of the service's dependencies. The role's model is unchanged until the eval has been run on real footage.
- `src/stratamodels/workers/shots.py` (**new**): engines `transnetv2` (the MIT PyTorch port `transnetv2-pytorch` 1.0.5, the authors' weights in its wheel; its 100-frame windows streamed, so a three-hour tape is not held in memory), `adaptive` and `content` (PySceneDetect 0.7.3's AdaptiveDetector and ContentDetector, their own minimum scene length off). One ffmpeg pass decodes the frames for the engine (after yadif, like the baseline) and lists every frame's time and the black stretches, so the answer has the baseline's shape (`cuts`, `shots`, `black`, `fps`, `frames`, `duration`) plus `transitions` (TransNet V2's runs longer than a frame), `device` and `settings` (every setting the job ran with). The baseline's rule (of cuts under `min_shot_s` apart the strongest wins) is applied to every engine. A TransNet V2 cut is on the frame after its run's peak: on the test video the peak is the old shot's last frame.
- Review (Codex): the PySceneDetect engines' frame height was left to ffmpeg's `scale=W:-2` while the worker read frames by a height it worked out itself, which could differ (1920 x 1080 at 272 across: 154 against 152, or a phone video stored on its side) and mix rows of two frames. The worker now works out the height (halves rounded up like ffmpeg, turned for a 90 or 270 degree rotation) and gives ffmpeg that exact size.
- Scored on omarchy (results in `docs/progress.md`): the tuned ffmpeg baseline keeps the role for tapes (no false cut on the real tape), the rivals find more spliced near and far cuts. Fixes from that run: `transnetv2`'s `vram_gb` 0.5 to 1.6 (torch reserved 1,468 MB at its peak on a 21-minute tape); the size probe is read as JSON, so a stream ffprobe lists twice (the spliced MP4s) no longer fails the PySceneDetect engines.
- `src/stratamodels/models.toml`: models `transnetv2` (GPU, 1.6 GB), `transnetv2-cpu`, `pyscenedetect-adaptive` and `pyscenedetect-content`, all with role `shot-boundaries`.
- `scripts/setup_worker_venv.sh`: recipe `shots` (torch from the CUDA 12.8 index, transnetv2-pytorch, scenedetect, opencv-python-headless).
- `evals/specs/shots-spliced.toml`: candidates transnetv2-0.5, transnetv2-0.3, transnetv2-cpu, adaptive-3, adaptive-2 and content-27.
- Tests: `tests/unit/test_shots_worker.py` (**new**: settings, TransNet V2's windows against its own `predict_frames` padding, runs to cuts, the run path with stand-ins for torch, the network and PySceneDetect), `tests/integration/test_shots_decode.py` (**new**: the real ffmpeg decode on the four-shot video, with a stand-in scorer), `tests/gpu/test_real_runtimes.py` (each of the four models through the registry, skipped without the shots venv). Checked by hand in a scratch venv with the real libraries (torch 2.15 on the CPU): all three engines find the four-shot video's cuts at 2, 3 and 5 s to the frame, and a clip from 1.5 to 5.5 s answers them in the file's time.
- `README.md`, `docs/evals.md`, `docs/progress.md`, `docs/implementation-plan.md`: the rivals named where the plan said they would come.

**ocr-fix: a reader's boxes with a Claude model's text, one `ocr` answer (branch `claude/project-thread-dvu0cz`)**
ocr-lines on omarchy (20 pages): Sonnet reading found every printed line (0.01 % character errors, $0.015 a page) and Haiku 99.8 % (0.3 %, $0.0008), but neither gives boxes; docTR boxes 99 % of the print with 1.1 % character errors. Jonathan: continue, so both in one answer.
- `runtimes/ocrfix.py` (**new**, runtime `ocr-fix`, CPU lane): reads the page with its `reader` model (or corrects a given `ocr` answer), shows its fixer (a vision-language model) the page and the numbered lines (preset page-text-fix-v1), and answers the reader's answer with each corrected line's text: words keep their boxes when the count is the same, else share the line's box by length; an emptied line goes to `unread`. A failed fix answers the reader's text (`fixer.error`). `cost_usd` is the fixer's.
- `workers/ocr.py`: option `device = "cpu"`. Models `doctr-db-parseq-cpu` (the reader inside a CPU-lane job), `doctr-haiku-fix` and `doctr-sonnet-fix`.
- Eval `ocr-lines`: candidates doctr-haiku-boxes, doctr-sonnet-boxes and tesseract-haiku-boxes (the item's Tesseract reading corrected).
- Tests: `test_ocrfix.py` (**new**). `test_eval_api.py`: the pairs test counted distinct items from 30 random draws (> 20 of 40), which failed on some seeds (CI, seed 4182920893, on main too); it now checks that no pair is offered twice while unjudged ones remain. `test_blind_judging` forged a token by ending it in "abc", which a real signature ends in 1 time in 4,096 (CI); it now changes the last character.

**Role `scene-describe` and preset `scene-describe-v1`, for strata-reels' scenes (branch `claude/project-thread-36vaj1`)**
strata-reels' plan step 3 gives each scene of a tape a short description. The prompt is model work, so it lives here like `photo-caption`'s, and a role lets an eval change the model without touching the app. Spec S4 asks that observed facts and inferences stay apart, so the schema has two lists: `observed` (seen in the frames or said in the speech) and `inferred` (each guess with the evidence it rests on).
- `src/stratamodels/runtimes/presets/scene-describe-v1.md`, `scene-describe-v1.schema.json`: **new**. The frames of one scene in time order, plus `{context}` (the scene's length, shots and transcript). It answers `summary`, `observed`, `inferred`, `setting`, `people`, `children`, `activity`, `tags` and `picture` (quality and the faults a tape shows). Real people are never named.
- `src/stratamodels/models.toml`: role `scene-describe` on Qwen3.5-9B (local: these are family tapes); the role added to Qwen3.5-9B and Claude Haiku 5.5, so an eval can compare them. Qwen's `used_by` names strata-reels.
- `tests/unit/test_llama.py`: the preset sends every frame, fills the context and carries its schema.
- `tests/gpu/test_real_runtimes.py`: `scene-describe` through the registry on the real model, three made-up frames and a context, answered in the preset's schema (skipped without llama-server; not run yet: the GPU machine was offline).
- `README.md`: the role's row. Not measured yet: the eval needs scenes a person has judged, which strata-reels' chapters screen (its step 4) will give.

**Role `write`: new short texts to a brief, for strata-voice's recording prompts (branch `claude/project-thread-cvjjmf`)**
strata-voice's step 3 has a cloud model write candidate recording prompts (natural en-GB sentences aimed at sounds, sentence types and styles its recordings still lack), which a local coverage ranker then orders. An app asks for a role, so the choice of writer belongs here rather than in the app.
- `src/stratamodels/models.toml`: role `write` (Claude Sonnet 5.5 by default, not yet measured against Haiku), and `write` in the roles of the cloud text models (Claude Haiku, Sonnet and Opus, Gemini Flash and Argon, Nemotron) so a job may name one of them instead. No runtime change: `claude-api` already takes `prompt`, `system` and `schema`.
- `tests/gpu/test_real_runtimes.py`: `test_write_role_follows_a_brief_and_a_schema` runs the role's model on a short recording-prompt brief with a JSON schema and checks the answer; it skips without the anthropic SDK and `ANTHROPIC_API_KEY`, like the GPU suite's other gated tests.

**font-match: masks bounded by bytes and no fit on misread streaks; eval candidates can leave item inputs out (branch `claude/project-thread-dvu0cz`)**
At 07:37 the kernel stopped the whole service: a strata-scan font-match job held 33 GB of RAM and 69 GB of swap. Tesseract had read a 40 x 1,863 px streak as "Seater", the fit sized it at 4,140 px (up to 143 MB a mask), and `render_word`'s cache was bounded by its count (65,536), not by bytes. Separately, ocr-lines' cloud readers failed every page with `unknown params ['ocr']`: the page-layout items carry a Tesseract reading for page-build.
- `runtimes/fontfit.py`: `render_word` keeps its masks least recently used first within 512 MB (`RENDER_CACHE_BYTES`; a mask over an eighth of that is answered but not kept). `Scan` drops a word of three or more letters whose ink is over 3 times taller than wide, and a line whose x-height is over 8 times the page's median (not the picture's height: a cropped one-line block is all line); the answer's new `skipped_lines` names them.
- `evals/core.py`: a candidate's `without = [...]` leaves those item input fields out of its job (after its stages too); the key changes with it (a pipeline's key names `without`, since a field its stage makes is not in the key's params). `evals/specs/ocr-lines.toml`: the three cloud candidates have `without = ["ocr"]`, so their failed rows are not reused: the next run makes them anew.
- Tests in `test_fontfit.py` and `test_eval_pipeline.py`.

**Evals list: no settings read per item, one outputs query, and no outputs loaded (branch `claude/project-thread-rri5uy`)**
Jonathan: the evals list is slow, and it should not be calculating anything. It did no analysis, but one `GET /api/evals` ran 641 SQL statements on omarchy, 503 of them the same read of the `settings` table (`settings.data_dir()`, asked for per item by every "{data}" param in `expand()` and by `datasets_dir()`), and while the background analyses (`Summaries`) held the GIL each statement waited its turn: 2 to 20 s on the day, over 100 s earlier. Outside the service with a thread holding the GIL: 47 s before, about 16 s with the first two fixes.
- `settings.py`: the table's rows are kept for `TTL_S` (5 s), and dropped at once on a save in this process or a `bind` (a CLI `settings set` shows within 5 s).
- `evals/core.py`: `cached_failed(engine, keys)` reads only key and whether it failed (in chunks of 2000), for counts and to-do lists; `run` and `/api/evals/{name}/progress` use it too instead of loading every output's JSON.
- `evals/api.py` `get_evals`: each dataset read once however many experiments share it, and all experiments' outputs counted in one query.
- Not done here: the analyses still run in the service process, and their cache is keyed on the evals source files, so a deploy touching `metrics.py` redoes all of them (page-layout 1129 s, page-rebuild 1080 s), slowing every endpoint meanwhile.
- Tests: `test_settings.py` (rows kept for the TTL, fresh after a save), `test_eval_core.py` (`cached_failed`), `test_eval_api.py` (the list counts outputs after a run).

**ocr: answers keep the layout the reader found, docTR as a detect-then-read reader, and eval ocr-lines (branch `claude/project-thread-dvu0cz`)**
Jonathan: the `ocr` capability is flawed if it can miss text, and are we losing what the model knows by keeping only text? Tesseract psm 3 never read the last line of the leaf034 advert ("AND GUTTA PERCHA GOODS."); docTR, which finds each word with a detector before reading it, read every line of that page (and BLITZ where Tesseract read BUOITZ). The answer kept lines and words with boxes but dropped the rest: Tesseract's paragraphs and its picture blocks, docTR's blocks.
- `runtimes/tesseract.py`: lines carry `para`; the answer has `blocks` (every block of Tesseract's layout analysis, kind "text" or "picture" when nothing was read in it) and `unread` (always empty: Tesseract reads every word it finds).
- `workers/ocr.py` (**new**, venv-worker, venv `ocr` from `scripts/setup_worker_venv.sh ocr`: torch and python-doctr): docTR (Apache-2.0) DBNet + PARSeq as the `ocr` answer, with `blocks`, `unread` (word boxes read as nothing) and, with option `layout`, `regions` from docTR's layout detector (DocLayNet classes). Tesseract's own params are refused. Models `doctr-db-parseq` and `doctr-db-parseq-layout` (not a role default). CPU 3-14 s a page on the 20 page-layout pages.
- `evals/metrics.py`: `line_recall` (reference lines found: half a line's words, in order first and then by bag, each read word used once) and `print_read` (the scan's ink in the labelled text blocks inside the reading's line boxes; none for a reading without boxes).
- Eval `ocr-lines` (**new**, dataset page-layout, primary line_recall): Tesseract psm 3/4/11 and upscale, docTR with and without layout, docTR under Haiku's correction, Haiku and Sonnet reading. `ocr-hard` gains line_recall and the psm11, doctr and doctr-haiku-fix-v2 candidates.
- Client `ocr` docstring. Tests: `test_ocr_worker.py` (**new**, fake docTR modules), `test_tesseract_runtime.py`, `test_eval_metrics.py`.

**Rebuilt pages: no line drawn far bigger than its words; figure F1 leaves out the rules page-build found itself (branch `claude/project-thread-dvu0cz`)**
Jonathan judged page-rebuild pages and found overlapping and missing text (ward1874-leaf034). A font fit takes a line's size from its first word, and Tesseract boxed "FOR" with a descender of the line above, so "FOR YOUNG LADIES AND MISSES" was set at twice its size over the heading. The missing text is a line Tesseract never read: that is the `ocr` capability's to fix (an eval on the hard pages), not a fallback here.
- `runtimes/pagebuild.py`: `_shrink`: a word is set no more than 5 % wider than Tesseract's box for it: overrun shared by a line (its median) scales the line, a word still too wide (a corrected word longer than the one read) is set smaller alone. The answer's new `scan_figures` lists the figures `rules` found in the scan.
- `evals/metrics.py`: `figure_f1` leaves out `scan_figures`: they are not a reader's finds (scoring them took the full rebuild's figure F1 from 29 % to 13 %).
- `workers/phonics.py`: `period` takes the shortest lag within 1 % of the best correlation: a steady tone correlates as well at twice its period, and the argmax picked either by rounding (the macOS leg of this PR's CI found 320 samples for 160).
- Tests in `test_pagebuild.py`, `test_page_metrics.py` and `test_phonics.py`.

**Eval speak-consonants: the default cut is the baseline**
The first live run (2026-11-24, 150 jobs, none failed) scored sound_pure 100 % for kokoro-alice-cut, 96 % for emma-cut and emma-cut-short, 88 % for emma-cut-i, 76 % for lewis-cut and 0 % for the sound said alone. Blind pairs against that 0 % baseline could not tell the cuts apart, so `kokoro-emma-cut` is now the baseline and the pairs compare the cuts with each other. kokoro-emma-alone stays as a candidate for the metrics, with `judge = false` so it is in no new pair.

**speak: `sound`, a phonics consonant said pure ("mmm", not "muh"), and eval speak-consonants (#111)**
Kokoro asked for a lone consonant in IPA gives about 20 ms of it and then a vowel (#110). Said at the start of a syllable it comes out whole, so the role now says a carrier (the sound then /ɑː/) and cuts the sound from before the vowel. Tried on the 25 consonants of Letters and Sounds in a cloud container (CPU, kokoro-onnx 0.6): with bf_emma 24 pass the purity check (none said alone); bf_alice 25, bf_isabella 22, bm_lewis 19, bm_george 13 to 16 (Kokoro's male voices give weaker nasals and h). Not yet listened to: the eval's blind judging decides.
- `workers/phonics.py` (**new**, numpy only, shared by the worker and the metrics): the 25 consonants and how each is said; the vowel onset (each frame's log spectrum against the vowel's, the loud frames); within it a hiss's high-band run or a nasal's low-band run; `hold` (grains at whole pitch periods for a voiced sound, at random for noise); `measure` (high, low, voiced, vowel_leak) and `pure` (a rough pass or fail per kind).
- `workers/tts.py`: params `sound`, `carrier` (default "ɑː"; "" says it alone, the baseline) and `hold_s` (default 0.5); a vowel is said as written. The result has `sound` {ipa, kind, carrier, span_s, held_s} and the measures. Kokoro only.
- Eval `speak-consonants` (dataset `phonics-consonants-25` from `scripts/evals/phonics_sounds.py`): metrics `sound_pure` and `vowel_leak` (evals/metrics.py), blind judging against the sound said alone. `--recordings DIR` copies a person's recordings in as model `phonics-person` (runtime `recorded`, by sound), the candidate the models are compared with.
- Tried and dropped: holding the consonant inside Kokoro (its duration predictor's output exposed and raised in the ONNX graph: a held /s/ comes out as a vowel), a coda carrier (/ɪʃ/: Kokoro's trailing breath gets in), and forced alignment with wav2vec2 espeak CTC (its spikes give where a sound is, not how long). That recogniser also hears little in an isolated sound, so it is not a judge here yet.
- `pyproject.toml`: tts.py and phonics.py may hold IPA in docstrings (RUF002, RUF003). Client `speak` docstring.
- Tests: `test_phonics.py` (**new**, synthetic hiss, hum, burst and vowel in `tests/utils/sounds.py`), `test_tts_worker.py` (sound), `tests/gpu` (`test_speak_pure_consonants_on_kokoro`).

## 2026-11-23

**speak: `phonemes`, IPA said as written, for the sounds of phonics (branch `claude/project-thread-8d9l62`)**
Flashtap asks for recorded clips of its prompts and of each phonics sound (/iː/, /ʃ/...) in a UK voice. A word goes through Kokoro's own phonemizer, but a sound on its own has no spelling to give it, so the role takes IPA too. Tried on all 44 sounds of Letters and Sounds with kokoro-v1 (bf_emma): vowels and diphthongs come out as themselves; a lone consonant does not. /ʃ/ and /s/ come back as 20 ms of hiss and then a vowel (87 % of the energy under 1 kHz, where a fricative has most of it above 2.5 kHz), and lengthening it (`ʃːː`) gives vowel, hiss, vowel. So pure consonant sounds still need a person's recording; Flashtap records them in its own app.
- `workers/tts.py`: param `phonemes` (Kokoro only, `is_phonemes=True` in kokoro-onnx, no phonemizer); `text` becomes optional and is only the label when phonemes are given; `wpm` and `fit_s` are refused with phonemes (they count syllables in text); another engine refuses phonemes by name.
- `workers/tts.py`, fixed: with `tries` and a target, once a later take was kept, the next one was that seed plus k (0, 1, 3 when the second take won), not the docstring's seed..seed+tries-1. Now base + k.
- `client/strata_models_client`: `speak` says so.
- Tests: `tests/unit/test_tts_worker.py` (**new**: fake Kokoro, Chatterbox and Qwen3-TTS models record what they were fed; phonemes, every refusal, the pace target, the best of several takes, a stretch), `tests/gpu/test_real_runtimes.py` (`test_speak_ipa_on_kokoro`).

**FLUX.3 Klein expands every prompt with BFL's upsampler first (branch `flux-upsampler`)**
FLUX.3 Klein's model card says to always run its prompt upsampler; round 2 of eval image-models had expansion ahead of raw prompts in Jonathan's judging, and he chose to switch (2026-11-23).
- `scheduler.py`: a model whose options name an `upsample` step (role, model, params) gets a text job queued first with the job's prompt; the picture job waits for it (`__after__`), takes its answer as the prompt, and its result keeps `upsampled` (what was typed, what was drawn from, the step's model, time, or why the prompt was used as typed). `upsample = false` in a job skips it, as do edits with reference pictures.
- `models.toml`: `flux3-klein` upsamples with `flux3-klein-pup` and system preset `image-prompt-bfl` (greedy).
- `evals/core.py`: eval jobs send `upsample = false` unless the candidate's params say otherwise (not part of the result key), so every eval output stays what its spec says.
- Generate page: an "Expand the prompt" box under Advanced (on by default) and the expanded prompt under the picture.
- Tests in `test_scheduler_upsample.py`, `Generate.test.tsx`.

**Page rebuilds draw the CFF faces (TeX Gyre, Latin Modern) through a TrueType copy (branch `claude/project-thread-dvu0cz`)**
The page-rebuild run failed every page fitted in TeX Gyre Schola (24 failures, 7 of 20 pages for each fitted candidate): the CTAN faces of `runtimes/fonts.toml` are CFF OpenType, which fontfit reads through FreeType but ReportLab refuses ("postscript outlines are not supported").
- `runtimes/pagebuild.py`: `truetype(path)`: a CFF font is converted once to `<stem>.truetype.ttf` beside it (fontTools' otf2ttf recipe: cubic outlines to quadratic within a thousandth of an em) and drawn from that; TrueType fonts are used as they are. Every font a job draws with goes through it.
- `pyproject.toml`, `uv.lock`: `fonttools` (MIT) is a runtime dependency. The deploy needs `uv sync`.
- Tests in `test_pagebuild.py` (a CFF font built with fontTools is drawn, and its copy is reused). Checked by hand on the real Schola and Latin Modern files.

**Page layout default: Opus regroups Tesseract's lines when a page is rebuilt (branch `claude/project-thread-dvu0cz`)**
The page-layout eval's pick (opus-fix-v2, 2026-11-15: block_f1 96.5 % on 20 pages against Tesseract's 64 %, $0.033 a page) was never made the default, so an app sending a plain OCR answer still got Tesseract's blocks.
- `runtimes/pagebuild.py`: a model whose options name a layout model (`group`, with `group_preset` and `group_tokens`) asks it for the `groups` of a plain `ocr` answer (the numbered lines and the picture), then draws as with given groups. `group = false` in a job draws Tesseract's blocks; a failed call (budget, network, no blocks, no picture) does too, as does an answer that fits the preset's schema but not the page (line numbers out of range, a malformed figure box: Codex review), and the answer's `grouper` says why. The answer carries the call's `cost_usd`.
- `models.toml`: model `pagebuild-opus-layout` (`group = "claude-opus-5-5-api"`, preset page-layout-fix-v2) is the `page-build` role's model. `pagebuild` stays, drawing only: every eval candidate names it, so the page-layout and page-rebuild baselines and runs are unchanged.
- Tests in `test_pagebuild.py`; `docs/evals.md` (Page rebuild).

**Jobs record the model settings they ran with; the client returns them (issue #103, branch `claude/project-thread-3e79cp`)**
strata-reels keeps the model, version and config on every inferred item and keys its cache on them. The job row had only the model key, which stays the same when `models.toml` changes its options (`ffmpeg-scene-score`'s `threshold`), and `run()` dropped which model served the job.
- `jobs.options` and `jobs.settings_hash` (**migration** `d32954a09201`): set when a run starts (`Scheduler.dispatch`), from the model as it runs: its load options (`models.toml`'s merged with the job's own variant `options`) and `registry.settings_hash` (12 hex digits of sha256 over runtime, model file and options). Recorded at start, not submit, so an edit while the job waits counts. Leases and older rows keep null. The job row in the API carries both.
- `GET /api/registry`: every model and role has `settings_hash` (a role: its model's).
- `client/strata_models_client`: `run_with_provenance(...)` returns `(result, {model, options, settings_hash, job_id})`; `provenance(job_row)` reads the same from a row; `role_settings(role)` returns `{model, settings_hash}`. New names, so `run` and `role_model` callers are untouched. strata-python's `clients.models` has the same calls, typed (strata-python PR #49).
- Tests: `test_scheduler.py` (recorded at start, changes with options under the same key, variants, leases), `test_registry.py` (what the hash covers), `test_service.py` (the client against the real service, on the shot-boundaries role).

**Shot-boundaries role: ffmpeg scene-score baseline, cut metrics and the `shots-spliced` eval (branch `claude/project-thread-1p0er6`)**
strata-reels, the new video editor, needs its tapes split into shots, and its model work belongs here. This serves the plain baseline on the CPU and sets up the eval that learned detectors will be measured by; no new dependencies.
- `runtimes/scenes.py`: **new** runtime `ffmpeg-scenes`: per-frame scene scores from ffmpeg (yadif, 160 px), cuts at a threshold with a minimum shot length, black stretches, an optional clip and every frame's score on request. Answer times are the file's seconds.
- `runtimes/__init__.py`: registered, with no Python needs; `available()` reports a missing ffmpeg. `models.toml`: role `shot-boundaries`, model `ffmpeg-scene-score` (threshold 0.3, min_shot_s 0.6, width 160, deinterlace on). `pyproject.toml`: the runtime is in the strict pyright list.
- `evals/metrics.py`: `cut_miss`, `cut_false`, `cut_f1` (cuts matched one to one within 0.5 s or the item's `tolerance_s`), and `match_cuts`. After review: the matching is the largest one (an in-order walk), not nearest pairs first, which could strand two cuts that both had an answer in reach; a failed job scores F1 0 on a one-shot item too. The runtime drops black stretches shorter than `black_min_s`, which blackdetect's metadata does not (one still black when the clip ends is kept: it may go on).
- `evals/specs/shots-spliced.toml`: **new** eval: the baseline against threshold 0.2 and 0.4 and 320 px; primary `cut_f1`.
- `scripts/evals/spliced_shots.py`: **new** dataset builder. Jonathan asked for known cuts instead of hand-marked ones, so it splices stretches of uncut camera files (the race footage) into videos at exact frame counts: items of `files`, `far` and `near` cuts (`tags.kind`), the near ones a jump of 2 to 12 s within one file, which looks almost the same on both sides. This replaces a first builder that read hand-marked tape cuts from a `shots.toml` (not kept).
- `client/strata_models_client`: `shots(path, app, ...)` shortcut; `client/README.md` lists it. `README.md`: the role in the served table.
- Tests: `tests/unit/test_scenes_runtime.py` and `tests/unit/test_spliced_shots_builder.py` **new**, cut metrics in `test_eval_metrics.py`; `tests/integration/test_scenes_runtime.py` and `tests/integration/test_spliced_shots.py` **new** (real ffmpeg: generated video, and two generated camera files spliced, whose cuts the runtime finds to the frame; paths compared by parts, so the builder tests pass on Windows) and a client call in `test_service.py`. `.github/workflows/integration.yml` installs ffmpeg beside Tesseract.
- Docs: `docs/evals.md` (Shots section, and subjective cuts as a later eval), `docs/implementation-plan.md` (M5b: learned detectors as venv workers, subjective cuts), `docs/progress.md`.


**An eval page never hangs on its first analysis, and shows where a run stands (branch `claude/project-thread-dvu0cz`)**
Jonathan: the page-rebuild page hung on open. Its first analysis worked out while the request waited, and page_ink_all and page_ink_f1 each binarised every scan (seconds a page, for every candidate).
- `evals/summaries.py`: an experiment with no kept analysis (or a quick one) is worked out beside the request, which waits QUICK_S; past that the page gets a stub marked `pending` with what the analysis is doing (`progress`: step, done, total), and the same work is joined, not started again, when it asks again. Errors still answer the request.
- `evals/core.py`: `analyse(..., progress=)` says which candidate it is scoring or comparing.
- `evals/metrics.py`: one binarised scan a page (`_page_binarised`, cached) for both page ink metrics; masks are made per call, so only the ink is held.
- `evals/api.py`: `GET /api/evals/{name}/progress`: per candidate its outputs in and failed and, for a pipeline, how many items have each step; the queue's eval jobs on the dataset's items (running and queued, model, item, how long); the run started here; the analysis step. It works for runs started from the CLI too.
- Web: a Progress panel on the experiment page (outputs per candidate, pipeline steps, the jobs running and queued with their items and times, the analysis step), polled while there is work; the Results and Write-up tabs say the results are being worked out instead of waiting (the write-up is fetched again once the analysis is in, keyed by when it was worked out); progress counts a sampled candidate over its sample. Static build updated.
- Tests in `test_eval_api.py` and `web/tests/integration/Evals.test.tsx`.

**End-to-end page rebuild eval: layout, corrected text, fitted type, pictures and borders (branch `claude/project-thread-dvu0cz`)**
Jonathan asked for the full page rebuild once the stage evals had winners. Spec `page-rebuild` is a ladder over the page-layout pages, Tesseract up to the full recipe, so the report says what each step is worth; `full-every-face` tries every face instead of Sonnet's shortlist (the font-match run's ink winner, wrong class half the time), for the judge to settle (docs/evals.md "Page rebuild").
- `runtimes/pagebuild.py`: with `ocr` and `groups`, `texts` (a model's corrections of the numbered lines; an empty text drops a line), `font_fit` (a font-match answer: each word in its fitted face, cut, size and place; the answer's font files drawn with), `styles` (fitted styles to keep), `snap` (sizes near the block's median take it, widths kept), `crop` (figures cut from the scan, paper whitened) and `rules` (the scan's ruled lines near the print, the border among them, cut from the scan as figures of kind rule).
- `pyproject.toml`: scipy moves from the dev group to the runtime dependencies (page-build's `rules`; already installed wherever `uv sync` ran with the dev group, so a deploy's `uv sync` changes nothing there).
- Preset `page-text-fix-v1` (+ schema): Haiku corrects Tesseract's numbered lines one by one, answering only those it changes.
- `evals/core.py`: a stage may set `answer = "json"` to hand on its whole answer (font-match's) instead of its text; only kept in the stage when given, so no key changes. Candidates sharing one stage job each apply their own `answer` and `into` to its answer (Codex review). A stage's cost and `cost_usd` count a runtime's own cloud call (font-match's `proposer.cost_usd`).
- `evals/metrics.py`: `page_ink_all`, the rebuilt page's ink against the scan's over the whole printed area, border included.
- `scripts/evals/ocr_reference.py --pages DIR` reads local pictures (the page-layout pages, into `DIR/text/`); `page_layout.py` adds a reading as the item's `reference.text`, for the rebuild's cer_exact.
- Tests in `test_pagebuild.py`, `test_eval_pipeline.py`, `test_page_metrics.py`, `test_ocr_reference.py`.

**Cull a candidate from blind judging (branch `claude/project-thread-dvu0cz`)**
A candidate with `judge = false` is in no new pair on the Judge tab or for a model judge; its outputs, metrics and judgments made already still count (`evals/core.py`, `evals/api.py`, `evals/judges.py`, docs/evals.md "Judged experiments"). page-layout culls `sonnet-layout` (lost all 12 of its pairs) and `gemma-layout` (2 wins, 4 losses, block_f1 12 %), so judging time goes to the candidates still in contention. Test in `test_eval_api.py`.

**The item's own picture beside picture outputs (branch `claude/project-thread-dvu0cz`)**
After #93 the page-layout Judge tab showed the rebuilt pages but not the scan they rebuild, which the judge needs. `/api/evals/{name}/media/{item_id}` now serves the item's `image` input when it has no `path` (still only a file the dataset names); the Judge tab shows it above a pair of pictures (open by default), and the Outputs tab puts it first in the grid as "Source". Tests in `test_eval_api.py` and `web/tests/integration/Evals.test.tsx`; static build updated.

**Evals API: an experiment that cannot be read is a 400 everywhere (branch `claude/project-thread-01gj43`)**
The font-match page on omarchy broke because its dataset was never built into the service's data folder (the trial ran in a scratch clone): `/api/evals/font-match` said so (400), but `/report`, `/outputs` and `/pair` raised the same `EvalError` as a bare 500. `evals/api.py` now turns any `EvalError` into a 400 with the reason.

**Page-build pictures show on the eval tabs (branch `claude/project-thread-dvu0cz`)**
The page-layout Judge tab said "Picture not found" for every pair: page-build writes its PDFs and rasters to `<data>/pages`, which `/api/images/file` did not serve (it served `generated`, `uploads` and the eval voices only). It now serves `<data>/pages` too; test in `test_server.py`.

**font-match: Claude Sonnet proposes the shortlist (branch `claude/project-thread-01gj43`)**
Jonathan chose Sonnet from the 2026-11-15 trial (class right on 75 % of real blocks against 22 % for every face, 8 s and about a cent a block).
- `runtimes/fontfit.py`: the model's `propose` option (a registry model key) is asked for the shortlist (preset `font-propose-v1`, the block cut out when `box` is given) when a job gives no candidates; loaded once in-process, its spend counted by its own runtime. A failed call falls back to screening every face; the answer's `proposer` gives the model, seconds and cost or the error. `propose = false` turns it off.
- `models.toml`: `fontfit` options `propose = "claude-sonnet-5-5-api"`, `propose_tokens = 1500`. Spec `font-match`: `exhaustive` sets `propose = false`.

## 2026-11-15

**font-match: fonts from Fontsource, 17 more period faces, Claude shortlists (branch `claude/project-thread-01gj43`)**
Jonathan (2026-11-15): prefer Claude models (far more budget there); Fontsource as one list with one fetch method.
- `runtimes/fontfit.py`: `fetch` reads Fontsource's JSON API (`api.fontsource.org/v1/fonts/<id>`): versioned latin-subset TrueType files (kerning and ligatures kept) instead of parsing Google's CSS; a face in `fonts.toml` may give its files' URLs instead. Cuts the metadata lists but the CDN lacks (a bold italic) are left out; only a missing roman fails.
- `runtimes/fonts.toml`: 57 → 74 faces. From Fontsource: Besley (Clarendon), Goudy Bookletter 1911, Castoro, Source Serif 4, Newsreader, Unna, Antic Didone, Bigshot One, Bevan, Chunk Five, Wellfleet, Vast Shadow, Grenze Gotisch, Petit Formal Script. From CTAN (GUST licence): TeX Gyre Schola (Century Schoolbook: the Scotch/Century gap), TeX Gyre Bonum (Bookman, Old Style Antique 1858), Latin Modern (Modern Extended 1896). Preset `font-propose-v1` lists them.
- Spec `font-match`: `haiku-fit` on every block, `sonnet-fit` and `opus-fit` (new), a Sonnet judge; Claude shortlists get max_tokens 1500 (Haiku ran out at 600 once).
- Trial (omarchy, 2026-11-15, dataset 5cbdb78d2f8d, 36 real / 29 synthetic). Real, class right: Flash 81 %, Sonnet 75 %, Opus 72 %, Haiku 56 %, every face 22 %; ink_f1 0.84 Sonnet and Opus, 0.81 Flash and Haiku, 0.86 every face, 0.58 naive. Synthetic, exact face top-1: every face 83 %, Opus 79 %, Sonnet 72 %, Haiku 66 %, Flash 52 %. Seconds a block: Sonnet 7.9, Haiku 8.6, Opus 9.1, Flash 27, every face 26. Claude spend $1.58 for all three over 65 blocks. Of the new faces TeX Gyre Schola (Century) matters: Sonnet's most frequent pick on real blocks (9 of 36); Latin Modern and Bonum never won.
**The paid Gemini key is a deliberate last resort (branch `claude/project-thread-gl1u9l`)**
A font-match trial sent 62 of 64 `gemini-3.8-flash-api` calls to the paid key (about $0.38). Each came after a free-tier 429 for the daily quota ("requests per day", limit 20 for gemini-3.8-flash), which the runtime turned into a silent fall-over to the paid key inside the same call.

Now:
- A `gemini-api` model uses the free key alone, unless its `keys` name the paid one. Argon keeps `keys = ["gemini"]`.
- A free-tier 429 or 503 that names a wait of a minute or less is waited out and tried again on the free key, up to three times.
- A daily-quota 429 is remembered per model until midnight Pacific, so later calls fail at once, without sending a request.
- When the free tier refuses a call, the error names agy, or a model with the paid key, as the way forward.
- `routing` ranks a Gemini model by its first key, with the free key as the default.

**FlashVSR+ Turbo fits its memory cap again (branch `claude/project-thread-rea1ol`)**
Since the 16 GB cap (#62) every Turbo job was OOM-killed at about 2 minutes. Measured on the title card under `systemd-run --scope -p MemoryMax=16G`: decode-every 12 killed at 16 GB, 8 completes (program memory ~14.4 GB at each segment's decode, 10.8 GB VRAM, 484 s a clip, as fast as before). `video-flashvsr-plus-turbo`: decode-every 8, memory_max_gb 20.

## 2026-11-15

**page-layout: preset page-layout-fix-v2 for Claude (branch `claude/project-thread-dvu0cz`)**
sonnet-fix (85.5 %) and haiku-fix (83.7 %) trailed flash-fix (95.5 %) by over-splitting: a play's speeches, a footnote's notes and a title page's byline each became several blocks, and a smudged running head was dropped. `page-layout-fix-v2` (**new**, same schema) says to split only by space or type size and to keep badly read lines; candidates `haiku-fix-v2`, `sonnet-fix-v2`, `opus-fix-v2` (Claude first: the larger budget). Tuned on these ten pages, so it needs pages it was not tuned on before it is adopted.

**page-layout: ten more labelled pages, held out from the prompt tuning (branch `claude/project-thread-dvu0cz`)**
`scripts/evals/page_layout/pages.toml` has ten more pages (Ward 1874 dialogue, songs and advertisements; Collier 1828 prose, verse, footnotes and a play), `set = "check"`: labelled after `page-layout-fix-v2` was written, so they test it on pages it was not tuned on (items carry the `set` tag: `tune` or `check`). They were grouped from Tesseract's numbered lines and fitted to the ink, so the fix approach's ceiling there is 99.8 % (97.6 % on the first ten) and the comparison between fix candidates is the fair one. Tesseract alone scores block_f1 53 % on them (77 % on the first ten). Rebuild the dataset on omarchy (`.venv/bin/python scripts/evals/page_layout.py`); only the new items run.

## 2026-11-14

**The tape's horizontal smear: a cleanup step and the vhs-smear eval (branch `claude/vhs-smear`)**
High-contrast edges (handwriting on the title card) carry a bright trail to their right, which the upscalers then enlarge. Measured on the tape it is one-sided and the same on every line: an overshoot about 2 px after each dark-to-light edge (+27 levels on average over its first 5 px), then a faint trail.

- `workers/video.py`: the VapourSynth stage's `cleanup.vs` also takes `desmear` (`desmear_rows`, numpy in a ModifyFrame on luma: a Wiener filter that maps the line's fitted impulse response to a plain Gaussian, so the overshoot goes and the noise is not raised; an optional exponential `trail` term) and `dehalo` (vsjetpack's `dehalo_alpha` or `fine_dehalo`), run in the order desmear, dehalo, degrain, right after the deinterlace.
- `scripts/evals/smear_kernel.py` (**new**): fits the impulse response from a high-contrast region of a clip (two-level ideal rows, least squares, smoothed tail) and prints the TOML.
- `evals/specs/vhs-smear.toml`: none, de-ring soft (overshoot +27 -> +4, strokes lighter, less noise), de-ring sharp (+27 -> +9, strokes keep more contrast) and dehalo_alpha (+27 -> +24: made for short halos), each with bwdif and the same lanczos after. The trail term was tried and left out (it drew dark lines along rows); fine_dehalo needs the edgemasks plugin, not installed.
- Review fixes: `desmear_rows` pads both ends of each row (edge replication) before the FFT, so a row whose ends differ no longer rings from its right end into its start, and normalises the filter to unit gain at zero frequency (lam dimmed flat areas by 1 / (1 + lam): about 2.7 levels on the title card). Re-measured: de-ring soft overshoot +27 -> +5, sharp +27 -> +10, mean brightness within 0.2 of none.

**Whole VHS pipelines judged against each other (branch `claude/project-thread-rea1ol`, on top of the refine branch)**
Every stage's eval has its shortlist; stages interact, so the winners are now combined into whole pipelines and judged head to head.

- `evals/core.py`, `api.py`, `judges.py`: `[decision] pairs = "all"` makes a judged eval's Judge tab (and a judge's `pairs = "all"`) offer every pair, not only pairs with the baseline. The decision against the baseline still uses the pairs with it; the write-up's Bradley-Terry strengths rank the rest.
- `workers/video.py`: `cleanup.vs.planes` gives the VapourSynth degrain its own planes, so one job can run SMDegrain on luma and hqdn3d on chroma; `refine.against = "cleaned"` holds a refinement to the tape after the job's own cleanup, so back-projecting a denoised pipeline's upscale does not pull the grain back in.
- `evals/specs/video-pipeline-vhs.toml`: P1 QTGMC + lanczos; P2 QTGMC + SMDegrain + chroma hqdn3d + Real-ESRGAN x2; P3 the same with FlashVSR+ Turbo (baseline); P4 P3 back-projected at half strength; P5 without the grain step, with and without back-projection. Judges: qwen and Gemini (gemma, which tied nearly every pair, dropped).

**Refining an upscale toward the tape: candidates made from other candidates' outputs (branch `claude/video-refine`)**
FlashVSR+ Turbo won every judged pair against lanczos but invents detail (Jonathan: "bad on the handwriting"), and its fidelity to the tape is the lowest of the candidates.

- `evals/core.py`: a candidate's `from = [...]` names other candidates; its job params get their output paths as `sources`. It runs after them, waits while one is missing or failed (`waiting` in the result), and its result key includes theirs.
- `workers/video.py`: engine `refine` (numpy and Pillow, CPU): `backproject` (correct by the difference between the tape and the result shrunk back, `iterations` x `strength`), `blend` (weight of the first source over the second), `fallback` (the second source where the first contradicts the tape locally). Measured on the title card: Turbo SSIM 0.938, one pass at half strength 0.970, full strength 0.990 (and back to lanczos's softness, with the tape's noise), a 60/40 blend with Real-ESRGAN x2 0.957.
- `models.toml`: `video-refine` (vram 0). `video-enhance-vhs`: candidates turbo+backproject, turbo-blend-x2, turbo-fallback-x2.
- Review fixes: the refine engine fails the job when the tape or a source decoder stopped with an error (a decoder that errors part-way otherwise looked like a short clip); `forget(candidate=X)` also forgets the outputs of candidates made from X (a rerun gives X a new output under the same key, and its refinements would have stayed cached).

**font-match: the first trial of the shortlists, and two fixes it found (branch `claude/project-thread-01gj43`)**
Trial on omarchy (scripts/evals/font_match_trial.py, 36 real and 29 synthetic blocks, 2026-11-14). Real blocks: class right 19 % trying every face, 56 % with qwen's shortlist then the fit, 69 % gemma, 78 % Gemini Flash; ink_f1 0.85 / 0.82 / 0.82 / 0.83 (naive 0.58). Synthetic (face in the catalogue): every face wins, exact face 76 % (top 3 83 %) against Flash's 45 %, gemma 28 %, qwen 31 %. A shortlist decides the class; the fit adds about 0.1 ink_f1 and the size. Seconds a block: every face 19, gemma 6.5, qwen 8, Flash 22 (about $0.006 a call if charged).
- `fetch` wrote every download to `<face>.ttf.part`, so parallel fits fetching the same face collided (52 failed fits at 6 jobs): each writer now has its own temporary name.
- `parse_candidates` takes the closest id for a near miss (gemma wrote `libra-bodoni` for libre-bodoni in 26 of 65 answers).

**page-layout: Tesseract's lines regrouped by a vision model (branch `claude/project-thread-dvu0cz`)**
- `runtimes/pagebuild.py`: `list_lines` (Tesseract's lines numbered, in thousandths, split at wide gaps between words) and `groups` (a model's blocks named by those numbers, drawn with Tesseract's measured lines).
- `evals/core.py`: a stage's `also` passes item fields as they are beside the one sent (the page image beside a text); kept out of the parsed stage when not given, so existing pipelines keep their result keys.
- `runtimes/llama.py`, `runtimes/cloud.py`: a preset's `{context}` takes a text as it is (a dict is still JSON).
- Preset `page-layout-fix-v1` (**new**, with a schema); candidates `qwen-fix`, `flash-fix`, `haiku-fix`, `sonnet-fix` in `evals/specs/page-layout.toml`. The labels' own grouping of Tesseract's lines scores block_f1 97.6 %, the approach's ceiling; OCR's best preprocessing (psm 4, flatten) finds fewer blocks than psm 3, so psm 3 stays.

**page-layout: Sonnet as a candidate (branch `claude/project-thread-dvu0cz`)**
Haiku found 24 % of the labelled blocks (Flash 83 %, Tesseract 77 %); `sonnet-layout` asks whether the larger Claude reads page layouts well enough. Only it runs on the next `eval run page-layout` (the others are cached).

**cost_usd counts a pipeline's cloud steps (branch `claude/project-thread-dvu0cz`)**
The page-layout run on omarchy (2026-11-14) showed cost_usd 0 for every candidate, though Gemini Flash's and Haiku's layout steps cost $0.088 and $0.011: the metric read only the last job's output (page-build, local). Each step in a pipeline's trace now keeps its answer's `cost_usd` (or the mark of a subscription CLI or recording), `cost_usd` adds the steps to the last job, and `outputs_for` fills the cost of steps saved before this from their own cached rows, so the existing run's report is right without running anything again. `runtimes/fake.py`'s text model takes a `cost_usd` param for the test (`test_eval_pipeline.py`).

**Page rebuild: the `page-layout` eval, ten labelled pages and the page ink score (#67, branch `claude/project-thread-dvu0cz`)**
- `runtimes/pagebuild.py`: a third input, `layout` (a vision model's reading, preset `page-layout-v1`: boxes in thousandths of the page, blocks in reading order, lines without boxes, figures), drawn in the picture's pixels; `page`, `ocr` and `layout` each also come as JSON text (a model's answer, code fences allowed) or a JSON file's path. The raster is put back on the scan's own size (pdfium rounds a page's size in points up, so a 2660 px scan at 500 dpi came back 2661 wide and matched none of its ink), and the answer names it as `path` too, for the Judge and Outputs tabs.
- `evals/metrics.py`: `page_ink_f1`, the rebuilt page's raster against the scan within the reference text blocks (evals/ink.py).
- Preset `page-layout-v1` (**new**, with a schema); `scripts/evals/page_layout.py` and `scripts/evals/page_layout/pages.toml` (**new**: ten pages of Ward 1874 and Collier 1828 from archive.org, layout labelled by Claude, checked by eye); spec `evals/specs/page-layout.toml` (**new**: Tesseract's blocks against qwen, gemma, Gemini Flash and Haiku layouts).
- Baseline (cloud container, 2026-11-14): Tesseract's blocks score block_f1 77 % [65, 88], role_acc 40 % (every block is body), order_tau 0.96, figure_f1 0, page_ink_f1 39 % on average.
- Tests: layout input, JSON-text and file params, raster size, `page_ink_f1`, and a check that every labelled page is drawable and matches itself.

**Font identification: role `font-match`, a catalogue of period faces, and its eval (branch `claude/project-thread-01gj43`)**
Jonathan: font identification is a skill of its own; a vision model suggests candidates, then an optimisation finds the exact face and settings. The page rebuild (strata-scan: real text in a matching face) consumes it.

- `runtimes/fontfit.py` (**new**, role `font-match`, model `fontfit`, CPU): render-and-fit. Each line of a block is set from Tesseract's words in a candidate face; size, width, tracking and weight are searched to match the scan's ink, then each word keeps its best style (roman, italic, bold, small capitals, real or made from capitals). Answer: the face and class, a ranked list of the others, and per line the size in px and pt, hscale, tracking, weight and baseline, per word the style, and a rendering for judging. Modes: `fit` (candidates given, or every face screened), `measure` (a proposer's first face, no search), `naive` (Tinos stretched to Tesseract's boxes).
- `runtimes/fonts.toml` (**new**): 57 open faces from Google Fonts in 10 classes, each with what historical type it is like; fetched once into `<models_dir>/fonts/`.
- `evals/ink.py` (**new**, shared with the page rebuild): binarise (flatten, deskew, Sauvola, despeckle) and ink F1 with a tolerance, by box or mask.
- Metrics `ink_f1`, `font_class`, `font_close`, `font_top1`, `font_top3`, `font_style`, `font_size_err`; preset `font-propose-v1`; spec `evals/specs/font-match.toml`; dataset builder `scripts/evals/font_match.py` and `font_match_trial.py` (trial before deploy).
- First numbers (this machine, CPU only, no vision model yet): on 29 synthetic blocks `exhaustive` names the exact face 83 % of the time (top 3: 90 %), size within 5 %; on 38 real blocks ink F1 0.84 against 0.58 for `naive`, but the class is right on only 26 % (heavy display faces fit blurred print too well): what a vision model's shortlist should fix.

**Page rebuild, first part: the `page-build` role and layout metrics (#67, branch `claude/project-thread-dvu0cz`)**
- `runtimes/pagebuild.py` (**new**, role `page-build`, model `pagebuild`, CPU lane): a page description in (JSON or a path; or a Tesseract `ocr` answer, turned into the plain-overlay baseline), the PDF out, drawn by `strata_python.pages.render`; also writes the raster at the scan's dpi and returns the text read back from the PDF. Output defaults to `<data>/pages/<hash>.pdf`. In the pyright strict list.
- Dependency: `strata-python[db,pdf]>=0.2.2,<0.3` (the `pdf` extra brings ReportLab and pdfium).
- `evals/metrics.py`: `block_f1`, `figure_f1`, `role_acc`, `order_tau` against `reference.page`, and `match_boxes` (greedy IoU matching of `[x, y, w, h]` boxes). docs/evals.md says how a page-rebuild eval is scored.
- Tests: `tests/unit/test_pagebuild.py`, `tests/unit/test_page_metrics.py` (**new**).

**strata-python 0.2.1 from PyPI: its database layer, test fakes, dev tools and web serving replace this repo's copies (branch `claude/project-thread-dvu0cz`)**
strata-python is on PyPI now: the dependency is `strata-python[db]>=0.2.1,<0.3` instead of a git pin of its main, so a breaking change there reaches the service only through a deliberate edit of the range. **Deploy needs the service unit's environment changed first** (below).

- Database: `strata_python.db` replaces the git-pinned `omarchy-db` (same naming convention, so no revision drifts; `strata-db check` passes from empty on SQLite). `db/models.py`, `store.py`, `test_database.py`, `test_cli.py` import from it; `[tool.omarchy-db]` is `[tool.strata-db]`. Both packages registered a pytest `--pg` option, so they could not be installed together. **The service now needs `STRATA_DB_LIVE=1` and `STRATA_DB_DATABASE=<the shared database>` in its unit** (strata-python is public, so the name is no longer built in); without them it refuses the shared database instead of guessing. Keep `OMARCHY_DB_LIVE=1` beside them until every app has moved. `STRATA_DB_URL` works like `OMARCHY_DB_URL` did. The README and docs/database.md say `strata-db` where they said `dbtool`.
- `.github/workflows/database.yml`: its own job (Postgres 18 service container, `strata-db check`, the database tests on SQLite and with `--pg`) instead of jburnhams/database's reusable workflow, which installs omarchy-db.
- Tests: `tests/utils/fakes.py` deleted and the `fake_urlopen` / `fake_popen` / `fake_run` fixtures and the integration marker hook dropped from `conftest.py`: strata-python's plugin provides them. The tmp SQLite URL is `strata_env` in `pyproject.toml` instead of an autouse fixture, and `STRATA_DB_URL`, `STRATA_DB_LIVE` and `STRATA_DB_DATABASE` are cleared for every test.
- Dev group: `strata-python[dev]` (ruff, pyright, ty, httpx and the pytest plugins at the versions strata-check is tested with) instead of listing them here.
- `server/app.py`: the page and assets come from `strata_python.web.add_web`. The built app (or the landing page) is now served at every path outside `/api` with a relative `<base href>`, so a reload or a shared link deep in the app opens it; unknown `/api/...` paths stay 404.
- `runtimes/worker.py`: a worker venv's interpreter from `strata_python.oslib.venv_python`.
- `upgrade-strata-python.yml`, `AGENTS.md`: the weekly upgrade moves to the newest release within the range; AGENTS.md says to use strata-python's modules before writing a copy and to file what is missing there.
- Not adopted yet, filed on strata-python instead: settings stored in the database (#16), extra checks in `doctor` and extra health fields (#17), `strata-public-check` (#13: npm versions read as private IPs; it also found home-folder paths in the speak-* specs), the client moving there (#18), page rendering for the PDF rebuild (#9), the `--pg` clash (#11).

**A resumed eval run waits on the jobs its lost run left queued (branch `claude/eval-resume-waits`)**
After the 17:20 restart on 2026-11-14 the queue still held the lost FlashVSR+ Base run's jobs, nothing waited on them, and the resumed run (`recover`) queued copies: the same clip ran twice. `evals/core.py`: with `recover`, a queued or running job of the same role, model (or a variant of it) and params is waited on (`pending_job`), after a finished one is looked for (`done_job`), before a new job is queued.

**FlashVSR+ reads and writes in segments, and heavy video workers get a memory cap (branch `claude/flashvsr-decode-every`)**
On 2026-11-14 at 17:20 systemd-oomd killed strata-models (29.1 GB memory peak, 27.1 GB swap) while FlashVSR+ Base ran: with `--decode-every auto` its CLI holds the whole input and the whole 1536 x 1152 output of an 8 s clip in RAM (20.6 GB for one process on a 46 GB machine). `models.toml`: Turbo and Base pass `decode-every = 28`, which reads, decodes and writes in segments (its IncrementalVideoWriter). Base also needs more than Turbo because its KV cache does not fit the card (it estimates 16-17 GB of VRAM against 10.8 free) and 30 of its layers' caches go to host RAM; Turbo offloads none.
- `runtimes/worker.py`: models.toml `options.memory_max_gb` starts the venv worker (and the CLIs it runs) in a systemd user scope with MemoryMax and no swap (Linux with a user bus; elsewhere as before), so a worker that outgrows it is killed alone and its job fails, instead of systemd-oomd killing the service. FlashVSR+ Turbo, Base and SeedVR2: 16 GB.

**OCR presets v2 (plain text, no Markdown) and preprocessing under Haiku's correction pass (branch `claude/project-thread-gl1u9l`)**
On ocr-hard, the cloud readers' cer_exact was mostly formatting rather than misreads: Haiku wrapped italics in asterisks, and Flash-Lite added Markdown table rules. `ocr-read-v2` and `ocr-correct-v2` are v1 plus "as plain text: no Markdown". They are new presets, not edits, because outputs are keyed by preset name and the v1 results must stay comparable. ocr-hard gains v2 runs of haiku-read, flash-lite-read and tesseract-haiku-fix, every Tesseract preprocessing setting from ocr-pages on its own, and six of them under Haiku's v2 correction pass, to see how much the cleaning still matters once Haiku corrects the text.

**Cloud runtimes send a schema without its value bounds (branch `claude/project-thread-gl1u9l`)**
The describe-photos stand-outs failed on every Claude model (400: "For 'integer' type, property 'minimum' is not supported") and on Gemini (400: "Request contains an invalid argument"): photo-describe-v1's schema bounds its integers and arrays, which llama.cpp's grammar takes and the vendors' structured outputs do not. `cloud.portable` drops `minimum`, `maximum`, `exclusive*`, `multipleOf`, `minLength`, `maxLength`, `pattern`, `format`, `maxItems`, `uniqueItems`, `$schema` and a `minItems` above 1 before Claude, Gemini or NIM sees the schema; the shape (types, properties, required, enum, items, additionalProperties) stays enforced, and the bounds are in the preset's prompt as before.

**Better OCR scoring, and a harder OCR eval scored against Opus (branch `claude/project-thread-gl1u9l`)**
The ocr-pages eval put qwen-read at 0.16 % CER, yet Jonathan saw unclear and plainly wrong text on most pages: `cer` ignores case and punctuation (small capitals typed as PUNCH, a stop read as a comma cost nothing) and the ten typed pages are not the worst ones. His plan: score the OCR better first, take the worst pages by kind of error as the test, and have a few strong-model calls (Opus) read them as the reference.

- Metrics: `cer_exact` (case and punctuation kept, only curly quotes, dashes, whitespace and a space before a stop unified), `wer_bag` (word order ignored: separates misreads from lines read out of order, which is most of ward1874-p011's 47 %), and two that need no reference, for ranking pages nobody has typed: `garbled` (words that look like OCR junk: a stray symbol, a digit among letters, a capital inside a word, five consonants running, a lone letter) and `unclear` (words Tesseract gave a confidence under 60).
- `scripts/evals/ocr_reference.py` (**new**): one strong model (default Opus 5.5 on the Claude API) reads each picked page once into `scripts/evals/ocr_hard/<item>.txt`; `SOURCES.json` keeps why the page was picked, the model, the cost, and on hand-typed pages its `cer_exact` against the typed text. A spend cap (`--max-usd`, default $1).
- `ocr_pages.py`: `--refs` builds a dataset from another reference folder (`--refs scripts/evals/ocr_hard --name ocr-hard`), its tags from SOURCES.json.
- `evals/specs/ocr-hard.toml` (**new**): Tesseract, the best cleaning, qwen and gemma (read and fix), and the cloud readers (Claude Haiku and Sonnet, Gemini Flash and Flash-Lite, NIM Nemotron and Gemma 4 31B, and Tesseract corrected by Haiku), on `cer_exact` with `cost_usd` per page.
- `models.toml`: the cloud vision models also serve `ocr`, as eval candidates (they give no boxes).
- `runtimes/cloud.py` `encode`: a picture over 5 MB (base64) is sent scaled to 2576 px on its long side, as PNG or else JPEG: a strata-scan page at full size is about 16 MB and the Claude API refuses one over 10 MB.
- `scripts/evals/ocr_hard/` (**new**): Opus 5.5's readings of the ten worst pages, $0.28 in all; on the four of them that were hand-typed, `cer_exact` against the typing is 0.00 %.

**Eval runs save each output as it finishes, and can recover a run lost to a restart (branch `claude/eval-save-each`)**
A service restart at 12:26 on 2026-11-14 (a deploy) came in the middle of a 7-clip SeedVR2 batch: five clips had finished (about 32 min each) but none reached eval_results, because a batch of up to 32 jobs was saved only once all of them had been waited for.

- `evals/core.py` `run`: each output is saved the moment its job is waited for; the batch's jobs are still all queued at once. A restart now loses only the job running then.
- `run(..., recover=True)` (`POST /api/evals/{name}/run?recover=1`, CLI `eval run --recover`): before queuing a job, a finished job of the same role and model with exactly the same params (load options included) whose result is still kept (a week) is taken instead (`done_job`). Off by default, so `forget` then `run` still makes new outputs.

**Cloud API clients (Claude, Google AI Studio, NVIDIA NIM) with budgets and a Cloud page (branch `claude/project-thread-gl1u9l`)**
Jonathan has a Claude API key, two Google AI Studio keys (free tier and a paid one) and an NVIDIA NIM key, and wants their spend watched closely so nothing is wasted. Checked 2026-11-14 with one tiny call each: none of the four shows its remaining credit to the key (the Claude key gets 401 on every Admin endpoint: usage, cost and spend limits need an Admin or organization-scoped key; NIM's credits endpoint is 403; Google's balance is only in Cloud Billing). So the service keeps its own ledger and budgets.

- `keys.py` (**new**): keys from the environment or `~/.config/strata-models/secrets.env` (`STRATAMODELS_SECRETS`), refused when the file is readable by others; `redact` takes them out of any error text.
- `spend.py` (**new**): the ledger (table `api_calls`, migration `a5fc50ef0727`: tokens, cost, the request with pictures as paths, the answer, the app and job), prices from each model's `price` option (cache and long-prompt tiers, dated price changes), a budget and optional monthly rollover per paid key (settings `claude_budget_usd`, `claude_rollover`, `gemini_budget_usd`, `gemini_rollover`; default 0, so nothing paid runs until a budget is set), and `reserve`: the worst case (counted input plus max_tokens) must fit what is left, or the call is refused before it is sent.
- `runtimes/claude.py` (`claude-api`, anthropic SDK: count_tokens, then the call), `runtimes/gemini.py` (`gemini-api`: free key first, the paid key on 429/503, private pictures can opt out of the free tier with `keys = ["gemini"]`), `runtimes/nim.py` (`nvidia-nim`: OpenAI-compatible, retries 429), sharing `runtimes/cloud.py` (llama-server's params: prompt or preset, system, images, schema, max_tokens, effort).
- `models.toml`: Claude Haiku, Sonnet and Opus 5.5; Gemini 3.8 Flash, 3.5 Flash-Lite and 4 Argon (paid key only: no free tier); NIM Nemotron 3.5 Super VL, Mistral Large 4, Gemma 4 31B. None is a role's model.
- Job priorities (Jonathan): `high`, `normal` (the default) and `low`. Evals submit `low`, so they wait while any other app's job is queued; an app that is waiting on a job sends `high` (the client's `priority=`; `POST /api/run` defaults to it, as before). The old names `interactive` and `batch` are still accepted, stored as high and normal; old rows keep them (the column is free text, no migration). Within a priority the order is unchanged (loaded model first, `max_skip_s`). A job already running is never stopped for a higher one.
- Evals: metric `cost_usd` (dollars per item: a cloud model's `cost_usd`, 0 for a local model, none for subscription recordings); `scripts/evals/standouts.py` (**new**) picks an eval's stand-out items for the cloud candidates (scored, local models reasonable, most room left).
- `spend.per_task()`: the mean cost of one job per (role, model key), from the ledger (for routing and the cost-per-task evals).
- API: `GET /api/spend`, `/api/spend/series`, `/api/spend/calls`, `/api/spend/calls/{id}`; the scheduler runs each job inside `spend.job(app, id)` so its calls name them.
- Web: the Cloud page (budget meters warning at 50 % and 80 %, the budgets form, filters by key, model, app, outcome and period, spend and calls per day or hour, the breakdown table, and the request log, whose rows open on the prompt, schema and answer).
- Tests: `tests/unit/test_spend.py`, `test_keys.py`, `test_cloud_runtimes.py` (**new**), and the settings, server and scheduler additions; `web/tests/integration/Cloud.test.tsx` (**new**) and logic tests.

**A routing catalogue: every cloud backend and local model by role, power and cost (branch `claude/project-thread-2aatsx`)**
Jonathan asked for every cloud API mapped to capabilities, power and cost, so jobs can be routed between cloud and local models.

- `catalogue.toml` (**new**): the backends (local GPU and CPU lanes, agy, codex, Claude API, NVIDIA NIM, the free and paid Gemini keys) with Jonathan's order and use rules and their reserves; their models (roles, family, tier, price per Mtok or measured quota per call, the recorded models that stand for them in evals). NIM ids from its public model list.
- `routing.py` (**new**): `Catalogue`, eval evidence from `eval_summaries`, `Allowances` (agy and codex usage from their CLIs, the API keys from `stratamodels.spend` once it lands, cached 5 min), `options()` and `route()` (cheapest or best; private, tier floor, reserve and budget rules; `would_pick`).
- `server/app.py`: `GET /api/catalogue`, `GET /api/route/{role}`, `GET /api/allowances`. `cli.py`: `catalogue`, `route ROLE`.
- `tests/unit/test_routing.py` (**new**); server and CLI tests. `docs/routing.md` (**new**), README.

**Model judges for OCR, scored against the hand-typed text (branch `claude/project-thread-0n1ijc`)**
Jonathan asked whether qwen or Gemini could judge how good each OCR setting is. On the ten typed pages a judge can be checked against the character error rate, and one that agrees well can then rank settings on the pages nobody has typed (the rest of both books).

- `evals/judges.py`: `reference = false` keeps the item's reference from a judge (for a video pair, the tape's crops too: review) (in the judge's key only when hidden, so older judges keep their verdicts); `pairs = "baseline"` judges each candidate against the baseline only (12 pairs a page in ocr-pages, not 78); in an eval decided by a scored metric, each judge's verdicts are also scored against that metric (`metric` in the analysis: the output that scored better on the item is the right answer).
- `evals/report.py`: the Model judges section gives that agreement.
- `evals/specs/ocr-pages.toml`: judges qwen, gemma (local, judge-vision) and gemini-flash (agy, 40 pairs a run), reference hidden, baseline pairs.
- `tests/unit/test_eval_judges.py`: the hidden reference, baseline pairs and agreement with the metric. `docs/evals.md`: the options and the OCR judges.

**An OCR eval on hard book pages, and page cleaning before OCR (branch `claude/project-thread-0n1ijc`)**
Jonathan asked for evals of strata-scan's trickier pages to see what helps, and to look at cleanup like diary-study's, before and after OCR. Ten hard pages from the two Punch and Judy books, typed out by hand, measure Tesseract with each cleaning step and page mode, a vision-language model reading the page, and one correcting Tesseract's text.

- `runtimes/pageclean.py` (**new**, in pyright's strict list): seven named cleaning steps in Pillow and numpy (`flatten`, from diary-study's `remove_background_and_lighten_fold`; `contrast`, `sharpen`, `denoise`, `otsu`, `adaptive` (Sauvola), `upscale`).
- `runtimes/tesseract.py`: param `clean` (a list or "flatten,sharpen") runs those steps first, keeping the picture's dpi (doubled by `upscale`), and the result names them; `image` is accepted for `path`, so an eval item's picture reaches Tesseract and a vision-language model alike. A multipage picture is refused before cleaning (review: cleaning kept only its first frame).
- `models.toml`: `qwen3.5-9b-vl` and `gemma-4-12b-vl` also serve `ocr`, as eval candidates only (they give no boxes); `tesseract-eng` stays the role's model.
- `runtimes/presets/ocr-read-v1.md`, `ocr-correct-v1.md` (**new**): transcribe a page as printed; correct an OCR text against the page.
- `evals/specs/ocr-pages.toml` (**new**): 13 candidates (Tesseract with cleaning and psm; two vision-language readers; Tesseract then a corrector). `scripts/evals/ocr_pages.py` (**new**): builds the dataset from strata-scan or a folder of PNGs; `scripts/evals/ocr_pages/*.txt` (**new**): the ten references.
- `tests/unit/test_pageclean.py` (**new**): each step on a synthetic shaded page. `tests/integration/test_tesseract_runtime.py`: `image` and `clean` on the real command.
- `docs/evals.md`: the OCR eval. README, client docstring: `clean`.
- `evals/metrics.py`: `transcript` (what `cer` and `wer` read) takes an output's `text` when it has no `segments`; an `ocr` page or a vision-language answer scored 100 % wrong before. `tests/unit/test_eval_metrics.py`: that case.
- First numbers, the nine Tesseract candidates through a local service (CER, %): no cleaning 4.93, psm 4 3.48, flatten 3.60, denoise 3.83, adaptive 4.27, upscale 4.62, flatten+sharpen 2.87 (the report's pick: 2.06 points better, interval 0.28 to 6.93), flatten with psm 4 3.13, flatten+denoise with psm 4 3.04. Tried locally and left out: otsu 5.11, flatten then upscale 5.56. The vision-language candidates need the GPU.

**FlashVSR+ gets its Triton attention kernel (branch `claude/flashvsr-triton`)**
The first FlashVSR+ Turbo run (one clip, 2026-11-13) stopped before any frame: with neither Block-Sparse-Attention nor FlashVSR's own Triton kernel installed it falls back to PyTorch SDPA, which refuses a 1536 x 1152 clip ("would allocate too many mask entries"); the card had peaked at 4.2 GB. `scripts/setup_worker_venv.sh flashvsr-plus` now also installs flash-attn 2.7.4.post1 (the prebuilt wheel for cp310, torch 2.7, CUDA 12, C++11 ABI: no CUDA compile) and the repo's `operators/flashvsr_attn` (pure Triton), the backend FlashVSR+'s README recommends for consumer cards.

## 2026-11-13

**SeedVR2 decodes in 512 px tiles (branch `claude/seedvr2-decode-tiles`)**
The first SeedVR2 3B run on the RTX 3060 (one clip, 2026-11-13) finished its DiT pass (80 batches of 5 frames, ~6.5 min) and ran out of memory at the first VAE decode batch: 1024 px tiles took allocation from 8.8 to 10.7 GiB. `models.toml`: VAE encode and decode tiles 512 px with 64 px overlap.

**An `ocr` role on Tesseract, for strata-scan (branch `claude/project-thread-0n1ijc`)**
Jonathan is turning strata-scan into an app for scanned books (rotate, crop, text and pictures out) and asked for the model work to live here. A page needs its lines and words with boxes, which Tesseract gives on the CPU, so the role uses the CPU lane and never waits for the GPU; a vision-language reader is the eval to run against it later.

- `runtimes/tesseract.py` (**new**, in pyright's strict list): runs the `tesseract` command with TSV output (and `pdf`, a searchable PDF page, when a job asks), and turns it into lines of words with boxes and confidences; params `lang`, `psm`, `dpi`, `pdf`. `runtimes/__init__.py`: registered, and `available()` names a missing command.
- `runtimes/tesseract.py`: each job runs with `OMP_THREAD_LIMIT=1`. Tesseract's own threads fought the CPU lane's four jobs: a 360 dpi page took 80 s under load and 2 s with one thread each.
- `models.toml`: role `ocr`, model `tesseract-eng` (vram 0).
- `client`: `sm.ocr(path, app, pdf=...)`; README.
- `tests/unit/test_tesseract_runtime.py` (**new**): TSV parsing. `tests/integration/test_tesseract_runtime.py` (**new**): the real command on a page drawn with Pillow, and its failures (moved out of the unit suite after review: unit tests run no external processes). `tests/integration/test_service.py`: the role through the service and client.
- `runtimes/tesseract.py`: a picture with more than one page (a multipage TIFF) is refused, since Tesseract restarts its block and line numbers on each page and lines would merge across pages.
- `.github/workflows/integration.yml`: installs Tesseract (apt, brew, choco) so the tests run the real command. README: the role in the table.

**Samples can name their items; SwinIR once, on the face close-up, with 4 hours (branch `claude/swinir-one-clip`)**
SwinIR-L needs over 2 hours an 8 s clip on the RTX 3060 (two runs timed out, at 30 min then 2 h). Jonathan chose to see it once, on one hard clip.

- `evals/core.py`: a candidate's `items` may be a list of item ids (beside a count or another dataset's name): the candidate runs on those items, in the dataset's order, and is compared with the baseline on them.
- `evals/specs/video-enhance-vhs.toml`: swinir-real-x4 runs on 07-face-zoom-closeup only; `models.toml`: its job limit 4 h.

**A venv-worker model sets how long one job may run (branch `claude/video-worker-timeout`)**
SwinIR (video-enhance-vhs) failed on all 8 clips, about 6 hours of GPU time: each 8 s clip takes 35-45 min on the RTX 3060 and the venv-worker runtime stopped every job at its fixed 1800 s.

- `runtimes/worker.py`: models.toml `options.timeout_s` (default 1800, as before) is how long one job may run before the worker is stopped.
- `models.toml`: SwinIR 7200, SeedVR2 3B 10800, FlashVSR+ Turbo 7200 and Base 10800 (not yet measured here: generous), Real-ESRGAN x4plus, RealPLKSR and the 1x cleanup model 3600 (they took 14, 20 and 11 min a clip: too close to the old limit).

## 2026-11-12

**Video pairs play on their own, round and round (branch `claude/video-autoplay`)**
Jonathan: "when video compares load then autoplay them on full loop immediately".

- Judge tab: a video pair starts playing as soon as its videos can (muted, `audio="none"`: browsers block autoplay with sound), and loops the whole clip (0 to the shorter output's last frame) unless a range is set with `i`/`o`; `c` goes back to the whole clip. `CompareVideo` has no autoPlay yet (strata-react#203), so the page presses its own Play once (`useAutoPlay`); remove that when #203 ships. Someone with reduced motion set is left to press Play.
- Outputs tab: `VideoCompare` takes `autoPlay` (muted, once every video can play); it already loops.
- Judge tab: the answer buttons are above the pair as well as below it (groups "Answers above" and "Answers below"), for pictures, video and text alike: no scrolling past a tall frame to vote (Jonathan).

**Scheduler: models and leases above 10 GB get the whole card (branch `claude/project-thread-ecj9cv`)**
Jonathan: "above 10gb any model can run as long as it gets whole card reservation", so bigger models can be tried at their own risk instead of waiting forever or being refused.

- `scheduler.py`: a model job, a load from the Models page or a sized lease that needs more than `whole_card_gb`, or more than the card less the reserve, waits until no GPU job runs and no lease is held (nothing on the GPU passes it), frees every idle GPU model, ignores the reserve, and holds the card alone until it ends (the CPU lane carries on). An event says it runs on the whole GPU at its own risk. Only a lease bigger than the card itself fails; before, a lease above the card less the reserve failed and one that fit that but not beside other programs waited forever.
- `settings.py`, `PUT /api/settings`, `strata-models set`, Settings page: `whole_card_gb` (default 10, env `STRATAMODELS_WHOLE_CARD_GB`), applied at once.

**Sound: noise reduction moved here from strata-360, with evals scored by people, models and measures (branch `claude/project-thread-ecj9cv`)**
Jonathan asked to move strata-360's audio noise reduction into this service, look at other denoisers, and build evals on real audio (race speech from strata-360, a digitised tape's soundtrack), judged by programmatic measures and model judges as well as people.

- `src/stratamodels/workers/audio.py`: **new** venv-worker for role `denoise-audio`. strata-360's `dsp.clean_for_playback` (high-pass 80 Hz, DeepFilterNet3 capped at 18 dB, speech EQ and speechnorm, -14 LUFS with a limiter; its BS.1770 loudness) as one chain every engine runs, so candidates differ only in the denoiser: `none`, `afftdn`, `noisereduce`, `dfn3`, `clearvoice` (MossFormer2_SE_48K, MossFormerGAN_SE_16K, FRCRN_SE_16K) and `resemble` (Resemble Enhance, denoise or enhance). The cap (`atten_lim_db`) mixes back a share of what was taken out for engines without one of their own, as strata-360's MossFormer2 stand-in did. Every output is levelled to the same loudness, so no candidate wins by being louder.
- `src/stratamodels/workers/audio_quality.py`: **new** venv-worker for role `audio-quality` (CPU): DNSMOS P.835 (sig, bak, ovrl) and SQUIM objective estimates without a reference; SI-SDR, PESQ (wide band) and extended STOI against one, aligned first.
- `models.toml`: roles `denoise-audio` (deepfilternet3 with strata-360's settings as `options.defaults`), `audio-quality` (dnsmos-squim) and `judge-audio` (qwen3-omni-30b-a3b; gemma-4-e4b to trial); one venv per model family: `scripts/setup_worker_venv.sh dfn | clearvoice | resemble | audio | audio-quality` (dfn installs deepfilternet without its numpy pin and patches its torchaudio import, as strata-360 did).
- `evals/judges.py`: judge kind `audio`: the item's recording, then X's and Y's, as 16 kHz WAV; local through `runtimes/llama.py` (new `audio`/`audios` params, sent as `input_audio`), or Gemini through agy (`cloud.prompt_of` tells it to open the recordings with its file viewer; codex refused).
- `evals/core.py`: `[score] with = {param = "item.field"}` passes fields of the item to the scoring job (the clean reference of a mix). `evals/metrics.py`: `dnsmos_ovrl`, `dnsmos_sig`, `dnsmos_bak`, `squim_stoi`, `squim_pesq`, `squim_si_sdr`, `si_sdr`, `pesq`, `estoi`, `removed_db`.
- `evals/specs/denoise-audio.toml` (real recordings, judged by people against strata-360's chain; model judges Qwen3-Omni, Gemma 4 E4B and Gemini Flash; DNSMOS/SQUIM as context and a guard) and `denoise-audio-mix.toml` (clean speech mixed into real noise, decided by PESQ). `scripts/evals/denoise_audio.py` builds both datasets (private: they stay in the data folder).
- Dev dependencies: scipy and soundfile (the workers' loudness and file writing, tested without the model libraries).

**Video quality readings never fail a job (branch `claude/video-quality-optional`)**
A worker venv without numpy (or a reading ffmpeg cannot take) failed the whole job at its last step, after the video was made.

- `workers/video.py`: without numpy, `quality` keeps the ffmpeg readings (fidelity, flicker) and leaves out sharpness and noise, with `quality.skipped` saying why; any other error in the readings gives `quality = {skipped: "<error>"}` and the job still succeeds. The metrics read a missing reading as not measured (None), never as a failure.

**VHS cleanup: a stage before any upscaler, and one eval per cleanup problem (branch `claude/vhs-cleanup-evals`)**
Jonathan asked for VHS-specific noise removal, as separate evals for the different cleanup options.

- `workers/video.py`: params `cleanup = { chroma_shift = [cb_h, cb_v, cr_h, cr_v], filters = "...", model = "1x file", tile }`, the same for every engine. The shift and filters run on the deinterlaced, cropped picture in the tape's own pixels (before the resize); the 1x model (spandrel) runs on the prepared frames, then the engine (lanczos, an upscaler, or the prepared file a CLI engine reads). So the winners chain in front of any upscaler. `pipe_frames` puts frames through any list of spandrel models (cleanup, then upscaler) and kills both ffmpegs on a failure.
- `scripts/setup_worker_venv.sh video`: also the 1x models from OpenModelDB, checked by sha256: BleedOut Compact (WTFPL), BaldrickVHSFix v0.2 and BroadcastToStudio Lite (CC-BY-NC-SA-4.0).
- Cleanup `planes = "luma" | "chroma"`: the filters run on a copy and mergeplanes takes the other planes from the original, bit for bit (hqdn3d reads a strength of 0 as its default, so "hqdn3d=0:4:0:6" denoised luma too). A 1x cleanup model is GPU work: such candidates run on the new `video-lanczos-cleanup` (vram_gb 1.5), and a model registered with no VRAM (the CPU lane) keeps its cleanup model on the CPU. The seedvr2 and flashvsr-plus venvs also get spandrel, for a cleanup model before those engines.
- Measured beside people's verdicts: the worker returns `quality` (SSIM and PSNR of the result resized back against the tape with no cleanup, flicker against the tape's own, and on stills luma sharpness, luma and chroma noise), read by new metrics `fidelity_ssim`, `fidelity_psnr`, `flicker_ratio`, `sharpness`, `luma_noise`, `chroma_noise`. Each region's crop also gets a still (`region_stills`, default 3 s), and a vision judge of a video pair is shown, per region, the tape's crop, X's and Y's at the same moment (`judges._video_stills`); a video item's reference (the tape) is not shown as a "right answer".
- A VapourSynth stage before everything else in the worker, for what ffmpeg has no equal of: `deinterlace = "qtgmc"` (vsjetpack's QTempGaussMC) and `cleanup.vs = { degrain = { tr, thsad, blksize } }` (vsjetpack's mc_degrain, SMDegrain's motion-compensated temporal average, on the cleanup's `planes`). vspipe writes a lossless intermediate (FFV1, the audio copied) and the rest runs on it; quality is still measured against the tape as bwdif deinterlaces it. `scripts/setup_worker_venv.sh vapoursynth`: VapourSynth R82, vsjetpack and the plugins (mvtools, mvutensils (vsjetpack 3 calls `core.mvu`), znedi3, zsmooth, bestsource, bwdif, resize2, akarin, vszip) as PyPI wheels in a venv of their own, no system packages; then `vapoursynth config` (a pip VapourSynth finds its Python through `~/.config/vapoursynth/vapoursynth.toml`, keyed by the venv's own libvsscript, so a system install keeps its entry). Candidates: `qtgmc` in deinterlace-vhs, `smdegrain` and `smdegrain-strong` in vhs-grain.
- The five video specs (video-enhance-vhs, deinterlace-vhs, vhs-chroma-shift, vhs-chroma-cleanup, vhs-grain) list those metrics beside `judged` and three vision judges with criteria for each problem: qwen-vision (judge-vision's model), gemma-vision (gemma-4-12b-vl on trial) and gemini-flash (agy, 20 pairs a run), all `auto`. People's verdicts still decide.
- `evals/specs/vhs-chroma-shift.toml` (none, left 2 and 4 px, right 2, up 1 line), `vhs-chroma-cleanup.toml` (none, colour-only hqdn3d light and strong, BleedOut, BaldrickVHSFix, BroadcastToStudio) and `vhs-grain.toml` (none, luma hqdn3d light and medium, atadenoise, nlmeans; a motion-compensated denoise joins when its VapourSynth plugins are installed). Each judged blind against no cleanup, with the same lanczos after, so only the cleanup differs.

**Video enhancement: role `video-enhance`, VHS evals with crops, video in the Judge and Outputs tabs (branch `claude/project-thread-rea1ol`)**
Jonathan digitised a PAL VHS tape (720x576i TFF) and wants it upscaled and enhanced; the right model is to be chosen by eye, on crops where the differences show.

- `src/stratamodels/workers/video.py`: **new** venv-worker. Every engine gets the same preparation (bwdif or yadif send_field to 50p with the field order forced, the active picture cropped, 768 x 576 square pixels) and the same finish (lanczos to 1440 x 1080, x264, the source's audio), so candidates differ only in the enhancement. Engines: `ffmpeg` (classical, the baseline; optional `filters` such as hqdn3d), `spandrel` (per-frame models: Real-ESRGAN, RealPLKSR, SwinIR..., optional tiles), `seedvr2` (SeedVR2 3B FP8 through numz's standalone CLI, block swap) and `flashvsr` (official FlashVSR+, which falls back to PyTorch SDPA, so no Block-Sparse-Attention build). For judging, each `regions` box (source pixels) is also written as a crop of the result enlarged nearest-neighbour, and a few `stills` are kept as PNG. The peak VRAM of a CLI engine's processes is polled from nvidia-smi.
- `models.toml`: role `video-enhance` (video-lanczos until the eval decides) and 10 models. `scripts/setup_worker_venv.sh`: recipes `video` (torch + spandrel, and the five weights files), `seedvr2` and `flashvsr-plus` (the CLI repos pinned to a commit under `<models>/src/`, and their weights).
- `evals/similarity.py`: kind `video` (the stills' image similarity, frame for frame). `evals/api.py`: `GET /api/evals/{name}/media/{item}?file=` serves an item's reference previews (`reference.preview`, `reference.crops[].path`) and no other file.
- `scripts/evals/video_clips.py`: **new** dataset builder from a folder of clips and its private `clips.toml` (crop, field order, regions per clip); writes the source enlarged nearest-neighbour (whole frame and each region) into `<data>/evals/media/<dataset>/` as the item's reference.
- `evals/specs/video-enhance-vhs.toml` (judged against plain lanczos: hqdn3d, Real-ESRGAN x4plus/x2plus/general-v3, RealPLKSR, SwinIR, SeedVR2 3B, FlashVSR+ Turbo/Base; guards latency 100x and failures, since VRAM against a 0-VRAM baseline cannot be a ratio) and `evals/specs/deinterlace-vhs.toml` (bwdif against yadif; QTGMC waits for VapourSynth plugins).
- `web/`: strata-react 1.0.31. The Judge tab draws a video pair in strata-react's `CompareVideo` (strata-react#156-158: one clock, side by side, swipe, fade and blink, zoom locked, the item's regions as boxes in the cropped frame, nearest-neighbour pixels, frame stepping, a loop kept across pairs of the same item, speeds down to 0.1x), with the answers in its legend and footer and the tape itself below. The Outputs tab keeps `VideoCompare` (videos on one clock, with the worker's region crops and the source) until `CompareVideoGrid` (#159, merged) is released.

**Evals: model judges beside people, and how far each agrees with them (branch `claude/project-thread-kjwkpt`)**
Jonathan asked whether models judge eval outputs (they did not: only his blind A/B picks) and wanted a model's verdict recorded beside his on the same pairs, to learn how good a judge it is before relying on it more; and judges sorted by kind, each with its own model.

- `src/stratamodels/evals/judges.py`: **new**. A spec's `[[judges]]`: kind `text` or `vision` (registry roles `judge-text`, `judge-vision`, each with its chosen model; a judge may name another model to trial it), or a cloud model via `cli = "codex" | "agy"` on the plan. A judge reads the item (and its pictures, for vision), the two answers as X and Y with every field that names the model removed, and answers {reason, winner}; asked both ways round by default, and a judge that changes its mind with the order gives a tie. `pairs = "judged"` (default: the pairs people judged) or `"all"`, `limit` per run, `auto` (judge each pair right after a person does). The analysis gains `judges`: verdicts, agreement with people (tie included), same winner where both picked one, Cohen's kappa, order consistency, disagreements, and what the judge alone would say against the baseline.
- `db/models.py`, `migrations/20261112_7b3e9d2c4f18_judgment_judges.py`: `eval_judgments.judge` (the judge's config hash; null for a person) and `detail` (each order's answer and reason). Nullable: every existing row stays a person's. A changed judge config or a new model for its kind is a new judge.
- `core.judgments` and the Judge tab count people only: a judge never decides a `judged` experiment or makes a pair look judged.
- `evals/api.py`: `POST /api/evals/{name}/judges/{judge}/run`, `GET .../judges/status`, `GET .../verdicts/{item_id}`; a person's judgment starts the `auto` judges on that pair. CLI `strata-models eval judge NAME [--judge J] [--limit N]` (exit 75 when a plan's allowance runs out).
- `evals/report.py`: a **Model judges** section after Human judgments. `evals/cloud.py`: the codex/agy calls moved out of `scripts/evals/record_cloud.py` (which imports them) so judges use the same official-CLI path.
- `models.toml`: roles `judge-text` and `judge-vision` (qwen3.5-9b-vl to start, unmeasured), served by the llama-server models.
- `web/`: the experiment page's Model judges table; after a judgment the unblinded pair shows what each judge said about it.

**Scheduler: several jobs at once, cloud and CPU jobs beside the GPU's (branch `claude/project-thread-kf7tb7`)**
The one worker thread ran one job at a time, so a 30 s cloud CLI call (the subscription-backends idea) or a CPU model would hold up the GPU queue, and two small GPU models that fit together still took turns.

- `src/stratamodels/scheduler.py`: a dispatcher decides (`dispatch`), each job runs on its own thread (`execute`; `step` still does both inline for the tests). Two lanes: zero-VRAM models (vram_gb 0) run up to `cpu_jobs` at once and never wait for the GPU or a lease, exclusive ones included; GPU jobs run up to `gpu_jobs` at once on different models, when they fit together. One job per model at a time; a running or loading model is never evicted; a loading model's estimate, and a running one's estimate beyond what it measured at load (sd-cpp allocates per job), count as promised, so a second job never starts into room the first is about to take. A GPU job that does not fit beside running ones waits and nothing on the GPU passes it (no starving big jobs); with nothing else running it starts as before. Leases wait for the room running jobs hold; an exclusive one waits until GPU jobs finish. A load is measured from the card only when no other GPU work overlapped it; otherwise the estimate stands. Load requests from the Models page run like jobs; an unload of a busy model waits for its job.
- `settings.py`, `/api/settings`, `strata-models set`, Settings page: `gpu_jobs` (default 2) and `cpu_jobs` (default 4), 1-16, applied at once (`STRATAMODELS_GPU_JOBS`, `STRATAMODELS_CPU_JOBS`). `gpu_jobs = 1` is the old one-at-a-time behaviour for the GPU.
- `/api/status`: `running` (every job running, with its lane), `slots`, `budget.pending_mb`, `resident[].busy`; `current` stays (the oldest running). CLI `status` and the Overview list every running job.

## 2026-11-10

**Evals page: analyses worked out ahead and kept in the database (branch `evals-precompute`)**
Jonathan found the evals page slow to the point of timing out. faces-bh took 81 to 97 s per analysis: the face-verification bootstrap re-read every embedding for each of its 2,800 samples. The analysis was memoised in memory only, so every restart, new output or judgment made the page wait again.

- `src/stratamodels/evals/metrics.py`: a `dataset` metric may have `prepare`/`on`: verification reads embeddings and works out the similarity matrix once, a bootstrap sample only picks rows and columns. faces-bh 97 s -> 11 s, every value and interval the same as before.
- `src/stratamodels/evals/summaries.py`: **new**. Each experiment's analysis kept in `eval_summaries` with the signature of what it read (spec, dataset version, outputs count and newest id, judgments, the analysis code). Worked out in the background when a run finishes, a judgment comes in, a spec is saved, and at the service's start. The page gets the kept one; when it is out of date and took over 1.5 s it gets it marked `summary.stale` while a fresh one is worked out (one worker, requests coalesce).
- `src/stratamodels/evals/api.py`: uses it; `POST /api/evals/{name}/refresh` for outputs changed from outside the service.
- `src/stratamodels/db/models.py`, `migrations/20261110_5c1d2e7f9a30_eval_summaries.py`: table `eval_summaries`.
- `src/stratamodels/evals/similarity.py`: `phonetic` no longer crashes on a word its rules empty ("gh"), which made the describe-photos Judge tab answer 500.
- `web/`: the experiment page says when its results are being updated and checks every 3 s until they are.
- `src/stratamodels/evals/core.py` `analyse`: a candidate with no output at all is "not run yet" (`dataset.not_run`) and no longer holds every comparison at 0 items. describe-photos showed "No outputs yet" with 7 of 9 candidates done because the two qwen3.8-27b candidates had not run; now it compares the 7 on 60 items. The page marks such a candidate "Not run yet".
- `web/` Judge tab: after a vote the buttons no longer stay disabled while the results tab's analysis reloads (it refreshes behind), and a picture can be clicked to choose it.

## 2026-11-09

**One CUDA per venv: Whisper as a venv-worker, the service's venv on CUDA 13 (branch `whisper-worker`)**
Jonathan asked to move Whisper into its own venv rather than keep onnxruntime pinned to CUDA 12, building on the venv-worker runtime the TTS work added and without duplicating it. onnxruntime 1.24+ needs CUDA 13 and CTranslate2 (newest 4.8.5) CUDA 12; both load cuDNN 9 by the same file name, so they cannot share a process.

- `src/stratamodels/workers/protocol.py`: **new**, the JSON-lines loop and `ParamError` every worker uses. `workers/tts.py`: uses it (its own copy removed).
- `src/stratamodels/workers/whisper.py`: **new**, Whisper (faster-whisper) as a worker: the load/decode/run code of `runtimes/whisper.py`, which is **removed** (and the `faster-whisper` runtime with it). A `clip` is now decoded alone (ffmpeg -ss/-to) with times kept those of the whole file.
- `src/stratamodels/runtimes/worker.py`: a worker's venv's own `nvidia/*/lib` folders go first on its library path, and the service's venv's are left off it.
- `src/stratamodels/models.toml`: the Whisper models run as `venv-worker` (`worker = "whisper"`, `venv = "whisper"`).
- `scripts/setup_worker_venv.sh`: a `whisper` recipe (faster-whisper with the CUDA 12 cuBLAS and cuDNN wheels).
- `pyproject.toml`, `uv.lock`: the `gpu` group drops faster-whisper and the CUDA 12 wheels, takes onnxruntime-gpu 1.31 (CUDA 13, served by torch's CUDA 13 wheels) and nvidia-curand (which torch lacks). `strata-models` launcher: every `nvidia/*/lib` of the venv on the path again (it is all CUDA 13).
- Tests: `tests/unit/test_whisper_worker.py` **new** (the worker with a fake model and ffmpeg, the shared loop); `tests/gpu` runs Whisper through the worker (and a clip). Measured on the RTX 3060: faces 0.04 s a photo warm on onnxruntime 1.31; Whisper turbo 2.0 GB, 0.41 s for 11 s of speech.
- After merging, on omarchy: `scripts/setup_worker_venv.sh whisper` (done) and `uv sync --group gpu`, then restart the service.

**Move the Python side to uv, ruff, pyright and the shared strata-python library (branch `claude/project-thread-iw7199`)**
Jonathan asked for every Python project to use the same tooling as [python-app-template](https://github.com/jburnhams/python-app-template): uv, ruff with `ruff format`, pyright and ty, one `scripts/check` gate, and the server code shared through [strata-python](https://github.com/jburnhams/strata-python) instead of copied. Behaviour of the service is unchanged except where noted.

- `pyproject.toml`, `uv.lock`: **new** `[project]`, `dev` and `gpu` dependency groups (the GPU stack is `uv sync --group gpu`), git sources for `omarchy-db` and `strata-python` (tracking its `main`; the lock pins the commit), tool configuration (ruff `E,F,I,B,UP,SIM,RUF,C4,PT,S,TID` with `pytest.importorskip` banned, pyright strict ratchet, coverage). `requirements*.txt` and `scripts/setup_env.*`: **removed**.
- `src/stratamodels/oslib.py`, `tests/unit/test_oslib.py`: **removed**, now `strata_python.oslib` (tested in that library).
- `src/stratamodels/settings.py`, `server/app.py`, `cli.py`: **main's database-backed versions are kept as they are** (merged 2026-11-09); an earlier version of this change moved settings, page serving and the `set` command onto `strata_python`, and that is dropped for this repo until its settings can be expressed there. `oslib` still comes from the library.
- `src/stratamodels/runtimes/{clip,faces,sdcpp,whisper}.py`: ruff format; a file-level pyright directive for the GPU libraries that are not installed in CI, each with its reason. `whisper.py`: `noqa: S607` for the ffmpeg call.
- All Python files: `ruff format` at line length 120 (a mechanical commit of its own), and the ruff rules above.
- `.github/workflows/unit.yml`, `integration.yml`: uv; `strata-check --fast` once on Linux 3.13. `upgrade-strata-python.yml`: **new**, weekly PR that moves the library pin after the gate. `.github/dependabot.yml`: **new**, daily, minor and patch grouped, no ignores.
- `tests/conftest.py`: the isolation and no-network fixtures come from the strata-python pytest plugin; a small autouse fixture keeps the database URL on a tmp SQLite file. `pyproject.toml` adds `pillow` (evals) and `opencv-python-headless` (dev, faces view tests), which main took from the old requirements files; ruff ignores B904, B905, S110, S310, S603, S607 and SIM105 for main's code, and pyright's strict entry for `settings.py` is dropped because main's rewrite is untyped. The fake-ASR eval spec's latency guard is 1e9, not 1000: the fake runs in microseconds, so latency ratios were scheduler noise and `test_run_caches_outputs_and_analysis_decides` failed about one run in seven (it asserted the recommendation, and the noise rejected the candidate). Correction to the earlier suite: that test was flaky, not seed-dependent. 0 failures in 30 runs after the change.
- `README.md`, `AGENTS.md`, `tests/README.md`, `strata-models` launcher: commands and comments for uv.
