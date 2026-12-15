# Design proposal: roles match models by capability (or pin one)

Status: first slice built (branch `claude/role-matching`). Decisions (Jonathan, 2026-12-15): no `not_roles` for now (a failure means the capabilities need tweaking); "pinned not barred": a pinned role does not bar other models or the pinned model's other roles.

## Built in the first slice

- `models.capabilities` (models.toml, the tables, `PUT /api/models`) and `roles.needs`, `min_context`, `pinned` (migration `7d1a3b5c9e68`). `Registry` derives each model's roles: its own list, the matched roles it qualifies for, the roles pinned to it; a model's own list still counts, so a pinned role bars nobody. A context floor counts only where the model's context is known.
- `judge-lesson` is the first matched role (`needs = ["json-schema"]`); its name is gone from every model's list, and the models that took it carry `capabilities = ["json-schema"]`.
- A role whose first pick cannot serve it raises from a file; from the tables it is left out and named in `Registry.problems`, and `seed` returns it under `problems` instead of writing nothing. A seed still refuses when the problem breaks a role edited here.
- Not yet: the capabilities are the registry's own and are not the Model config page's `tools`/`images`/`audio`; routing's catalogue (`offers.*.roles`) still lists roles by hand; the other roles' hand lists stay until each is moved over.


Asked for: a model should have capabilities, a group should know the capabilities it holds, and a role that wants a model should say what it needs and be matched on that. A role may instead name the one model it needs.

## What is true today

- **Two separate lists decide who serves a role.** `models.toml` gives every role one `model`, and every model a hand-kept `roles = [...]` list (about 15 names for a hosted LLM). `Registry.resolve` refuses a model whose list lacks the role, and `Registry.__init__` refuses the whole file when a role's model does not list it.
- **A new role costs one edit per model.** `judge-lesson` meant adding the name to every model that had `judge-story`. A model missed from the list silently cannot serve it.
- **One inconsistent row blocks the whole seed.** `seed()` builds the registry from the file first, so a database row left by an unmerged branch (`speech-restore`) stopped `judge-lesson` from arriving at all.
- **Capabilities already exist, but only for routing.** `modelconfig.py` stores each model's size group and its `capabilities` (`tools`, `images`, `audio`), editable on the Model config page; `groups.needs(role, params)` derives what a job needs (images for `IMAGES` roles, audio for `AUDIO` roles, tools when the job sends any) and `routing.group_members` filters on it. A job can ask for `free-medium` and get the models in that group that have what it needs. That filter still starts from the role's hand-kept model list, which is why "no free model can serve judge-lesson" says nothing about what is missing.

## Proposal

1. **More capabilities, as facts about the model.** Add `json-schema` (takes a strict output schema), `long-context` as a number (`context_tokens` already exists: use it, not a tag), and keep `images`, `audio`, `tools`. Text in and out is assumed.
2. **A role declares one of two things** in `models.toml`:
   - `needs = ["json-schema"]` with `min_context = 8000` (matched): any served model that has them can serve it; `model` stays as the first pick, and `free` or a size group still narrows it.
   - `model = "mossformer2-se-48k", pinned = true` (pinned): that model serves it with no list and no capability match. For roles that are the model, such as `speech-restore`. Pinning bars nobody: a model that lists the role (an eval candidate such as `deepfilternet3`) still serves it, and the pinned model still serves any other role.
   - A role with **no** `needs` and no pin is not matched at all: only models that list it serve it, as today. So a generic text role never picks up a specialist model such as `pangram-detect`; a role opts in to matching by naming what it needs.
3. **`model_roles` becomes derived.** `Model.roles` is computed from the roles' needs and the model's capabilities, plus the pinned ones. A model's hand-kept `roles = [...]` list stays the record for every role that has no `needs` (specialist roles, and eval candidates); a role leaves the lists only when it becomes matched, and then its name is removed from each model's list in the same change, as `judge-lesson` was. Moving a role over reads the lists once to set capabilities (a model that lists `vision-language` gets `images`, one that lists `transcribe` gets `audio`). There is no opt-out by name (`not_roles`) for now: a model that fails a role is fixed by correcting its capabilities.
4. **Errors say what is missing.** "No free model can serve judge-lesson" becomes "judge-lesson needs json-schema and 8000 tokens; the free models have json-schema but none is registered with enough context" (or whichever applies).
5. **Seeding warns, it does not block.** A role whose model does not match, or a row left by another branch, is reported (`problems`) and the rest of the file still seeds. The row stays in the table; `Registry.from_db` leaves that role out and loads every other role, so one stale row never stops the service. A problem that would break a role someone edited by hand still refuses the seed.
6. **The preferred model still comes from evals** (the role's `model`, and apps' preferences). Capability matching decides who is allowed, not who is best.

## Decisions needed

- Are `json-schema` and a context floor the right first extra capabilities, or should capabilities stay as the three that exist and the context floor be the only addition?
- Are `not_roles` exclusions wanted, or should a failing model simply lose the capability?
- Should a role's `pinned` model also be forbidden as a choice for other roles (the current rule: a model only serves roles it lists)?

## Build order if adopted

1. Capabilities and role `needs` in the model, the config table and the page, with `model_roles` still read as today (no behaviour change).
2. Derive `Model.roles`; move roles over to `needs` one at a time, deleting each from the lists as it goes (roles with no `needs` keep their lists).
3. Seed warns instead of refusing; matching errors name the missing capability.
