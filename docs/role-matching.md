# Roles matched to models by capability, or pinned to one

Status: first slice built (PR 351), on the design in PR 350. Decisions (Jonathan, 2026-12-15): no `not_roles` for now (a failure means the capabilities need tweaking); "pinned not barred": a pinned role bars no other model that lists it, and the pinned model still serves other roles.

## Why

Each model listed its roles by hand (`roles = [...]`, about 15 names for a hosted LLM) and each role named one model, so a new role (`judge-lesson`) meant an edit on every model, a model left out silently could not serve it, and one inconsistent row (a role left by an unmerged branch) stopped the whole seed. Capabilities already existed for routing only (`modelconfig.py`: `tools`, `images`, `audio`, edited on the Model config page); the role's hand-kept list still decided who could serve it, so "no free model can serve judge-lesson" said nothing about what was missing.

## How it works now

- **Registry capabilities.** A model has `capabilities` (models.toml, the `models` table, `PUT /api/models/{key}`, `GET /api/registry`): what roles with `needs` match on (`json-schema` first). These are the registry's own: not the Model config page's `tools`/`images`/`audio`, which `GET /api/model-config` returns under the same word and routing still reads. Text in and out is assumed.
- **A role is one of three kinds** (models.toml, the `roles` table, `PUT /api/roles/{key}`):
  - *Listed* (no `needs`, no pin): only models that list it serve it, as before. Specialist roles and eval candidates stay here, so a generic text role never picks up a specialist model such as `pangram-detect`.
  - *Matched* (`needs = [...]`, optional `min_context` in tokens): every model with those capabilities serves it, plus any that list it. The context floor counts only where a model's context is known. `model` stays the first pick.
  - *Pinned* (`pinned = true`): `model` serves it with no list and no capability match (the role is that model: `speech-restore`). Pinning bars nobody: a model that lists the role (an eval candidate such as `deepfilternet3`) still serves it, and the pinned model still serves any other role it lists or matches.
- **`Model.roles` is derived** in `Registry`: the model's own list, the matched roles it qualifies for, the roles pinned to it. A role leaves the hand lists only when it becomes matched, in the same change (as `judge-lesson` did); roles with no `needs` keep their lists.
- **A role the first pick cannot serve** raises from a file. From the tables it is left out and named in `Registry.problems` (also `problems` in `GET /api/registry`), so one stale row never stops the service or an unrelated edit. `seed` returns the problems and still seeds the rest; it refuses only when the seed itself newly breaks a role edited here, and an edit through the API is refused only for problems it newly causes.
- **Errors name what is missing**: `model 'x' cannot serve role 'judge-lesson': it lacks json-schema`. A model that lists a matched role by hand serves it without the capability (an eval candidate).

## Not done

- The registry's capabilities and the Model config page's are two vocabularies, joined only by the word; a later change should unify them.
- Routing's catalogue (`offers.*.roles`) still lists roles by hand.
- Only `judge-lesson` is matched; moving the other roles over is one at a time (read each model's list once to set capabilities, then remove the name from the lists).
