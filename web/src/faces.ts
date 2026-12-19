// The face store's API (src/stratamodels/faces/api.py, docs/database.md#faces) as the web app uses it: people, their faces, the groups
// nobody has named, the pairs of people that look like one person, and the opt-in tags. Everything the app writes is in the app's own name
// (APP), so a decision made here is told apart from one an app made.
import type { PartialDatePrecision, PartialDateValue } from 'strata-react'
import { withBase } from './api'

export const APP = 'strata-models'

export type Relation = 'sibling' | 'twin' | 'parent' | 'child'
export interface Relative { identity_id: number; relation: Relation }
export interface Face {
  id: number
  image_id: number
  box: [number, number, number, number]
  width_px?: number
  height_px?: number
  iod_px?: number | null
  det_score: number
  found_by: string
  /** The label of the face's current decision (`human`, `hint`, `embed`, `auto`, `import` or an app's own) and the app that made it. */
  decided_by?: string | null
  decided_app?: string | null
  identity_id: number | null
  status: 'confirmed' | 'rejected' | 'suggested' | null
  taken_at?: number | null
  taken_precision?: string | null
  capture_type?: string | null
  age_years?: number | null
  age_min?: number | null
  age_max?: number | null
  age_source?: 'human' | 'model' | null
  age_model?: string | null
  implied_age_years?: number | null
  effective_age_years?: number | null
  age_band?: string | null
}
export interface FaceImage { id: number; app: string; ref: string; path: string | null; width: number | null; height: number | null; taken_at: number | null; capture_type?: string | null; taken_precision?: string | null; taken_source?: string | null; medium: string | null; rotation?: number | null; rotation_source?: string | null; tags: string[]; faces: Face[] }
export interface Person { id: number; name: string | null; fields: Record<string, unknown>; apps: Record<string, { app_ref: string | null; fields: Record<string, unknown> }>; merged_into: number | null; merged: number[]; faces: number; suggested: number }
/** The next round of a person's suggested faces, most certain first: `distance` to their model, built from their confirmed faces
 * (`basis` confirmed) or, before 3 are confirmed, from the tightest group of their suggestions (`basis` group). */
export interface Review { basis: 'confirmed' | 'group' | null; basis_faces: number; suggested: number; confirmed: number; near: Record<string, number>; counts: Record<string, number>; left_out?: number; items: (Face & { distance: number })[] }
/** A confirmed face that looks doubtful: `distance` from the centre of the person's faces, `margin` above 0 when it is nearer another person (`closer_to`); `margin` is null when nobody else had enough faces to compare. */
export interface Doubtful extends Face { distance: number; margin: number | null; closer_to: number | null }
/** A confirmed person a face looks like: `votes` of its nearest confirmed faces are theirs, `best` the closest distance. */
export interface Likeness { identity_id: number; name: string | null; votes: number; best: number; mean: number }
export interface Identified { model: string; width: number; height: number; faces: { box: [number, number, number, number]; det_score: number; people: Likeness[] }[] }
/** The people confirmed in the same pictures as a person: `pictures` shared with them, out of the person's own `of`. */
export interface Together { of: number; items: { identity_id: number; name: string | null; pictures: number }[] }
/** One of the best N pictures of a person over a date range: where it was taken, how old they were, and its own score. */
export interface BestPick { face_id: number; image_id: number; app: string; ref: string; taken_at: number; age: number | null; score: number; dated_by?: 'date' | 'age'; rotate?: number }
export interface BestSet { allowed: boolean; n: number; pool: number; range?: [number, number]; redated?: number; found?: number; score?: number; parts?: Record<string, number>; dropped?: { count: number; reasons: Record<string, number> } | unknown[]; items: BestPick[] }
/** A box in a picture's own pixels (w by h) as it lies once the picture is turned `turns` quarter turns clockwise (the upright preview). */
export function turnBox([x0, y0, x1, y1]: [number, number, number, number], w: number, h: number, turns: number): [number, number, number, number] {
  const t = ((turns % 4) + 4) % 4
  if (t === 1) return [h - y1, x0, h - y0, x1]
  if (t === 2) return [w - x1, h - y1, w - x0, h - y0]
  if (t === 3) return [y0, w - x1, y1, w - x0]
  return [x0, y0, x1, y1]
}
export interface Group { faces: number[]; size: number }
export interface SearchHit { face: Face; distance: number; app: string; ref: string }
export interface SuggestResult { model: string; dry_run: boolean; identity_id: number | null; hint_suggested: number; embed_suggested: number; suggested: number; by_person: { identity_id: number; suggested: number }[]; batch: number | null }
export interface Suggestion { a: number; b: number; distance: number; apps_a: string[]; apps_b: string[] }
export interface Tag { tag: string; images: number; opt_in: boolean; share_named: boolean; note: string }

async function call<T>(method: string, u: string, body?: unknown): Promise<T> {
  const r = await fetch(withBase(u), { method, headers: body === undefined ? undefined : { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
  const d = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error((d as { detail?: string }).detail || `${r.status} ${r.statusText}`)
  return d as T
}

const src = (source: string) => (source ? `&tag=${encodeURIComponent(source)}` : '')

export const facesApi = {
  /** Who is in a picture: each face found, with the confirmed people it looks like (none: nobody known). The picture is sent as the body. */
  identify: async (file: File): Promise<Identified> => {
    const r = await fetch(withBase(`/api/faces/identify?app=${APP}`), { method: 'POST', headers: { 'Content-Type': file.type || 'application/octet-stream' }, body: file })
    const d = await r.json().catch(() => ({}))
    if (!r.ok) throw new Error((d as { detail?: string }).detail || `${r.status} ${r.statusText}`)
    return d as Identified
  },
  /** People, or with `source` (a tag: an app's name or a tag it gave) only those with faces there, counting those faces. */
  people: (q = '', source = '') => call<{ items: Person[] }>('GET', `/api/identities?limit=500${q ? `&q=${encodeURIComponent(q)}` : ''}${src(source)}`).then(r => r.items),
  person: (id: number) => call<Person>('GET', `/api/identities/${id}`),
  /** A person's faces in one state, best detected first: `confirmed` (theirs) or `suggested` (an app's proposal waiting for a person). */
  facesOf: (id: number, limit = 500, status: 'confirmed' | 'suggested' = 'confirmed', offset = 0) =>
    call<{ items: Face[] }>('GET', `/api/identities/${id}/faces?limit=${limit}${status === 'confirmed' ? '' : `&status=${status}`}${offset ? `&offset=${offset}` : ''}`).then(r => r.items),
  /** Every face suggested for a person (the service answers up to 5000 a call). */
  allSuggested: async (id: number): Promise<number[]> => {
    const out: number[] = []
    for (let offset = 0; ; offset += 5000) {
      const page = await facesApi.facesOf(id, 5000, 'suggested', offset)
      out.push(...page.map(f => f.id))
      if (page.length < 5000) return out
    }
  },
  /** The next round of a person's suggestions (`limit` most certain), or with `minLikeness` every one at least that alike. */
  review: (id: number, limit = 48, minLikeness?: number, source = '') => call<Review>('GET', `/api/identities/${id}/review?limit=${limit}${minLikeness === undefined ? '' : `&min_likeness=${minLikeness}`}${src(source)}`),
  /** The best `n` of a person's confirmed faces between two dates (a year, a month or a day), spread over the range, for a montage of aligned faces. A date left out is the earliest or latest there is. */
  bestSet: (id: number, n: number, start: string, end: string) => call<BestSet>('POST', `/api/identities/${id}/montage-set`, { n, ...(start ? { start } : {}), ...(end ? { end } : {}) }),
  /** The people confirmed in the same pictures as a person, most shared first. */
  together: (id: number, limit = 12) => call<Together>('GET', `/api/identities/${id}/together?limit=${limit}`),
  /** The person's confirmed faces that look doubtful (far from their other faces, or nearer someone else), the most doubtful first, `doubtful` in all; changes nothing. */
  check: (id: number, limit = 48) => call<{ confirmed: number; basis_faces: number; doubtful: number; items: Doubtful[] }>('GET', `/api/identities/${id}/check?limit=${limit}`),
  rename: (id: number, name: string) => call<Person>('PATCH', `/api/identities/${id}`, { name }),
  updateFields: (id: number, fields: Record<string, unknown>) => call<Person>('PATCH', `/api/identities/${id}`, { fields }),
  create: (name: string) => call<Person>('POST', '/api/identities', { name }),
  /** One decision on some faces: theirs (`confirmed`), not theirs (`rejected` with the person), or not a face at all (`rejected`, nobody). */
  assign: (faceIds: number[], identityId: number | null, status: 'confirmed' | 'rejected' = 'confirmed') => call<{ batch: number }>('POST', '/api/faces/assign', { face_ids: faceIds, identity_id: identityId, app: APP, status }),
  /** Record append-only human age confirmations or model guesses on existing faces. */
  setAges: (items: { face_id: number; age_years: number | null; age_min?: number | null; age_max?: number | null; source?: 'human' | 'model'; note?: string | null }[]) =>
    call<{ saved: number }>('POST', '/api/faces/ages', { app: APP, items }),
  /** Run the face-age model (MiVOLO v2) on undated or selected faces and store model estimates. */
  estimateAges: (opts: { identity_id?: number; face_ids?: number[]; include_dated?: boolean; force?: boolean; limit?: number; dry_run?: boolean }) =>
    call<{ model: string; pending: number; saved: number; skipped: number; dry_run: boolean }>('POST', '/api/faces/estimate-ages', { app: APP, ...opts }),
  face: (id: number) => call<Face>('GET', `/api/faces/${id}`),
  image: (id: number) => call<FaceImage>('GET', `/api/faces/images/${id}`),
  /** Quarter turns clockwise (0-3, on top of EXIF) that make a picture upright; its preview and every face's crop follow. */
  setImageRotation: (id: number, turns: number) => call<FaceImage>('PUT', `/api/faces/images/${id}/rotation`, { turns }),
  /** Nearest matching faces to `faceId` across all tags/identities (confirmed, suggested, rejected, or untagged). */
  search: (faceId: number, k = 48, source = '') =>
    call<{ model: string; hits: SearchHit[] }>('POST', '/api/faces/search', {
      app: APP,
      face_id: faceId,
      k,
      ...(source ? { tags: [source] } : {}),
    }),
  /** Run the unified batch suggestion process (all people, or one person when `identityId` is given). */
  suggest: (identityId?: number, source = '') =>
    call<SuggestResult>('POST', '/api/faces/suggest', {
      app: APP,
      ...(identityId !== undefined ? { identity_id: identityId } : {}),
      ...(source ? { tags: [source] } : {}),
    }),
  /** Faces nobody has decided about, grouped; faces waiting on a suggestion are decided on their person's page, so they are left out. */
  groups: (source = '') => call<{ clusters: Group[] }>('POST', '/api/faces/cluster', { app: APP, suggested: false, ...(source ? { tags: [source] } : {}) }).then(r => r.clusters),
  suggestions: () => call<{ items: Suggestion[] }>('GET', '/api/identities/merge-suggestions').then(r => r.items),
  merge: (id: number, into: number) => call<Person>('POST', `/api/identities/${id}/merge`, { into, app: APP }),
  notSame: (a: number, b: number) => call<unknown>('POST', '/api/identities/not-same', { a, b }),
  tags: () => call<{ items: Tag[] }>('GET', '/api/faces/tags').then(r => r.items),
  setTag: (tag: string, optIn: boolean, shareNamed?: boolean) =>
    call<unknown>('PUT', `/api/faces/tags/${encodeURIComponent(tag)}`, shareNamed === undefined ? { opt_in: optIn } : { opt_in: optIn, share_named: shareNamed }),
  cropUrl: (faceId: number, px = 192) => withBase(`/api/faces/crops/${faceId}_${px}.webp`),
  pictureUrl: (imageId: number, turns = 0) => withBase(`/api/faces/images/${imageId}/picture${turns ? `?r=${turns}` : ''}`), // the turn in the URL: a turned picture is another file for the browser's cache
  referencePacks: (id: number) => call<{ items: ReferencePack[] }>('GET', `/api/identities/${id}/reference-packs`).then(r => r.items),
  generateReferencePack: (id: number, body: { target_age: number; gender?: string | null; poses?: ReferencePose[]; seed?: number | null }) =>
    call<ReferencePack>('POST', `/api/identities/${id}/reference-packs`, body),
  setReferencePackPinned: (id: number, packId: string, pinned: boolean) =>
    call<ReferencePack>('PATCH', `/api/identities/${id}/reference-packs/${encodeURIComponent(packId)}`, { pinned }),
  regenerateReferencePackSlot: (id: number, packId: string, pose: ReferencePose) =>
    call<ReferencePack>('POST', `/api/identities/${id}/reference-packs/${encodeURIComponent(packId)}/regenerate`, { pose }),
  deleteReferencePack: (id: number, packId: string) =>
    call<{ deleted: boolean }>('DELETE', `/api/identities/${id}/reference-packs/${encodeURIComponent(packId)}`),
  packImageUrl: (url: string) => withBase(url),
}

export type ReferencePose = 'front' | 'left_30' | 'right_30' | 'left_45' | 'right_45'

export type ReferencePackSlot = {
  pose: ReferencePose
  target_yaw: number
  job_id: string | null
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  detected_yaw: number | null
  seconds: number | null
  seed: number | null
  error: string | null
  portrait_url: string | null
  crop_url: string | null
}

export type ReferencePack = {
  id: string
  identity_id: number
  target_age: number
  gender: string | null
  pinned: boolean
  evidence_class: 'synthesised'
  model: string | null
  created_at: number | null
  conditioning_refs: { face_id: number; age_years: number | null }[]
  slots: ReferencePackSlot[]
}

/** A person's name as a sentence uses it: an unnamed person is still someone ("Person 12"). */
export const personName = (p: Pick<Person, 'id' | 'name'> | undefined, id?: number) => p?.name || `Person ${p?.id ?? id}`

function readPartialDate(fields: Record<string, unknown>, prefix: 'birth' | 'death'): PartialDateValue {
  const date = typeof fields[`${prefix}_date`] === 'string' ? (fields[`${prefix}_date`] as string) : ''
  if (!date) return null
  const rawPrec = typeof fields[`${prefix}_precision`] === 'string' ? (fields[`${prefix}_precision`] as string) : ''
  const precision: PartialDatePrecision = rawPrec === 'day' || rawPrec === 'month' || rawPrec === 'year' || rawPrec === 'circa'
    ? rawPrec
    : date.length === 10 ? 'day' : date.length === 7 ? 'month' : 'year'
  return { date, precision }
}

/** Read a `PartialDateValue` (`birth_date` + `birth_precision`) from a person's `fields`. */
export const readBirth = (fields: Record<string, unknown>): PartialDateValue => readPartialDate(fields, 'birth')

/** Read a `PartialDateValue` (`death_date` + `death_precision`) from a person's `fields`. */
export const readDeath = (fields: Record<string, unknown>): PartialDateValue => readPartialDate(fields, 'death')

/** Read a person's `birth_source` or `death_source` string, or `null` when unset. */
export const readDateSource = (fields: Record<string, unknown>, prefix: 'birth' | 'death'): string | null =>
  typeof fields[`${prefix}_source`] === 'string' ? (fields[`${prefix}_source`] as string) : null

/** Build `{prefix}_{date,precision,source}` for `updateFields`, preserving the prior source when the date is unchanged. */
export function datedFields(
  prefix: 'birth' | 'death',
  next: PartialDateValue,
  initial: PartialDateValue,
  initialSource: string | null,
): Record<string, string | null> {
  const unchanged = next?.date === initial?.date && next?.precision === initial?.precision
  return {
    [`${prefix}_date`]: next?.date ?? null,
    [`${prefix}_precision`]: next?.precision ?? null,
    [`${prefix}_source`]: !next ? null : unchanged ? initialSource : 'human',
  }
}

/** Route a save error from `updateFields` to the date field it concerns (`death` if the message mentions death, else `birth`). */
export function dateFieldError(error: string | null | undefined, field: 'birth' | 'death'): string | undefined {
  if (!error) return undefined
  return /\bdeath/i.test(error) === (field === 'death') ? error : undefined
}
