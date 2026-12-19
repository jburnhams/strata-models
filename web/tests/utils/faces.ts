// The face store as the Faces screens see it: three people (one with three suggested faces), one photo with three faces on it, two unnamed
// groups, one possible duplicate and two tags, plus msw handlers for every face endpoint the app calls. Writes are recorded in `faceMock.calls` and change the state, so a test
// sees what a person would after the request.
import { http, HttpResponse } from 'msw'
import type { Face, FaceImage, Group, Person, ReferencePack, ReferencePose, SearchHit, Suggestion, Tag } from '../../src/faces'

const person = (o: Partial<Person>): Person => ({ id: 1, name: 'Ada', fields: {}, apps: {}, merged_into: null, merged: [], faces: 0, suggested: 0, ...o })
const face = (o: Partial<Face>): Face => ({ id: 11, image_id: 100, box: [100, 100, 300, 340], det_score: 0.9, found_by: 'detector', identity_id: null, status: null, ...o })

const initial = () => ({
  people: [person({ id: 1, name: 'Ada', faces: 3, apps: { 'bright-horizons': { app_ref: 'c1', fields: { room: 'Robins' } } } }), person({ id: 2, name: null, faces: 1 }), person({ id: 3, name: 'Cy', faces: 2, suggested: 3, apps: { 'strata-360': { app_ref: null, fields: {} } } })],
  faces: {
    1: [face({ id: 11, identity_id: 1, status: 'confirmed' }), face({ id: 12, image_id: 101, identity_id: 1, status: 'confirmed' }), face({ id: 13, image_id: 102, identity_id: 1, status: 'confirmed' })],
    2: [face({ id: 14, image_id: 101, identity_id: 2, status: 'confirmed' })],
    3: [face({ id: 15, image_id: 103, identity_id: 3, status: 'confirmed' }), face({ id: 16, image_id: 103, identity_id: 3, status: 'confirmed' })],
  } as Record<number, Face[]>,
  suggested: { 3: [face({ id: 61, image_id: 100, identity_id: 3, status: 'suggested' }), face({ id: 62, image_id: 101, identity_id: 3, status: 'suggested' }), face({ id: 63, image_id: 102, identity_id: 3, status: 'suggested' })] } as Record<number, Face[]>,
  images: {
    100: { id: 100, app: 'bright-horizons', ref: 'r1', path: '/p/a.jpg', width: 2000, height: 1000, taken_at: 1_700_000_000, medium: 'faces/medium/100.webp', tags: ['bright-horizons'], faces: [face({ id: 11, identity_id: 1, status: 'confirmed' }), face({ id: 21, box: [900, 200, 1100, 450] }), face({ id: 22, box: [1500, 600, 1560, 660], status: 'rejected' })] },
    101: { id: 101, app: 'strata-360', ref: 'r2', path: null, width: null, height: null, taken_at: null, medium: null, tags: [], faces: [] },
    102: { id: 102, app: 'strata-360', ref: 'r3', path: null, width: 640, height: 480, taken_at: null, medium: null, tags: [], faces: [face({ id: 13, image_id: 102, box: [10, 10, 100, 120], identity_id: 1, status: 'confirmed' }), face({ id: 23, image_id: 102, box: [300, 10, 400, 120], identity_id: 3, status: 'confirmed' })] },
  } as Record<number, FaceImage>,
  groups: [{ faces: [31, 32, 33], size: 3 }, { faces: [41, 42], size: 2 }] as Group[],
  suggestions: [{ a: 1, b: 3, distance: 0.3, apps_a: ['bright-horizons'], apps_b: ['strata-360'] }] as Suggestion[],
  tags: [{ tag: 'bright-horizons', images: 40, opt_in: false, share_named: false, note: '' }, { tag: 'nursery', images: 5, opt_in: true, share_named: false, note: 'children' }, { tag: 'face-tracks-eval', images: 9, opt_in: false, share_named: false, note: '' }] as Tag[],
  packs: {} as Record<number, ReferencePack[]>,
  searchHits: [
    { face: face({ id: 21, image_id: 100, box: [900, 200, 1100, 450], identity_id: null, status: null }), distance: 0.12, app: 'bright-horizons', ref: 'r1' },
    { face: face({ id: 15, image_id: 102, box: [300, 10, 400, 120], identity_id: 3, status: 'confirmed' }), distance: 0.21, app: 'strata-360', ref: 'r3' },
    { face: face({ id: 61, image_id: 100, box: [100, 100, 200, 200], identity_id: 3, status: 'suggested' }), distance: 0.28, app: 'bright-horizons', ref: 'r1' },
    { face: face({ id: 22, image_id: 100, box: [1500, 600, 1560, 660], identity_id: null, status: 'rejected' }), distance: 0.35, app: 'bright-horizons', ref: 'r1' },
  ] as SearchHit[],
  calls: [] as string[],
  fail: null as string | null, // the path of a write that answers 500
  hold: null as Promise<void> | null, // a review from one source waits for this, to see the screen between sources
})

export const faceMock = initial()
export const resetFaces = () => Object.assign(faceMock, initial())

const failing = (path: string) => (faceMock.fail === path ? HttpResponse.json({ detail: 'the face store is busy' }, { status: 500 }) : null)
const notFound = (what: string) => HttpResponse.json({ detail: `no such ${what}` }, { status: 404 })

export const faceHandlers = [
  http.get('/api/identities', ({ request }) => {
    const sp = new URL(request.url).searchParams
    const q = (sp.get('q') || '').toLowerCase(), tag = sp.get('tag')
    if (tag) faceMock.calls.push(`people from ${tag}`)
    // one source: only Cy has faces there, one of their suggestions
    const seen = tag ? faceMock.people.filter(p => p.id === 3).map(p => ({ ...p, faces: 0, suggested: 1 })) : faceMock.people
    return HttpResponse.json({ items: seen.filter(p => !q || (p.name || '').toLowerCase().includes(q)) })
  }),
  http.post('/api/identities', async ({ request }) => {
    const b = (await request.json()) as { name: string }
    faceMock.calls.push(`create ${b.name}`)
    const p = person({ id: 50 + faceMock.people.length, name: b.name })
    faceMock.people.push(p)
    return HttpResponse.json(p, { status: 201 })
  }),
  http.get('/api/identities/merge-suggestions', () => HttpResponse.json({ model: 'buffalo_l', items: faceMock.suggestions })),
  http.post('/api/identities/not-same', async ({ request }) => {
    const b = (await request.json()) as { a: number; b: number }
    faceMock.calls.push(`not-same ${b.a} ${b.b}`)
    faceMock.suggestions = faceMock.suggestions.filter(s => !(s.a === b.a && s.b === b.b))
    return HttpResponse.json({ a: b.a, b: b.b })
  }),
  http.get('/api/identities/:id', ({ params }) => { const p = faceMock.people.find(x => x.id === Number(params.id)); return p ? HttpResponse.json(p) : notFound('person') }),
  http.patch('/api/identities/:id', async ({ params, request }) => {
    const f = failing('rename'); if (f) return f
    const b = (await request.json()) as { name?: string; fields?: Record<string, unknown> }
    if (b.name !== undefined) faceMock.calls.push(`rename ${params.id} ${b.name}`)
    if (b.fields !== undefined) faceMock.calls.push(`fields ${params.id} ${JSON.stringify(b.fields)}`)
    faceMock.people = faceMock.people.map(p => {
      if (p.id !== Number(params.id)) return p
      const nextFields = b.fields ? Object.fromEntries(Object.entries({ ...p.fields, ...b.fields }).filter(([, v]) => v !== null)) : p.fields
      return { ...p, ...(b.name !== undefined ? { name: b.name } : {}), fields: nextFields }
    })
    return HttpResponse.json(faceMock.people.find(p => p.id === Number(params.id)))
  }),
  http.get('/api/identities/:id/review', async ({ params, request }) => {
    const q = new URL(request.url).searchParams
    const id = Number(params.id), limit = Number(q.get('limit') || 48), min = q.get('min_likeness'), tag = q.get('tag')
    faceMock.calls.push(`review ${id} up to ${limit}${min ? ` at ${min}` : ''}${tag ? ` from ${tag}` : ''}`)
    if (tag && faceMock.hold) await faceMock.hold
    const scored = (faceMock.suggested[id] ?? []).slice(0, tag ? 1 : undefined).map((f, i) => ({ ...f, distance: 0.1 + i * 0.15 }))
    const counts = Object.fromEntries([0.5, 0.6, 0.7, 0.8, 0.9].map(x => [x.toFixed(2), scored.filter(f => 1 - f.distance >= x - 1e-9).length]))
    const items = scored.filter(f => !min || 1 - f.distance >= Number(min) - 1e-9).slice(0, limit)
    const confirmed = (faceMock.faces[id] ?? []).length
    return HttpResponse.json({ basis: items.length ? (confirmed >= 3 ? 'confirmed' : 'group') : null, basis_faces: confirmed >= 3 ? confirmed : items.length, suggested: items.length, confirmed, near: { '0.3': items.filter(f => f.distance < 0.3).length, '0.4': items.filter(f => f.distance < 0.4).length, '0.5': items.length }, counts, left_out: 0, items })
  }),
  http.post('/api/faces/identify', async ({ request }) => {
    const f = failing('identify'); if (f) return f
    const body = await request.blob()
    faceMock.calls.push(`identify ${request.headers.get('content-type')} ${body.size}`)
    if (body.size === 2) return HttpResponse.json({ model: 'buffalo', width: 400, height: 200, faces: [] }) // a picture with no face in it
    // like the service: each face found, with the confirmed people it looks like; the second face is nobody known (and Cy has no name)
    return HttpResponse.json({ model: 'buffalo', width: 400, height: 200, faces: [{ box: [20, 20, 120, 140], det_score: 0.99, people: [{ identity_id: 1, name: 'Ada', votes: 9, best: 0.12, mean: 0.2 }, { identity_id: 3, name: null, votes: 2, best: 0.4, mean: 0.45 }] }, { box: [220, 30, 300, 130], det_score: 0.9, people: [] }] })
  }),
  http.post('/api/identities/:id/montage-set', async ({ params, request }) => {
    const f = failing('montage'); if (f) return f
    const b = await request.json() as { n: number; start: string; end: string }
    faceMock.calls.push(`montage ${params.id} ${b.n} ${b.start ?? ''}..${b.end ?? ''}`)
    const id = Number(params.id)
    if (id === 3) return HttpResponse.json({ allowed: false, n: b.n, items: [], pool: 0, dropped: [] })
    if (b.start === '1990') return HttpResponse.json({ allowed: true, n: b.n, pool: 4, found: 0, dropped: { count: 0, reasons: {} }, items: [] })
    // like the service: the picks in date order, with the age at the time, and what was left out
    const items = (faceMock.faces[id] ?? []).slice(0, 2).map((x, i) => ({ face_id: x.id, image_id: x.image_id, app: 'a', ref: `r${i}`, taken_at: 1500000000 + i * 31536000, age: i ? null : 31.4, score: 0.9, dated_by: !b.start && i ? 'age' : 'date', rotate: i ? 1 : 0 }))
    return HttpResponse.json({ allowed: true, n: b.n, pool: 40, found: items.length, redated: b.start ? 0 : 1, score: 0.7, parts: { face: 0.9, ages: 0.8, alike: 0.7 }, dropped: { count: 5, reasons: { 'no date': 3, 'a generated picture': 2 } }, items })
  }),
  http.get('/api/identities/:id/together', ({ params }) => {
    const f = failing('together'); if (f) return f
    faceMock.calls.push(`together ${params.id}`)
    // like the service: people sharing pictures, most first; only Ada has any
    return HttpResponse.json(Number(params.id) === 1 ? { of: 12, items: [{ identity_id: 3, name: 'Cy', pictures: 7 }, { identity_id: 9, name: null, pictures: 2 }] } : { of: 0, items: [] })
  }),
  http.get('/api/identities/:id/check', ({ params, request }) => {
    const f = failing('check'); if (f) return f
    const id = Number(params.id), limit = Number(new URL(request.url).searchParams.get('limit') || 48)
    faceMock.calls.push(`check ${id} up to ${limit}`)
    // like the service: only the doubtful ones, most doubtful first; here Ada's last face looks like someone else and the one before is only far from the rest
    const mine = faceMock.faces[id] ?? []
    const items = id === 1 ? mine.slice(-2).reverse().map((f, i) => ({ ...f, distance: 0.8 - i * 0.2, margin: i === 0 ? 0.3 : null, closer_to: i === 0 ? 3 : null })) : []
    return HttpResponse.json({ confirmed: mine.length, basis_faces: mine.length, doubtful: items.length, items: items.slice(0, limit) })
  }),
  http.get('/api/identities/:id/faces', ({ params, request }) => {
    const q = new URL(request.url).searchParams
    if (faceMock.fail === 'faces' && q.get('offset')) return HttpResponse.json({ detail: 'the face store is busy' }, { status: 500 })
    const limit = Number(q.get('limit') || 500), offset = Number(q.get('offset') || 0), status = q.get('status') || 'confirmed'
    faceMock.calls.push(status === 'confirmed' ? `faces of ${params.id} up to ${limit}` : `${status} of ${params.id} from ${offset} up to ${limit}`)
    const from = status === 'suggested' ? faceMock.suggested : faceMock.faces
    return HttpResponse.json({ items: (from[Number(params.id)] ?? []).slice(offset, offset + limit) })
  }),
  http.post('/api/identities/:id/merge', async ({ params, request }) => {
    const b = (await request.json()) as { into: number; app: string }
    faceMock.calls.push(`merge ${params.id} into ${b.into} by ${b.app}`)
    faceMock.suggestions = []
    return HttpResponse.json(faceMock.people.find(p => p.id === b.into))
  }),
  http.get('/api/identities/:id/reference-packs', ({ params }) => {
    return HttpResponse.json({ items: faceMock.packs[Number(params.id)] ?? [] })
  }),
  http.post('/api/identities/:id/reference-packs', async ({ params, request }) => {
    const id = Number(params.id)
    const b = (await request.json()) as { target_age: number; gender?: string | null; poses?: ReferencePose[] }
    const poses: ReferencePose[] = b.poses ?? ['front', 'left_30', 'right_30', 'left_45', 'right_45']
    const pack: ReferencePack = {
      id: `pack_${String((faceMock.packs[id]?.length ?? 0) + 1).padStart(12, '0')}`,
      identity_id: id,
      target_age: b.target_age,
      gender: b.gender ?? null,
      pinned: false,
      evidence_class: 'synthesised',
      model: 'instantid-sdxl',
      created_at: 1_764_600_000,
      conditioning_refs: [{ face_id: 11, age_years: 34 }],
      slots: poses.map((pose, idx) => ({
        pose,
        target_yaw: pose === 'front' ? 0 : pose.startsWith('left') ? -30 : 30,
        job_id: `job-${idx}`,
        status: 'done',
        detected_yaw: pose === 'front' ? 1.0 : pose.startsWith('left') ? -24.0 : 27.0,
        seconds: 26.5,
        seed: 42 + idx,
        error: null,
        portrait_url: `/api/identities/${id}/reference-packs/pack_000000000001/images/${pose}?variant=portrait`,
        crop_url: `/api/identities/${id}/reference-packs/pack_000000000001/images/${pose}?variant=crop`,
      })),
    }
    faceMock.packs[id] = [pack, ...(faceMock.packs[id] ?? [])]
    faceMock.calls.push(`generate-pack ${id} age=${b.target_age} poses=${poses.join(',')}`)
    return HttpResponse.json(pack, { status: 201 })
  }),
  http.patch('/api/identities/:id/reference-packs/:packId', async ({ params, request }) => {
    const id = Number(params.id)
    const b = (await request.json()) as { pinned?: boolean }
    faceMock.packs[id] = (faceMock.packs[id] ?? []).map(p => (p.id === params.packId ? { ...p, pinned: b.pinned ?? p.pinned } : p))
    faceMock.calls.push(`pin-pack ${id} ${params.packId} ${b.pinned}`)
    return HttpResponse.json((faceMock.packs[id] ?? []).find(p => p.id === params.packId))
  }),
  http.post('/api/identities/:id/reference-packs/:packId/regenerate', async ({ params, request }) => {
    const id = Number(params.id)
    const b = (await request.json()) as { pose: ReferencePose }
    faceMock.calls.push(`regen-pack ${id} ${params.packId} ${b.pose}`)
    return HttpResponse.json((faceMock.packs[id] ?? []).find(p => p.id === params.packId))
  }),
  http.delete('/api/identities/:id/reference-packs/:packId', ({ params }) => {
    const id = Number(params.id)
    faceMock.packs[id] = (faceMock.packs[id] ?? []).filter(p => p.id !== params.packId)
    faceMock.calls.push(`delete-pack ${id} ${params.packId}`)
    return HttpResponse.json({ deleted: true })
  }),
  http.post('/api/faces/assign', async ({ request }) => {
    const f = failing('assign'); if (f) return f
    const b = (await request.json()) as { face_ids: number[]; identity_id: number | null; status: string; app: string }
    faceMock.calls.push(`assign ${b.face_ids.join(',')} to ${b.identity_id} ${b.status} by ${b.app}`)
    for (const k of Object.keys(faceMock.faces)) faceMock.faces[Number(k)] = faceMock.faces[Number(k)].filter(x => !(b.status === 'rejected' && b.face_ids.includes(x.id)))
    for (const k of Object.keys(faceMock.suggested)) faceMock.suggested[Number(k)] = faceMock.suggested[Number(k)].filter(x => !b.face_ids.includes(x.id))
    faceMock.people = faceMock.people.map(p => ({ ...p, suggested: (faceMock.suggested[p.id] ?? []).length || (p.id in faceMock.suggested ? 0 : p.suggested) }))
    faceMock.groups = faceMock.groups.map(g => ({ faces: g.faces.filter(x => !b.face_ids.includes(x)), size: g.faces.filter(x => !b.face_ids.includes(x)).length })).filter(g => g.size > 0)
    faceMock.searchHits = faceMock.searchHits.map(h =>
      b.face_ids.includes(h.face.id)
        ? { ...h, face: { ...h.face, identity_id: b.identity_id, status: b.status as Face['status'] } }
        : h,
    )
    return HttpResponse.json({ batch: 9 })
  }),
  http.post('/api/faces/search', async ({ request }) => {
    const f = failing('search'); if (f) return f
    const b = (await request.json()) as { app: string; face_id: number; k?: number; tags?: string[] }
    const k = b.k ?? 20
    faceMock.calls.push(`search face=${b.face_id} k=${k}${b.tags ? ` tags=${b.tags.join(',')}` : ''}`)
    const hits = faceMock.searchHits.filter(h => h.face.id !== b.face_id).slice(0, k)
    return HttpResponse.json({ model: 'buffalo_l', hits })
  }),
  http.post('/api/faces/suggest', async ({ request }) => {
    const f = failing('suggest'); if (f) return f
    const b = (await request.json()) as { identity_id?: number; tags?: string[] }
    faceMock.calls.push(`suggest${b.identity_id !== undefined ? ` person=${b.identity_id}` : ' all'}${b.tags ? ` tags=${b.tags.join(',')}` : ''}`)
    const count = b.identity_id === 2 ? 0 : 2
    return HttpResponse.json({ model: 'buffalo_l', dry_run: false, identity_id: b.identity_id ?? null, hint_suggested: 0, embed_suggested: count, suggested: count, by_person: count ? [{ identity_id: b.identity_id ?? 1, suggested: count }] : [], batch: count ? 12 : null })
  }),
  http.post('/api/faces/ages', async ({ request }) => {
    const b = (await request.json()) as { app: string; items: { face_id: number; age_years: number | null; source?: 'human' | 'model' }[] }
    faceMock.calls.push(`ages ${b.items.map(it => `${it.face_id}=${it.age_years}`).join(',')} by ${b.app}`)
    for (const it of b.items) {
      for (const k of Object.keys(faceMock.faces)) {
        faceMock.faces[Number(k)] = faceMock.faces[Number(k)].map(f =>
          f.id === it.face_id ? { ...f, age_years: it.age_years, age_source: it.source ?? 'human', effective_age_years: it.age_years } : f,
        )
      }
    }
    return HttpResponse.json({ saved: b.items.length })
  }),
  http.post('/api/faces/estimate-ages', async ({ request }) => {
    const b = (await request.json()) as { app: string; identity_id?: number; face_ids?: number[] }
    const tag = b.face_ids ? `faces ${b.face_ids.join(',')}` : `person ${b.identity_id}`
    faceMock.calls.push(`estimate-ages ${tag} by ${b.app}`)
    let saved = 0
    for (const k of Object.keys(faceMock.faces)) {
      if (b.identity_id !== undefined && Number(k) !== b.identity_id) continue
      faceMock.faces[Number(k)] = faceMock.faces[Number(k)].map(f => {
        const hit = b.face_ids ? b.face_ids.includes(f.id) : f.age_band == null
        if (!hit) return f
        saved += 1
        return { ...f, age_years: 28, age_source: 'model', age_model: 'mivolo-v2', effective_age_years: 28, age_band: '20-39' }
      })
    }
    return HttpResponse.json({ model: 'mivolo-v2', pending: saved, saved, skipped: 0, dry_run: false })
  }),
  http.post('/api/faces/cluster', async ({ request }) => {
    const b = (await request.json()) as { app: string; suggested?: boolean; tags?: string[] }
    faceMock.calls.push(`cluster by ${b.app}${b.suggested === false ? ' without suggested' : ''}${b.tags ? ` from ${b.tags.join(',')}` : ''}`)
    return HttpResponse.json({ model: 'buffalo_l', clusters: b.tags ? faceMock.groups.slice(1) : faceMock.groups })
  }),
  http.get('/api/faces/tags', () => HttpResponse.json({ items: faceMock.tags })),
  http.put('/api/faces/tags/:tag', async ({ params, request }) => {
    const f = failing('tag'); if (f) return f
    const b = (await request.json()) as { opt_in: boolean; share_named?: boolean }
    faceMock.calls.push(`tag ${params.tag} ${b.opt_in}${b.share_named === undefined ? '' : ` share ${b.share_named}`}`)
    faceMock.tags = faceMock.tags.map(t => (t.tag === params.tag ? { ...t, opt_in: b.opt_in, share_named: b.share_named ?? t.share_named } : t))
    return HttpResponse.json({ tag: params.tag, opt_in: b.opt_in, share_named: b.share_named ?? false })
  }),
  http.put('/api/faces/images/:id/rotation', async ({ params, request }) => {
    const b = (await request.json()) as { turns: number }
    faceMock.calls.push(`turn ${params.id} ${b.turns}`)
    const i = faceMock.images[Number(params.id)]
    if (!i) return notFound('picture')
    i.rotation = b.turns
    return HttpResponse.json(i)
  }),
  http.get('/api/faces/images/:id', ({ params }) => { const i = faceMock.images[Number(params.id)]; return i ? HttpResponse.json(i) : notFound('picture') }),
  http.get('/api/faces/:id', ({ params }) => {
    const id = Number(params.id)
    const f =
      Object.values(faceMock.faces).flat().find(x => x.id === id) ??
      faceMock.searchHits.find(h => h.face.id === id)?.face ??
      Object.values(faceMock.images).flatMap(i => i.faces).find(x => x.id === id)
    return f ? HttpResponse.json(f) : notFound('face')
  }),
]
