// One question: "Are these all the same person, and where were they?" Every face confirmed as this person (and anyone merged into them), best
// detected first, as crops cut by the service; a face opened (Enter, a double click, or "Show in its photo") shows in its photo above the
// grid, zoomed on it, with who is beside it. Faces that are someone else are chosen and taken off in one decision, with Undo while it waits
// (useUndoable): the decision is recorded as "not this person", so the face does not come back to them in a group. Faces an app suggested
// (an app's labels turned into proposals by the service) wait below, a page at a time: confirmed as theirs, chosen or all at once, or
// "not this person"; each with Undo while it waits. Thousands are too many to look through, so they come in rounds: the most certain first,
// each scored afresh against the faces already confirmed (before three are, against the tightest group of the suggestions), every tile
// with its likeness; every face starts chosen, and what is left unticked can be said not to be them. The whole list stays a click away.
import { useState, type FormEvent } from 'react'
import { useParams } from 'react-router'
import { useQueryClient } from '@tanstack/react-query'
import { AsyncButton, BulkBar, Button, Checkbox, DataView, Disclosure, EmptyState, Field, Input, NativeSelect, NumberField, PageHeader, PartialDateField, SelectableGrid, Skeleton, Status, TableSkeleton, TextLink, Thumbnail, UndoBar, format, formatPartialDate, useAsyncAction, useLoad, useSearchParam, useSelection, useUndoable, type PartialDateValue } from 'strata-react'
import { dateFieldError, datedFields, facesApi, personName, readBirth, readDateSource, readDeath, type BestSet, type Doubtful, type Face, type Person, type ReferencePack, type ReferencePose, type Relation, type Relative } from '../faces'
import { FaceInPhoto } from './FaceInPhoto'
import { SourcePicker, useSource, withSource } from './SourcePicker'

const isId = (raw: string) => /^\d+$/.test(raw)

function Rename({ person }: { person: Person }) {
  const qc = useQueryClient()
  const [name, setName] = useState(person.name ?? '')
  const save = useAsyncAction(async () => { await facesApi.rename(person.id, name.trim()); await qc.invalidateQueries({ queryKey: ['faces'] }) }, { validate: () => ({ name: name.trim() ? undefined : 'A name cannot be empty.' }) })
  const onSubmit = (e: FormEvent) => { e.preventDefault(); save.run() }
  return (
    <form onSubmit={onSubmit} className="max-w-md">
      <Field label="Name" error={save.fieldErrors.name ?? save.error} action={<AsyncButton type="submit" phase={save.phase} error={save.error} labels={{ idle: 'Rename', pending: 'Renaming…', done: 'Renamed' }} />}>
        <Input value={name} onChange={e => { setName(e.target.value); save.clearFieldError('name') }} />
      </Field>
    </form>
  )
}

const RELATIONS: Relation[] = ['sibling', 'twin', 'parent', 'child']

function readRelatives(fields: Record<string, unknown>): Relative[] {
  if (!Array.isArray(fields.relatives)) return []
  return fields.relatives.filter((r): r is Relative =>
    typeof r === 'object' && r !== null && typeof (r as Relative).identity_id === 'number' && RELATIONS.includes((r as Relative).relation),
  )
}

function readAllowCompose(fields: Record<string, unknown>): boolean {
  const c = fields.consent
  if (typeof c === 'object' && c !== null && typeof (c as { allow_compose?: unknown }).allow_compose === 'boolean') {
    return (c as { allow_compose: boolean }).allow_compose
  }
  return true
}

function Profile({ person, people }: { person: Person; people: Person[] }) {
  const qc = useQueryClient()
  const initialBirth = readBirth(person.fields)
  const initialBirthSource = readDateSource(person.fields, 'birth')
  const initialDeath = readDeath(person.fields)
  const initialDeathSource = readDateSource(person.fields, 'death')
  const [birth, setBirth] = useState<PartialDateValue>(() => initialBirth)
  const [death, setDeath] = useState<PartialDateValue>(() => initialDeath)
  const [relatives, setRelatives] = useState<Relative[]>(() => readRelatives(person.fields))
  const [allowCompose, setAllowCompose] = useState<boolean>(() => readAllowCompose(person.fields))
  const [relId, setRelId] = useState<string>('')
  const [relKind, setRelKind] = useState<Relation>('sibling')
  const others = people.filter(o => o.id !== person.id)
  const names = new Map(people.map(o => [o.id, o]))
  const save = useAsyncAction(async () => {
    await facesApi.updateFields(person.id, {
      ...datedFields('birth', birth, initialBirth, initialBirthSource),
      ...datedFields('death', death, initialDeath, initialDeathSource),
      relatives,
      consent: { allow_compose: allowCompose },
    })
    await qc.invalidateQueries({ queryKey: ['faces'] })
  })
  const addRelative = () => {
    const id = Number(relId)
    if (!id || relatives.some(r => r.identity_id === id && r.relation === relKind)) return
    setRelatives([...relatives, { identity_id: id, relation: relKind }])
    setRelId('')
  }
  const summary = [
    birth ? `Born ${formatPartialDate(birth)}` : null,
    death ? `Died ${formatPartialDate(death)}` : null,
    relatives.length ? format.count(relatives.length, 'relative') : null,
    !allowCompose ? 'reference use off' : null,
  ].filter(Boolean).join(' · ')
  return (
    <Disclosure summary={summary ? `Details (${summary})` : 'Details (birth & death dates, relatives, consent)'}>
      <form onSubmit={e => { e.preventDefault(); save.run() }} className="grid max-w-lg gap-4 pt-2">
        <Field label="Birth date" hint="Year, month or exact day; tick Approximate if uncertain." error={dateFieldError(save.error, 'birth')}>
          <PartialDateField value={birth} onChange={setBirth} circaLabel="Approximate birth date" />
        </Field>
        <Field label="Death date" hint="Optional. Year, month or exact day; tick Approximate if uncertain." error={dateFieldError(save.error, 'death')}>
          <PartialDateField value={death} onChange={setDeath} circaLabel="Approximate death date" />
        </Field>
        <div className="grid gap-2">
          <span className="type-label text-foreground">Relatives</span>
          {relatives.length > 0 && (
            <ul className="grid gap-1">
              {relatives.map(r => (
                <li key={`${r.identity_id}-${r.relation}`} className="flex items-center justify-between gap-2 type-body-sm">
                  <span>{`${personName(names.get(r.identity_id), r.identity_id)} (${r.relation})`}</span>
                  <Button type="button" size="sm" variant="ghost" onPress={() => setRelatives(relatives.filter(x => !(x.identity_id === r.identity_id && x.relation === r.relation)))}>Remove</Button>
                </li>
              ))}
            </ul>
          )}
          <div className="flex flex-wrap items-center gap-2">
            <NativeSelect aria-label="Relative person" value={relId} onChange={e => setRelId(e.target.value)} className="min-w-40 flex-1">
              <option value="">Choose a person…</option>
              {others.map(o => <option key={o.id} value={String(o.id)}>{personName(o)}</option>)}
            </NativeSelect>
            <NativeSelect aria-label="Relationship" value={relKind} onChange={e => setRelKind(e.target.value as Relation)}>
              {RELATIONS.map(rel => <option key={rel} value={rel}>{rel}</option>)}
            </NativeSelect>
            <Button type="button" size="sm" disabled={!relId} onPress={addRelative}>Add relative</Button>
          </div>
        </div>
        <Checkbox label="Allow using confirmed faces as enhancement references" checked={allowCompose} onCheckedChange={setAllowCompose} />
        <div>
          <AsyncButton type="submit" phase={save.phase} error={save.error} labels={{ idle: 'Save details', pending: 'Saving…', done: 'Saved' }} />
        </div>
      </form>
    </Disclosure>
  )
}

type Open = { open: string; setOpen: (v: string | null) => void }

function InPhoto({ open, setOpen, names, people, source }: Open & { names: Map<number, Person>; people: Person[]; source: string }) {
  return (
    <section aria-labelledby="in-photo" className="grid gap-3">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <h2 id="in-photo" className="type-heading">In its photo</h2>
        <div className="flex flex-wrap items-center gap-3">
          <TextLink to={withSource(`/faces/faces/${open}`, source)}>Open face page</TextLink>
          <Button variant="ghost" size="sm" onPress={() => setOpen(null)}>Close the photo</Button>
        </div>
      </div>
      <FaceInPhoto faceId={Number(open)} names={names} people={people} source={source} />
    </section>
  )
}

const AGE_BAND_ORDER = ['0-5', '6-12', '13-19', '20-39', '40-59', '60+', 'Undated'] as const
type GroupBy = 'best' | 'age' | 'decade'

function faceDetail(f: Face): string {
  if (f.age_source === 'human' && f.age_years != null) return `Age ${Math.round(f.age_years)} ✓`
  if (f.implied_age_years != null) return `Age ${Math.round(f.implied_age_years)}`
  if (f.age_source === 'model' && f.age_years != null) return `~Age ${Math.round(f.age_years)}`
  if (f.taken_at != null) return String(new Date(f.taken_at * 1000).getUTCFullYear())
  return ''
}

function decadeOf(f: Face): string {
  if (f.taken_at == null) return 'Undated'
  const y = new Date(f.taken_at * 1000).getUTCFullYear()
  return `${Math.floor(y / 10) * 10}s`
}

function groupFaces(faces: Face[], by: GroupBy): { key: string; label: string; rows: Face[] }[] {
  if (by === 'best') return [{ key: 'all', label: '', rows: faces }]
  const buckets = new Map<string, Face[]>()
  for (const f of faces) {
    const k = by === 'age' ? (f.age_band ?? 'Undated') : decadeOf(f)
    const list = buckets.get(k)
    if (list) list.push(f)
    else buckets.set(k, [f])
  }
  const keys = [...buckets.keys()].sort((a, b) => {
    if (by === 'age') return AGE_BAND_ORDER.indexOf(a as typeof AGE_BAND_ORDER[number]) - AGE_BAND_ORDER.indexOf(b as typeof AGE_BAND_ORDER[number])
    if (a === 'Undated') return 1
    if (b === 'Undated') return -1
    return a.localeCompare(b)
  })
  return keys.map(k => ({
    key: k,
    label: by === 'age' && k !== 'Undated' ? `Ages ${k}` : k,
    rows: buckets.get(k) ?? [],
  }))
}

function Faces({ person, faces, open, setOpen }: Open & { person: Person; faces: Face[] }) {
  const qc = useQueryClient()
  const who = personName(person)
  const undoable = useUndoable()
  const [groupBy, setGroupBy] = useState<GroupBy>('best')
  const [confirmAge, setConfirmAge] = useState('')
  const parsedAge = confirmAge.trim() === '' ? null : Number(confirmAge)
  const validAge = parsedAge !== null && Number.isFinite(parsedAge) && parsedAge >= 0 && parsedAge <= 120
  const shown = faces.filter(f => !undoable.isRemoved(String(f.id)))
  const undatedCount = shown.filter(f => f.age_band == null).length
  const selection = useSelection(shown, f => String(f.id))
  const guessUndated = useAsyncAction(async () => {
    await facesApi.estimateAges({ identity_id: person.id, limit: 200 })
    await qc.invalidateQueries({ queryKey: ['faces'] })
  })
  const guessSelected = useAsyncAction(async () => {
    const ids = selection.selectedRows.map(f => f.id)
    if (!ids.length) return
    await facesApi.estimateAges({ face_ids: ids, include_dated: true, force: true })
    selection.clear()
    await qc.invalidateQueries({ queryKey: ['faces'] })
  })
  const saveAge = useAsyncAction(async () => {
    if (!validAge || parsedAge === null) return
    const ids = selection.selectedRows.map(f => f.id)
    if (!ids.length) return
    await facesApi.setAges(ids.map(face_id => ({ face_id, age_years: parsedAge, source: 'human' })))
    selection.clear()
    setConfirmAge('')
    await qc.invalidateQueries({ queryKey: ['faces'] })
  })
  const takeOff = () => {
    const ids = selection.selectedRows.map(f => f.id)
    const n = format.count(ids.length, 'face')
    selection.clear()
    if (ids.includes(Number(open))) setOpen(null)
    undoable.schedule({
      id: `not-${ids.join('-')}`, ids: ids.map(String), message: `Took ${n} off ${who}.`, failure: `${n} are back with ${who}: the change did not go through.`,
      commit: async () => { await facesApi.assign(ids, person.id, 'rejected'); await qc.invalidateQueries({ queryKey: ['faces'] }) },
    })
  }
  const groups = groupFaces(shown, groupBy)
  return (
    <div className="grid gap-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <Field label="Group faces by" className="max-w-xs">
          <NativeSelect value={groupBy} onChange={e => setGroupBy(e.target.value as GroupBy)}>
            <option value="best">Best detected</option>
            <option value="age">Age band</option>
            <option value="decade">Decade</option>
          </NativeSelect>
        </Field>
        {undatedCount > 0 && (
          <AsyncButton
            variant="ghost"
            phase={guessUndated.phase}
            error={guessUndated.error}
            onPress={() => guessUndated.run()}
            labels={{ idle: `Guess ages (${format.integer(undatedCount)})`, pending: 'Guessing ages…', done: 'Ages guessed' }}
          />
        )}
      </div>
      <BulkBar count={selection.count} noun="face" onClear={selection.clear}>
        {selection.count === 1 && <Button onPress={() => setOpen(String(selection.selectedRows[0].id))}>Show in its photo</Button>}
        <AsyncButton
          variant="ghost"
          phase={guessSelected.phase}
          error={guessSelected.error}
          onPress={() => guessSelected.run()}
          labels={{ idle: 'Guess age', pending: 'Guessing…', done: 'Guessed' }}
        />
        <div className="flex flex-wrap items-end gap-2">
          <Field label="Confirm age" className="w-28">
            <Input
              type="number"
              min={0}
              max={120}
              step={1}
              placeholder="yrs"
              value={confirmAge}
              onChange={e => setConfirmAge(e.target.value)}
            />
          </Field>
          <AsyncButton
            variant="ghost"
            disabled={!validAge}
            phase={saveAge.phase}
            error={saveAge.error}
            onPress={() => saveAge.run()}
            labels={{ idle: 'Set age', pending: 'Saving…', done: 'Saved' }}
          />
        </div>
        <Button variant="default" onPress={takeOff}>{`Not ${who} (${format.integer(selection.count)})`}</Button>
      </BulkBar>
      {groups.map(g => (
        <section key={g.key} aria-label={g.label || `Faces of ${who}`} className="grid gap-3">
          {g.label && <h3 className="type-heading">{`${g.label} (${format.integer(g.rows.length)})`}</h3>}
          <SelectableGrid
            label={g.label ? `${g.label} — ${who}` : `Faces of ${who}`}
            rows={g.rows}
            rowKey={f => String(f.id)}
            selection={{ ...selection, rowLabel: f => `Face ${f.id}` }}
            selectionBehavior="replace"
            renderImage={f => <Thumbnail src={facesApi.cropUrl(f.id)} alt="" missing="No picture" className="size-full" />}
            detail={f => faceDetail(f) || undefined}
            onAction={f => setOpen(String(f.id))}
            tileSize="sm"
          />
        </section>
      ))}
      <UndoBar undoable={undoable} />
    </div>
  )
}

const ROUND = 48
// Above this many confirmed faces the person's own faces are a sure model, so every suggestion above a chosen likeness is shown at once
// rather than in rounds. Over all suggestions, the name's main Immich cluster agreed 99.8 % at 65-70 % alike and 100 % from 70 % up.
const BULK_ABOVE = 40 // the owner's choice (2026-11-27): more than 40 confirmed
const DEFAULT_MIN = 70
const isPct = (raw: string) => /^\d{2}$/.test(raw) && Number(raw) >= 50 && Number(raw) <= 99
const likeness = (d: number) => `${format.share(Math.max(0, 1 - d))} alike`

function Round({ person, open, setOpen, source }: Open & { person: Person; source: string }) {
  const qc = useQueryClient()
  const who = personName(person)
  const bulk = person.faces > BULK_ABOVE
  const [minRaw, setMin] = useSearchParam<string>('min', { default: String(DEFAULT_MIN), parse: isPct })
  const min = Number(minRaw)
  const load = useLoad({ queryKey: ['faces', 'review', person.id, bulk ? min : 0, source], queryFn: () => (bulk ? facesApi.review(person.id, 10000, min / 100, source) : facesApi.review(person.id, ROUND, undefined, source)), placeholderData: prev => prev }) // the faces on show stay (and stay chosen) while another likeness loads
  const undoable = useUndoable()
  const rows = load.status === 'ready' ? load.data.items.filter(f => !undoable.isRemoved(String(f.id))) : []
  const selection = useSelection(rows, f => String(f.id), () => true)
  const yes = selection.selectedRows.map(f => f.id)
  const no = rows.filter(f => !selection.selected.has(String(f.id))).map(f => f.id)
  const decide = (rest: boolean) => {
    const ids = rest ? [...yes, ...no] : yes
    const n = format.count(yes.length, 'face')
    if (ids.includes(Number(open))) setOpen(null)
    undoable.schedule({
      id: `round-${ids.join('-')}`, ids: ids.map(String),
      message: rest && no.length ? `Confirmed ${n} as ${who}, and ${format.count(no.length, 'face')} as not them.` : `Confirmed ${n} as ${who}.`,
      failure: `That round is back: confirming it as ${who} did not go through.`,
      commit: async () => {
        if (yes.length) await facesApi.assign(yes, person.id, 'confirmed')
        if (rest && no.length) await facesApi.assign(no, person.id, 'rejected')
        await qc.invalidateQueries({ queryKey: ['faces'] })
      },
    })
  }
  const r = load.status === 'ready' ? load.data : undefined
  const basis = r?.basis === 'confirmed' ? `Scored against ${format.count(r.basis_faces, 'confirmed face')}.` : r?.basis === 'group' ? `Nothing confirmed yet: these are from the tightest group of ${format.count(r.basis_faces, 'suggestion')}, all photos an app says ${who} is in.` : ''
  return (
    <section aria-labelledby="round" className="grid gap-4">
      <h2 id="round" className="type-heading">{source ? `Is this ${who}? ${format.count(r?.suggested ?? 0, 'face')} suggested from ${source}` : `Is this ${who}? ${format.count(person.suggested, 'face')} suggested`}</h2>
      <SourcePicker />
      {r && <p className="type-body-sm max-w-prose text-muted-foreground">{`${basis} ${format.integer(r.near['0.3'] ?? 0)} are very close and ${format.integer(r.near['0.4'] ?? 0)} close. Untick any that are someone else.`}</p>}
      {bulk && (
        <div className="grid gap-2">
          <Field label="Show every suggestion at least this alike" className="max-w-xs">
            <NumberField value={min} min={50} max={99} step={1} unit="%" onChange={v => { if (v !== null) setMin(String(v)) }} />
          </Field>
          {r && (
            <ul className="flex flex-wrap gap-2" aria-label="Suggestions at each likeness">
              {Object.entries(r.counts).sort(([a], [b]) => Number(b) - Number(a)).map(([k, n]) => (
                <li key={k}><Button size="sm" variant={Math.round(Number(k) * 100) === min ? 'default' : 'ghost'} onPress={() => setMin(String(Math.round(Number(k) * 100)))}>{`${format.share(Number(k))}+: ${format.integer(n)}`}</Button></li>
              ))}
            </ul>
          )}
        </div>
      )}
      <DataView state={load} isEmpty={() => rows.length === 0} skeleton={<TableSkeleton rows={2} columns={6} />} empty={<EmptyState title={bulk && person.suggested > 0 ? `None at ${format.share(min / 100)} or more` : 'Nothing left to confirm'}>{bulk && person.suggested > 0 ? 'Lower the likeness to see more.' : `Every face suggested for ${who} has been decided.`}</EmptyState>}>
        {() => (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="default" disabled={yes.length === 0} onPress={() => decide(false)}>{bulk ? `Confirm all ${format.integer(yes.length)} at ${format.share(min / 100)}+` : `Confirm ${format.integer(yes.length)}`}</Button>
              {no.length > 0 && <Button onPress={() => decide(true)}>{`Confirm ${format.integer(yes.length)}, the other ${format.integer(no.length)} are not ${who}`}</Button>}
              {selection.count === 1 && <Button variant="ghost" onPress={() => setOpen(String(yes[0]))}>Show in its photo</Button>}
            </div>
            <SelectableGrid
              label={`Is this ${who}?`} rows={rows} rowKey={f => String(f.id)} selection={{ ...selection, rowLabel: f => `Face ${f.id}, ${likeness(f.distance)}` }}
              renderImage={f => <Thumbnail src={facesApi.cropUrl(f.id)} alt="" missing="No picture" className="size-full" />}
              detail={f => likeness(f.distance)} onAction={f => setOpen(String(f.id))} tileSize="sm"
            />
          </>
        )}
      </DataView>
      <UndoBar undoable={undoable} />
    </section>
  )
}

const CHECK_LIMIT = 48

/** The people confirmed in the same pictures as this person, most shared first, each linking to their page. */
function Together({ person, source }: { person: Person; source: string }) {
  const load = useLoad({ queryKey: ['faces', 'together', person.id], queryFn: () => facesApi.together(person.id) })
  return (
    <DataView state={load} isEmpty={t => t.items.length === 0} skeleton={null} empty={null}>
      {t => (
        <div className="grid gap-2">
          <h2 className="type-heading">Often in pictures with</h2>
          <ul className="flex flex-wrap gap-x-4 gap-y-1">
            {t.items.map(i => (
              <li key={i.identity_id}>
                <TextLink to={withSource(`/faces/people/${i.identity_id}`, source)}>{i.name ?? `Person ${i.identity_id}`}</TextLink>
                <span className="type-body-sm text-muted-foreground">{` ${format.integer(i.pictures)} of ${format.integer(t.of)}`}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </DataView>
  )
}

/** The person's confirmed faces that look doubtful: far from the rest of their faces, or nearer someone else. A person says which are not them. */
function Check({ person, people, open, setOpen }: Open & { person: Person; people: Person[] }) {
  const qc = useQueryClient()
  const who = personName(person)
  const load = useLoad({ queryKey: ['faces', 'check', person.id], queryFn: () => facesApi.check(person.id, CHECK_LIMIT) })
  const undoable = useUndoable()
  const nameOf = (id: number) => personName(people.find(p => p.id === id), id)
  const shown = load.status === 'ready' ? load.data.items.filter(f => !undoable.isRemoved(String(f.id))) : []
  const selection = useSelection(shown, f => String(f.id))
  const ids = selection.selectedRows.map(f => f.id)
  const notThem = (list: number[]) => {
    const n = format.count(list.length, 'face')
    selection.clear()
    if (list.includes(Number(open))) setOpen(null)
    undoable.schedule({
      id: `check-${list.join('-')}`, ids: list.map(String), message: `Took ${n} off ${who}.`, failure: `${n} are still ${who}'s: the change did not go through.`,
      commit: async () => { await facesApi.assign(list, person.id, 'rejected'); await qc.invalidateQueries({ queryKey: ['faces'] }) },
    })
  }
  const detail = (f: Doubtful) => (f.margin !== null && f.margin > 0 && f.closer_to !== null ? `Looks like ${nameOf(f.closer_to)}` : `Far from ${who}'s other faces`)
  return (
    <section aria-labelledby="check" className="grid gap-4">
      <h2 id="check" className="type-heading">Check these</h2>
      <p className="type-body-sm max-w-prose text-muted-foreground">{`Confirmed faces that sit far from the rest of ${who}'s, or look more like someone else${load.status === 'ready' && load.data.doubtful > load.data.items.length ? ` (the ${format.integer(load.data.items.length)} most doubtful of ${format.integer(load.data.doubtful)})` : ''}. Choose any that are not ${who}.`}</p>
      <DataView state={load} isEmpty={d => shown.length === 0 || d.items.length === 0} skeleton={<TableSkeleton rows={2} columns={6} />} empty={<EmptyState title="Nothing looks doubtful">{`Every one of ${who}'s confirmed faces looks like the rest.`}</EmptyState>}>
        {() => (
          <>
            <BulkBar count={selection.count} noun="face" onClear={selection.clear}>
              {selection.count === 1 && <Button onPress={() => setOpen(String(ids[0]))}>Show in its photo</Button>}
              <Button variant="default" disabled={ids.length === 0} onPress={() => notThem(ids)}>{`Not ${who} (${format.integer(selection.count)})`}</Button>
            </BulkBar>
            <SelectableGrid
              label={`Doubtful faces of ${who}`} rows={shown} rowKey={f => String(f.id)} selection={{ ...selection, rowLabel: f => `Face ${f.id}, ${detail(f)}` }}
              renderImage={f => <Thumbnail src={facesApi.cropUrl(f.id)} alt="" missing="No picture" className="size-full" />}
              detail={detail} onAction={f => setOpen(String(f.id))} tileSize="sm"
            />
          </>
        )}
      </DataView>
      <UndoBar undoable={undoable} />
    </section>
  )
}

const utcDate = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeZone: 'UTC' }) // the range's dates are UTC
const when = (t: number) => utcDate.format(t * 1000)

/** The best N pictures of the person between two dates, spread over the range: for a montage of faces that line up. */
function BestPictures({ person, setOpen }: Pick<Open, 'setOpen'> & { person: Person }) {
  const who = personName(person)
  const [n, setN] = useState<number | null>(12)
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const [set, setSet] = useState<BestSet | null>(null)
  const pick = useAsyncAction(async () => { setSet(null); setSet(await facesApi.bestSet(person.id, n ?? 0, start.trim(), end.trim())) }, {
    validate: () => ({ n: n !== null && n >= 2 ? undefined : 'Give how many pictures, at least 2.' }),
  })
  const selection = useSelection(set?.items ?? [], f => String(f.face_id))
  const reasons = set && !Array.isArray(set.dropped) && set.dropped ? Object.entries(set.dropped.reasons).sort(([, a], [, b]) => b - a) : []
  return (
    <section aria-labelledby="best" className="grid gap-4">
      <h2 id="best" className="type-heading">Best pictures over time</h2>
      <p className="type-body-sm max-w-prose text-muted-foreground">{`The best pictures of ${who} between two dates (leave them out for everything there is), spread evenly over their ages: large, front-facing, with room around the face, alike in pose and light. Pictures whose date does not fit the face are left out.`}</p>
      <form className="flex flex-wrap items-start gap-3" onSubmit={e => { e.preventDefault(); pick.run() }}>
        <Field label="How many" error={pick.fieldErrors.n} className="w-28"><NumberField value={n} min={2} max={60} step={1} onChange={v => { setN(v); pick.clearFieldError('n') }} /></Field>
        <Field label="From" hint="Year, month or day; empty: the earliest" error={pick.fieldErrors.start} className="w-52"><Input value={start} onChange={e => { setStart(e.target.value); pick.clearFieldError('start') }} /></Field>
        <Field label="To" hint="Year, month or day; empty: the latest" error={pick.fieldErrors.end} className="w-52"><Input value={end} onChange={e => { setEnd(e.target.value); pick.clearFieldError('end') }} /></Field>
        <div className="pt-6"><AsyncButton type="submit" phase={pick.phase} error={pick.error} labels={{ idle: 'Pick', pending: 'Picking…', done: 'Picked' }} /></div>
      </form>
      {pick.error && <p role="alert" className="type-body-sm text-destructive">{pick.error}</p>}
      {set && !set.allowed && <EmptyState title={`${who} is not to be used in montages`}>Their consent setting does not allow composing pictures of them.</EmptyState>}
      {set && set.allowed && set.items.length === 0 && <EmptyState title="No pictures fit">{`Nothing usable between those dates (${format.count(set.pool, 'candidate day')}). Try a wider range.`}</EmptyState>}
      {set && set.items.length > 0 && (
        <div className="grid gap-3">
          <p className="type-body-sm text-muted-foreground">{`${format.count(set.items.length, 'picture')} from ${format.count(set.pool, 'candidate day')}${set.redated ? `, ${format.count(set.redated, 'picture')} dated by the age it shows` : ''}${reasons.length ? `; left out: ${reasons.map(([why, c]) => `${format.integer(c)} ${why}`).join(', ')}` : ''}.`}</p>
          <SelectableGrid
            label={`Best pictures of ${who}`} rows={set.items} rowKey={f => String(f.face_id)} selection={{ ...selection, rowLabel: f => `Face ${f.face_id}, ${when(f.taken_at)}` }}
            renderImage={f => <Thumbnail src={facesApi.cropUrl(f.face_id)} alt="" missing="No picture" className="size-full" />}
            detail={f => `${when(f.taken_at)}${f.dated_by === 'age' ? ' (by age)' : ''}${f.age != null ? `, age ${Math.round(f.age)}` : ''}`} onAction={f => setOpen(String(f.face_id))} selectionBehavior="replace" tileSize="sm"
          />
        </div>
      )}
    </section>
  )
}

const PAGE = 200

function Suggested({ person, open, setOpen }: Open & { person: Person }) {
  const qc = useQueryClient()
  const who = personName(person)
  const [page, setPage] = useState(0)
  const load = useLoad({ queryKey: ['faces', 'suggested-of', person.id, page], queryFn: () => facesApi.facesOf(person.id, PAGE, 'suggested', page * PAGE) })
  const undoable = useUndoable()
  const shown = load.status === 'ready' ? load.data.filter(f => !undoable.isRemoved(String(f.id))) : []
  const selection = useSelection(shown, f => String(f.id))
  const decide = (ids: number[], status: 'confirmed' | 'rejected') => {
    const n = format.count(ids.length, 'face')
    selection.clear()
    if (ids.includes(Number(open))) setOpen(null)
    undoable.schedule(status === 'confirmed'
      ? { id: `yes-${ids.join('-')}`, ids: ids.map(String), message: `Confirmed ${n} as ${who}.`, failure: `${n} are suggested again: confirming them as ${who} did not go through.`, commit: async () => { await facesApi.assign(ids, person.id, 'confirmed'); await qc.invalidateQueries({ queryKey: ['faces'] }) } }
      : { id: `no-${ids.join('-')}`, ids: ids.map(String), message: `Took ${n} off ${who}'s suggestions.`, failure: `${n} are suggested again: the change did not go through.`, commit: async () => { await facesApi.assign(ids, person.id, 'rejected'); await qc.invalidateQueries({ queryKey: ['faces'] }) } })
  }
  const all = useAsyncAction(async () => decide(await facesApi.allSuggested(person.id), 'confirmed'))
  const ids = selection.selectedRows.map(f => f.id)
  const pages = Math.max(1, Math.ceil(person.suggested / PAGE))
  return (
    <section aria-labelledby="suggested" className="grid gap-4">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <h2 id="suggested" className="type-heading">{`Every suggestion: ${format.count(person.suggested, 'face')}`}</h2>
        <AsyncButton phase={all.phase} error={all.error} onPress={() => all.run()} labels={{ idle: `Confirm all ${format.integer(person.suggested)}`, pending: 'Gathering…', done: 'Confirmed' }} />
      </div>
      <p className="type-body-sm max-w-prose text-muted-foreground">{`An app's labels say ${who} is in these photos, and these are the faces closest to theirs. Choose any that are someone else and say so, or confirm the ones that are ${who}.`}</p>
      <DataView state={load} isEmpty={() => shown.length === 0} skeleton={<TableSkeleton rows={2} columns={6} />} empty={<EmptyState title="Nothing left to confirm on this page">{page > 0 ? 'Go back a page, or come back once the list has refreshed.' : 'Every suggestion here has been decided.'}</EmptyState>}>
        {() => (
          <>
            <BulkBar count={selection.count} noun="face" onClear={selection.clear}>
              {selection.count === 1 && <Button onPress={() => setOpen(String(ids[0]))}>Show in its photo</Button>}
              <Button variant="default" onPress={() => decide(ids, 'confirmed')}>{`Confirm selected (${format.integer(selection.count)})`}</Button>
              <Button onPress={() => decide(ids, 'rejected')}>{`Not this person (${format.integer(selection.count)})`}</Button>
            </BulkBar>
            <SelectableGrid
              label={`Faces suggested for ${who}`} rows={shown} rowKey={f => String(f.id)} selection={{ ...selection, rowLabel: f => `Face ${f.id}` }}
              renderImage={f => <Thumbnail src={facesApi.cropUrl(f.id)} alt="" missing="No picture" className="size-full" />}
              onAction={f => setOpen(String(f.id))} tileSize="sm"
            />
          </>
        )}
      </DataView>
      {pages > 1 && (
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" disabled={page === 0} onPress={() => { selection.clear(); setPage(page - 1) }}>Previous page</Button>
          <span className="type-caption text-muted-foreground">{`Page ${format.integer(page + 1)} of ${format.integer(pages)}`}</span>
          <Button size="sm" disabled={page >= pages - 1} onPress={() => { selection.clear(); setPage(page + 1) }}>Next page</Button>
        </div>
      )}
      <UndoBar undoable={undoable} />
    </section>
  )
}

const POSE_OPTIONS: { key: ReferencePose; label: string }[] = [
  { key: 'front', label: 'Front (0°)' },
  { key: 'left_30', label: 'Left 30°' },
  { key: 'right_30', label: 'Right 30°' },
  { key: 'left_45', label: 'Left 45°' },
  { key: 'right_45', label: 'Right 45°' },
]

function ReferencePackCard({ personId, pack }: { personId: number; pack: ReferencePack }) {
  const qc = useQueryClient()
  const invalidate = () => qc.invalidateQueries({ queryKey: ['faces', 'reference-packs', personId] })
  const togglePin = useAsyncAction(async () => {
    await facesApi.setReferencePackPinned(personId, pack.id, !pack.pinned)
    await invalidate()
  })
  const remove = useAsyncAction(async () => {
    await facesApi.deleteReferencePack(personId, pack.id)
    await invalidate()
  })
  const [retrying, setRetrying] = useState<ReferencePose | null>(null)
  const retryPose = async (pose: ReferencePose) => {
    setRetrying(pose)
    try {
      await facesApi.regenerateReferencePackSlot(personId, pack.id, pose)
      await invalidate()
    } finally {
      setRetrying(null)
    }
  }
  const doneCount = pack.slots.filter(s => s.status === 'done').length
  const runningCount = pack.slots.filter(s => s.status === 'queued' || s.status === 'running').length
  const refAges = pack.conditioning_refs.map(r => r.age_years).filter((a): a is number => a !== null)
  const refSummary = refAges.length
    ? `${format.count(pack.conditioning_refs.length, 'ref')} (ages ${Math.round(Math.min(...refAges))}–${Math.round(Math.max(...refAges))})`
    : format.count(pack.conditioning_refs.length, 'ref')

  return (
    <div className="grid gap-3 rounded-card border border-border bg-card p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="type-heading">{`Age ${pack.target_age}`}</span>
          <Status tone={pack.pinned ? 'success' : runningCount > 0 ? 'info' : 'neutral'}>
            {pack.pinned ? 'Approved for video' : runningCount > 0 ? `Generating (${doneCount}/${pack.slots.length})` : 'Synthesised'}
          </Status>
          <span className="type-body-sm text-muted-foreground">{refSummary}</span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <AsyncButton
            size="sm"
            variant={pack.pinned ? 'outline' : 'default'}
            phase={togglePin.phase}
            error={togglePin.error}
            onPress={() => togglePin.run()}
            labels={{ idle: pack.pinned ? 'Unpin' : 'Approve for video', pending: 'Saving…', done: pack.pinned ? 'Unpinned' : 'Approved' }}
          />
          <AsyncButton
            size="sm"
            variant="ghost"
            phase={remove.phase}
            error={remove.error}
            onPress={() => remove.run()}
            labels={{ idle: 'Delete', pending: 'Deleting…', done: 'Deleted' }}
          />
        </div>
      </div>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-5">
        {pack.slots.map(slot => {
          const label = POSE_OPTIONS.find(o => o.key === slot.pose)?.label ?? slot.pose
          return (
            <div key={slot.pose} className="grid gap-1.5">
              {slot.status === 'done' && slot.portrait_url ? (
                <a href={facesApi.packImageUrl(slot.portrait_url)} target="_blank" rel="noreferrer" className="block overflow-hidden rounded-control border border-border bg-muted">
                  <img
                    src={`${facesApi.packImageUrl(slot.portrait_url)}&seed=${slot.seed ?? 0}`}
                    alt={`${label}, age ${pack.target_age}`}
                    className="aspect-square w-full object-cover"
                  />
                </a>
              ) : slot.status === 'queued' || slot.status === 'running' ? (
                <div className="relative aspect-square w-full overflow-hidden rounded-control border border-border bg-muted">
                  <Skeleton className="size-full" />
                  <span className="type-caption absolute inset-0 flex items-center justify-center text-muted-foreground">
                    {slot.status === 'running' ? 'Generating…' : 'Queued'}
                  </span>
                </div>
              ) : (
                <div className="flex aspect-square w-full items-center justify-center rounded-control border border-border bg-muted p-2 text-center">
                  <span className="type-caption text-destructive">{slot.error || 'Failed'}</span>
                </div>
              )}
              <div className="flex items-center justify-between gap-1">
                <div className="min-w-0">
                  <div className="type-label truncate">{label}</div>
                  {slot.detected_yaw !== null && (
                    <div className="type-caption tabular-nums text-muted-foreground">{`Yaw ${slot.detected_yaw >= 0 ? '+' : ''}${slot.detected_yaw.toFixed(1)}°`}</div>
                  )}
                </div>
                {(slot.status === 'done' || slot.status === 'failed') && (
                  <Button size="sm" variant="ghost" disabled={retrying === slot.pose} onPress={() => void retryPose(slot.pose)}>
                    {retrying === slot.pose ? 'Retrying…' : 'Retry'}
                  </Button>
                )}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function ReferencePacks({ person }: { person: Person }) {
  const qc = useQueryClient()
  const [targetAge, setTargetAge] = useState<number | null>(null)
  const [gender, setGender] = useState<string>('')
  const [poses, setPoses] = useState<ReferencePose[]>(() => POSE_OPTIONS.map(o => o.key))
  const load = useLoad({
    queryKey: ['faces', 'reference-packs', person.id],
    queryFn: () => facesApi.referencePacks(person.id),
    refetchInterval: query => {
      const items = query.state.data as ReferencePack[] | undefined
      return items?.some(p => p.slots.some(s => s.status === 'queued' || s.status === 'running')) ? 3000 : false
    },
  })
  const togglePose = (pose: ReferencePose, checked: boolean) => {
    setPoses(prev => (checked ? (prev.includes(pose) ? prev : [...prev, pose]) : prev.filter(p => p !== pose)))
  }
  const generate = useAsyncAction(
    async () => {
      await facesApi.generateReferencePack(person.id, {
        target_age: targetAge!,
        gender: gender || null,
        poses,
      })
      await qc.invalidateQueries({ queryKey: ['faces', 'reference-packs', person.id] })
    },
    {
      validate: () => ({
        targetAge: targetAge === null || Number.isNaN(targetAge) || targetAge < 1 || targetAge > 110 ? 'Enter an age between 1 and 110.' : undefined,
        poses: poses.length === 0 ? 'Choose at least one pose.' : undefined,
      }),
    },
  )
  const packs = load.status === 'ready' ? load.data : []
  return (
    <section aria-labelledby="ref-packs-heading" className="grid gap-4">
      <div className="grid gap-1">
        <h2 id="ref-packs-heading" className="type-heading">Target-age reference portraits</h2>
        <p className="type-body-sm max-w-prose text-muted-foreground">
          Generate clean multi-angle studio references at a target age (InstantID SDXL) for video enhancement. Kept apart from real archive photos and marked synthesised.
        </p>
      </div>
      <form
        onSubmit={e => {
          e.preventDefault()
          generate.run()
        }}
        className="grid gap-3 rounded-card border border-border bg-card p-4"
      >
        <div className="flex flex-wrap items-end gap-3">
          <Field label="Target age (years)" error={generate.fieldErrors.targetAge} className="w-40">
            <NumberField value={targetAge} onChange={v => { setTargetAge(v); generate.clearFieldError('targetAge') }} min={1} max={110} step={1} />
          </Field>
          <Field label="Subject" className="w-36">
            <NativeSelect aria-label="Subject" value={gender} onChange={e => setGender(e.target.value)}>
              <option value="">Auto</option>
              <option value="person">Person</option>
              <option value="man">Man</option>
              <option value="woman">Woman</option>
              <option value="boy">Boy</option>
              <option value="girl">Girl</option>
              <option value="child">Child</option>
            </NativeSelect>
          </Field>
          <AsyncButton
            type="submit"
            phase={generate.phase}
            error={generate.error}
            disabled={person.faces === 0}
            labels={{ idle: 'Generate references', pending: 'Queueing…', done: 'Queued' }}
          />
        </div>
        <div className="flex flex-wrap items-center gap-4">
          {POSE_OPTIONS.map(opt => (
            <Checkbox
              key={opt.key}
              label={opt.label}
              checked={poses.includes(opt.key)}
              onCheckedChange={checked => { togglePose(opt.key, checked); generate.clearFieldError('poses') }}
            />
          ))}
        </div>
        {generate.fieldErrors.poses && <p className="type-caption text-destructive">{generate.fieldErrors.poses}</p>}
      </form>
      {packs.length > 0 && (
        <div className="grid gap-4">
          {packs.map(pack => (
            <ReferencePackCard key={pack.id} personId={person.id} pack={pack} />
          ))}
        </div>
      )}
    </section>
  )
}

export default function PersonPage() {
  const id = Number(useParams().id)
  const qc = useQueryClient()
  const [open, setOpen] = useSearchParam<string>('face', { default: '', parse: isId })
  const person = useLoad({ queryKey: ['faces', 'person', id], queryFn: () => facesApi.person(id) })
  const [source] = useSource()
  const [browse, setBrowse] = useState(false)
  const [check, setCheck] = useState(false)
  const [all, setAll] = useState(false) // the best 500 at first; the service gives up to 5000
  const [suggestNote, setSuggestNote] = useState<string | null>(null)
  const refreshSuggest = useAsyncAction(async () => {
    const res = await facesApi.suggest(id, source)
    setSuggestNote(res.suggested > 0 ? `Added ${format.count(res.suggested, 'suggestion')}.` : 'Suggestions are up to date.')
    await qc.invalidateQueries({ queryKey: ['faces'] })
  })
  const faces = useLoad({ queryKey: ['faces', 'faces-of', id, all], queryFn: () => facesApi.facesOf(id, all ? 5000 : 500) })
  const people = useLoad({ queryKey: ['faces', 'people', ''], queryFn: () => facesApi.people() })
  const names = new Map((people.status === 'ready' ? people.data : []).map(p => [p.id, p]))
  const p = person.status === 'ready' ? person.data : undefined
  const apps = p ? Object.keys(p.apps).sort() : []
  return (
    <div className="grid gap-8">
      <PageHeader
        title={p ? personName(p) : 'Person'}
        scope={<TextLink to={withSource('/faces', source)}>Every person</TextLink>}
        finding={p ? { text: `${format.count(p.faces, 'face')} confirmed${p.suggested ? `, ${format.integer(p.suggested)} suggested` : ''}${apps.length ? `, named in ${apps.join(', ')}` : ''}.` } : undefined}
        actions={p && p.faces > 0 ? (
          <AsyncButton
            variant="outline"
            phase={refreshSuggest.phase}
            error={refreshSuggest.error}
            onPress={() => refreshSuggest.run()}
            labels={{ idle: 'Refresh suggestions', pending: 'Refreshing…', done: 'Refreshed' }}
          />
        ) : undefined}
      />
      {suggestNote && <p className="type-body-sm text-muted-foreground">{suggestNote}</p>}
      {open && <InPhoto open={open} setOpen={setOpen} names={names} people={people.status === 'ready' ? people.data : []} source={source} />}
      <DataView state={person} isEmpty={() => false} skeleton={<TableSkeleton rows={1} columns={2} />} empty={<EmptyState title="No such person" />}>
        {pp => (
          <div className="grid gap-4">
            <Rename key={pp.id} person={pp} />
            <Profile key={`profile-${pp.id}-${JSON.stringify(pp.fields)}`} person={pp} people={people.status === 'ready' ? people.data : []} />
            <ReferencePacks key={`packs-${pp.id}`} person={pp} />
          </div>
        )}
      </DataView>
      <DataView state={faces} isEmpty={f => f.length === 0} skeleton={<TableSkeleton rows={3} columns={6} />} empty={<EmptyState title="No faces confirmed yet">{p?.suggested ? 'Confirm the suggested faces below.' : <>Name a group of faces on <TextLink to="/faces?tab=groups">Unnamed groups</TextLink>.</>}</EmptyState>}>
        {f => (p ? (
          <div className="grid gap-4">
            {f.length < p.faces && (
              <p className="type-body-sm text-muted-foreground">
                {`Showing the best ${format.integer(f.length)} of ${format.count(p.faces, 'face')}. `}
                {!all && <Button variant="ghost" size="sm" onPress={() => setAll(true)}>Show them all</Button>}
              </p>
            )}
            <Faces person={p} faces={f} open={open} setOpen={setOpen} />
          </div>
        ) : null)}
      </DataView>
      {p && p.faces > 0 && <Together key={`together-${p.id}`} person={p} source={source} />}
      {p && p.faces >= 3 && <BestPictures key={`best-${p.id}`} person={p} setOpen={setOpen} />}
      {p && p.faces >= 3 && (check
        ? <Check key={`check-${p.id}`} person={p} people={people.status === 'ready' ? people.data : []} open={open} setOpen={setOpen} />
        : <div><Button variant="ghost" onPress={() => setCheck(true)}>Check for faces that are not them</Button></div>)}
      {p && p.suggested > 0 && <Round key={`${p.id}-${source}`} person={p} open={open} setOpen={setOpen} source={source} />}
      {p && p.suggested > 0 && (browse
        ? <Suggested key={`all-${p.id}`} person={p} open={open} setOpen={setOpen} />
        : <div><Button variant="ghost" onPress={() => setBrowse(true)}>{`Browse every suggestion (${format.integer(p.suggested)})`}</Button></div>)}
    </div>
  )
}
