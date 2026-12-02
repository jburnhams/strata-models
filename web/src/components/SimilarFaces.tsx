// Top-N matching faces for a single face photo, regardless of who (or not) they are tagged as.
// Selectable and paginated, with bulk reassignment to any existing or new person (or "not a face"),
// and direct navigation to any matching face's own photo page.
import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router'
import { useQueryClient } from '@tanstack/react-query'
import {
  AsyncButton,
  BulkBar,
  Button,
  DataView,
  EmptyState,
  Field,
  Input,
  NativeSelect,
  SelectableGrid,
  TableSkeleton,
  TextLink,
  Thumbnail,
  format,
  useAsyncAction,
  useLoad,
  useSelection,
} from 'strata-react'
import { facesApi, personName, type Face, type Person, type SearchHit } from '../faces'
import { withSource } from './SourcePicker'

const TOP_N_OPTIONS = [24, 48, 100, 200, 500] as const
const PAGE_SIZE_OPTIONS = [12, 24, 48] as const

export function faceTagLabel(f: Face, names: Map<number, Person>): string {
  if (f.status === 'confirmed' && f.identity_id !== null) return personName(names.get(f.identity_id), f.identity_id)
  if (f.status === 'suggested' && f.identity_id !== null) return `${personName(names.get(f.identity_id), f.identity_id)} (suggested)`
  if (f.status === 'rejected' && f.identity_id !== null) return `Not ${personName(names.get(f.identity_id), f.identity_id)}`
  if (f.status === 'rejected') return 'Not a face'
  return 'Untagged'
}

function SimilarGrid({
  hits,
  pageSize,
  page,
  setPage,
  people,
  names,
  source,
}: {
  hits: SearchHit[]
  pageSize: number
  page: number
  setPage: (p: number) => void
  people: Person[]
  names: Map<number, Person>
  source: string
}) {
  const qc = useQueryClient()
  const navigate = useNavigate()
  const totalPages = Math.max(1, Math.ceil(hits.length / pageSize))
  const currentPage = Math.min(page, totalPages)
  const start = (currentPage - 1) * pageSize
  const pageHits = hits.slice(start, start + pageSize)
  const selection = useSelection(pageHits, h => String(h.face.id))
  const [targetId, setTargetId] = useState('')
  const [newName, setNewName] = useState('')
  const sortedPeople = [...people].sort((a, b) => personName(a).localeCompare(personName(b)))
  const target = sortedPeople.find(p => String(p.id) === targetId)
  const selectedIds = selection.selectedRows.map(h => h.face.id)

  const assignTo = useAsyncAction(async () => {
    if (!target || !selectedIds.length) return
    await facesApi.assign(selectedIds, target.id, 'confirmed')
    selection.clear()
    await qc.invalidateQueries({ queryKey: ['faces'] })
  })

  const createAndAssign = useAsyncAction(
    async () => {
      const who = newName.trim()
      if (!who || !selectedIds.length) return
      const created = await facesApi.create(who)
      await facesApi.assign(selectedIds, created.id, 'confirmed')
      setNewName('')
      selection.clear()
      await qc.invalidateQueries({ queryKey: ['faces'] })
    },
    { validate: () => ({ name: newName.trim() ? undefined : 'Give the person a name.' }) },
  )

  const markNotFace = useAsyncAction(async () => {
    if (!selectedIds.length) return
    await facesApi.assign(selectedIds, null, 'rejected')
    selection.clear()
    await qc.invalidateQueries({ queryKey: ['faces'] })
  })

  const onCreateSubmit = (e: FormEvent) => {
    e.preventDefault()
    createAndAssign.run()
  }

  return (
    <div className="grid gap-4">
      <p className="type-body-sm text-muted-foreground">
        {`Showing ${format.integer(start + 1)}–${format.integer(start + pageHits.length)} of ${format.count(hits.length, 'matching face')}. Check faces to reassign them, or click a face's label or double-click to visit its photo page.`}
      </p>
      <BulkBar count={selection.count} noun="face" onClear={selection.clear}>
        {selection.count === 1 && (
          <Button variant="ghost" onPress={() => navigate(withSource(`/faces/faces/${selectedIds[0]}`, source))}>
            Open photo
          </Button>
        )}
        {sortedPeople.length > 0 && (
          <div className="flex flex-wrap items-end gap-2">
            <Field label="Assign to person">
              <NativeSelect aria-label="Assign to person" value={targetId} onChange={e => setTargetId(e.target.value)}>
                <option value="">Choose a person…</option>
                {sortedPeople.map(p => (
                  <option key={p.id} value={String(p.id)}>
                    {personName(p)}
                  </option>
                ))}
              </NativeSelect>
            </Field>
            <AsyncButton
              variant="default"
              disabled={!target}
              phase={assignTo.phase}
              error={assignTo.error}
              onPress={() => assignTo.run()}
              labels={{
                idle: target ? `Assign to ${personName(target)}` : 'Assign',
                pending: 'Assigning…',
                done: 'Assigned',
              }}
            />
          </div>
        )}
        <form onSubmit={onCreateSubmit} className="flex flex-wrap items-end gap-2">
          <Field
            label="Or a new person"
            error={createAndAssign.fieldErrors.name}
            action={
              <AsyncButton
                type="submit"
                variant="outline"
                phase={createAndAssign.phase}
                error={createAndAssign.error}
                labels={{ idle: 'Create & assign', pending: 'Creating…', done: 'Assigned' }}
              />
            }
          >
            <Input
              aria-label="New person name"
              value={newName}
              onChange={e => {
                setNewName(e.target.value)
                createAndAssign.clearFieldError('name')
              }}
            />
          </Field>
        </form>
        <AsyncButton
          variant="ghost"
          className="self-end"
          phase={markNotFace.phase}
          error={markNotFace.error}
          onPress={() => markNotFace.run()}
          labels={{ idle: 'Not a face', pending: 'Saving…', done: 'Saved' }}
        />
      </BulkBar>
      <SelectableGrid
        label="Matching faces"
        rows={pageHits}
        rowKey={h => String(h.face.id)}
        selection={{ ...selection, rowLabel: h => `Face ${h.face.id}` }}
        selectionBehavior="replace"
        renderImage={h => <Thumbnail src={facesApi.cropUrl(h.face.id)} alt="" missing="No picture" className="size-full" />}
        mark={h => `${Math.round(Math.max(0, 1 - h.distance) * 100)}%`}
        detail={h => (
          <span onClick={e => e.stopPropagation()}>
            <TextLink to={withSource(`/faces/faces/${h.face.id}`, source)}>{faceTagLabel(h.face, names)}</TextLink>
          </span>
        )}
        onAction={h => navigate(withSource(`/faces/faces/${h.face.id}`, source))}
        tileSize="sm"
      />
      {totalPages > 1 && (
        <nav aria-label="Matching faces pagination" className="flex flex-wrap items-center justify-between gap-3">
          <Button
            variant="outline"
            size="sm"
            disabled={currentPage <= 1}
            onPress={() => {
              selection.clear()
              setPage(currentPage - 1)
            }}
          >
            Previous
          </Button>
          <span className="type-body-sm text-muted-foreground">{`Page ${format.integer(currentPage)} of ${format.integer(totalPages)}`}</span>
          <Button
            variant="outline"
            size="sm"
            disabled={currentPage >= totalPages}
            onPress={() => {
              selection.clear()
              setPage(currentPage + 1)
            }}
          >
            Next
          </Button>
        </nav>
      )}
    </div>
  )
}

export function SimilarFaces({
  faceId,
  people,
  names,
  source = '',
}: {
  faceId: number
  people: Person[]
  names: Map<number, Person>
  source?: string
}) {
  const [topN, setTopN] = useState<number>(48)
  const [pageSize, setPageSize] = useState<number>(24)
  const [page, setPage] = useState<number>(1)
  const load = useLoad({
    queryKey: ['faces', 'similar', faceId, topN, source],
    queryFn: () => facesApi.search(faceId, topN, source),
  })

  return (
    <section aria-labelledby="matching-faces-heading" className="grid gap-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <h3 id="matching-faces-heading" className="type-heading">
          Matching faces
        </h3>
        <div className="flex flex-wrap items-end gap-3">
          <Field label="Top matches" className="w-28">
            <NativeSelect
              aria-label="Top matches"
              value={String(topN)}
              onChange={e => {
                setTopN(Number(e.target.value))
                setPage(1)
              }}
            >
              {TOP_N_OPTIONS.map(n => (
                <option key={n} value={String(n)}>
                  {`Top ${n}`}
                </option>
              ))}
            </NativeSelect>
          </Field>
          <Field label="Per page" className="w-28">
            <NativeSelect
              aria-label="Per page"
              value={String(pageSize)}
              onChange={e => {
                setPageSize(Number(e.target.value))
                setPage(1)
              }}
            >
              {PAGE_SIZE_OPTIONS.map(n => (
                <option key={n} value={String(n)}>
                  {`${n} / page`}
                </option>
              ))}
            </NativeSelect>
          </Field>
        </div>
      </div>
      <DataView
        state={load}
        isEmpty={d => d.hits.length === 0}
        skeleton={<TableSkeleton rows={2} columns={6} />}
        empty={<EmptyState title="No matching faces found">No other faces with embeddings matched this face.</EmptyState>}
      >
        {d => (
          <SimilarGrid
            key={`${faceId}-${topN}-${pageSize}`}
            hits={d.hits}
            pageSize={pageSize}
            page={page}
            setPage={setPage}
            people={people}
            names={names}
            source={source}
          />
        )}
      </DataView>
    </section>
  )
}
