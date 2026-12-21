// One question: "Which groups is each model in, in what order is it tried, and what can it take?" Finding: how many models are in each group, and how many were changed here
// (a changed row is kept over the catalogue). The routing reads these rows on every job, so a change applies to the next job that asks for a group. Models are listed group by group in the order a group job tries them (priority, lower first).
import { useState } from 'react'
import { AsyncButton, Checkbox, DataView, EmptyState, Field, Input, PageHeader, Status, TableSkeleton, useAsyncAction, useLoad } from 'strata-react'
import { useQueryClient } from '@tanstack/react-query'
import { api, type ModelConfigPage, type ModelConfigRow } from '../api'

const SIZE_LABEL: Record<string, string> = { small: 'Small (Haiku class)', 'small-fast': 'Small-fast (the quick end of small)', medium: 'Medium (Sonnet class)', large: 'Large (Opus class)' }
// A model's tag is its groups, comma-separated ("small,small-fast"); none is ""
const groupsOf = (tag: string) => tag.split(',').map(g => g.trim()).filter(Boolean)
const labelOf = (tag: string) => groupsOf(tag).map(g => SIZE_LABEL[g] ?? g).join(' + ') || 'No group'
const CAP_LABEL: Record<string, string> = { tools: 'Tools', images: 'Pictures', audio: 'Audio' }

function finding(p: ModelConfigPage) {
  const count = (s: string) => p.models.filter(m => groupsOf(m.size).includes(s)).length
  const edited = p.models.filter(m => m.edited).length
  return `${p.sizes.map(s => `${count(s)} ${s}`).join(', ')}; ${edited} edited here`
}

// Group by group (by each model's first group, then none), each in the order it is tried; no number goes last
function ordered(models: ModelConfigRow[], sizes: string[]) {
  const group = (tag: string) => { const first = groupsOf(tag)[0]; return first ? sizes.indexOf(first) : sizes.length }
  return [...models].sort((a, b) => group(a.size) - group(b.size) || (a.priority ?? Infinity) - (b.priority ?? Infinity) || a.key.localeCompare(b.key))
}

function ModelEditor({ m, sizes, capabilities }: { m: ModelConfigRow; sizes: string[]; capabilities: string[] }) {
  const qc = useQueryClient()
  const [chosen, setChosen] = useState<string[]>(groupsOf(m.size))
  const size = sizes.filter(g => chosen.includes(g)).join(',')  // the table's own order, so the same set is the same tag
  const [caps, setCaps] = useState<string[]>(m.capabilities)
  const [priority, setPriority] = useState(m.priority === null ? '' : String(m.priority))
  const number = priority.trim() === '' ? null : Number(priority)
  const valid = number === null || (Number.isInteger(number) && number >= 1 && number <= 9999)
  const dirty = size !== sizes.filter(g => groupsOf(m.size).includes(g)).join(',') || number !== m.priority || [...caps].sort().join() !== [...m.capabilities].sort().join()
  const save = useAsyncAction(async () => {
    await api.saveModelConfig(m.key, size, caps, number)
    await qc.invalidateQueries({ queryKey: ['model-config'] })
  })
  return (
    <section className="grid gap-3 rounded-surface border border-border p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="grid">
          <span className="font-mono">{m.key}</span>
          <span className="type-caption text-muted-foreground">{m.runtime} · {m.roles.join(', ')}{m.served ? '' : ' · not served here'}</span>
        </span>
        <span className="type-caption text-muted-foreground">
          Catalogue: {labelOf(m.catalogue.size)}{m.edited ? ' · edited here' : ''}
        </span>
      </div>
      <div className="flex flex-wrap items-end gap-4">
        <fieldset className="flex flex-wrap gap-4">
          <legend className="type-caption text-muted-foreground">In groups</legend>
          {sizes.map(g => (
            <Checkbox
              key={g}
              label={SIZE_LABEL[g] ?? g}
              checked={chosen.includes(g)}
              onCheckedChange={on => setChosen(on ? [...chosen, g] : chosen.filter(x => x !== g))}
            />
          ))}
        </fieldset>
        <Field label="Priority" error={valid ? undefined : 'A whole number from 1 to 9999'}>
          <Input type="number" min={1} max={9999} step={1} className="w-24" aria-label={`Priority of ${m.key}`} value={priority} onChange={e => setPriority(e.target.value)} />
        </Field>
        <fieldset className="flex flex-wrap gap-4">
          <legend className="type-caption text-muted-foreground">Takes</legend>
          {capabilities.map(c => (
            <Checkbox
              key={c}
              label={CAP_LABEL[c]}
              checked={caps.includes(c)}
              onCheckedChange={on => setCaps(on ? [...caps, c] : caps.filter(x => x !== c))}
            />
          ))}
        </fieldset>
        {dirty && <Status tone="warning">Not saved</Status>}
        <AsyncButton
          size="sm"
          variant={dirty ? 'default' : 'outline'}
          disabled={!dirty || !valid}
          phase={save.phase}
          error={save.error}
          onClick={() => save.run()}
          labels={{ idle: 'Save', pending: 'Saving…', done: 'Saved' }}
        />
      </div>
    </section>
  )
}

export default function ModelConfigPage() {
  const load = useLoad({ queryKey: ['model-config'], queryFn: api.modelConfig })
  return (
    <div className="grid gap-8">
      <PageHeader title="Model config" scope="Size group, priority and capabilities of each model (stored here, read by every group job; lower priority is tried first)" finding={load.status === 'ready' ? { text: finding(load.data) } : undefined} />
      <DataView state={load} skeleton={<TableSkeleton rows={6} columns={3} />} empty={<EmptyState title="No models">Add a model to models.toml in the data folder.</EmptyState>} isEmpty={p => p.models.length === 0}>
        {p => (
          <div className="grid gap-4">
            {ordered(p.models, p.sizes).map(m => (
              <ModelEditor key={`${m.key}:${m.size}:${m.priority}:${m.capabilities.join()}`} m={m} sizes={p.sizes} capabilities={p.capabilities} />
            ))}
          </div>
        )}
      </DataView>
    </div>
  )
}
