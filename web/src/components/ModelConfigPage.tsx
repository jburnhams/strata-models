// One question: "Which size group is each model in, and what can it take?" Finding: how many models are in each group, and how many were changed here
// (a changed row is kept over the catalogue). The routing reads these rows on every job, so a change applies to the next job that asks for a group.
import { useState } from 'react'
import { AsyncButton, Checkbox, DataView, EmptyState, NativeSelect, PageHeader, Status, TableSkeleton, useAsyncAction, useLoad } from 'strata-react'
import { useQueryClient } from '@tanstack/react-query'
import { api, type ModelConfigPage, type ModelConfigRow } from '../api'

const SIZE_LABEL: Record<string, string> = { '': 'No group', small: 'Small (Haiku class)', medium: 'Medium (Sonnet class)', large: 'Large (Opus class)' }
const CAP_LABEL: Record<string, string> = { tools: 'Tools', images: 'Pictures', audio: 'Audio' }

function finding(p: ModelConfigPage) {
  const count = (s: string) => p.models.filter(m => m.size === s).length
  const edited = p.models.filter(m => m.edited).length
  return `${count('small')} small, ${count('medium')} medium, ${count('large')} large; ${edited} edited here`
}

function ModelEditor({ m, sizes, capabilities }: { m: ModelConfigRow; sizes: string[]; capabilities: string[] }) {
  const qc = useQueryClient()
  const [size, setSize] = useState(m.size)
  const [caps, setCaps] = useState<string[]>(m.capabilities)
  const dirty = size !== m.size || [...caps].sort().join() !== [...m.capabilities].sort().join()
  const save = useAsyncAction(async () => {
    await api.saveModelConfig(m.key, size, caps)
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
          Catalogue: {SIZE_LABEL[m.catalogue.size] ?? m.catalogue.size}{m.edited ? ' · edited here' : ''}
        </span>
      </div>
      <div className="flex flex-wrap items-end gap-4">
        <NativeSelect aria-label={`Size group of ${m.key}`} value={size} onChange={e => setSize(e.target.value)}>
          {sizes.map(s => <option key={s} value={s}>{SIZE_LABEL[s] ?? s}</option>)}
        </NativeSelect>
        <fieldset className="flex flex-wrap gap-4">
          <legend className="type-caption text-muted-foreground">Takes</legend>
          {capabilities.map(c => (
            <Checkbox
              key={c}
              label={CAP_LABEL[c] ?? c}
              checked={caps.includes(c)}
              onCheckedChange={on => setCaps(on ? [...caps, c] : caps.filter(x => x !== c))}
            />
          ))}
        </fieldset>
        {dirty && <Status tone="warning">Not saved</Status>}
        <AsyncButton
          size="sm"
          variant={dirty ? 'default' : 'outline'}
          disabled={!dirty}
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
      <PageHeader title="Model config" scope="Size group and capabilities of each model (stored here, read by every group job)" finding={load.status === 'ready' ? { text: finding(load.data) } : undefined} />
      <DataView state={load} skeleton={<TableSkeleton rows={6} columns={3} />} empty={<EmptyState title="No models">Add a model to models.toml in the data folder.</EmptyState>} isEmpty={p => p.models.length === 0}>
        {p => (
          <div className="grid gap-4">
            {p.models.map(m => (
              <ModelEditor key={`${m.key}:${m.size}:${m.capabilities.join()}`} m={m} sizes={p.sizes} capabilities={p.capabilities} />
            ))}
          </div>
        )}
      </DataView>
    </div>
  )
}
