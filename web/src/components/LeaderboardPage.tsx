// One question: "Which model should do this job?" Finding: the busiest model in the period and what the period cost.
// Every model on one table, sortable on any column: usage, cost, speed, error rate, tier, size group, priority, the evals' verdicts. The filters and the sort
// are in the URL, so a view (cheapest free models, say) is a link.
// Not virtualised (virtualizeFrom): a virtualised DataTable lays its columns out at equal widths and a fixed row height, so from 100 rows (there are 250) wrapped or long cells
// spilled into their neighbours. Without it the browser sizes the columns, and 250 rows are cheap. Cells stay one line anyway, long text truncated with the whole in a tooltip.
import { DataTable, DataView, EmptyState, Field, Input, NativeSelect, PageHeader, Status, TableSkeleton, format, useLoad, type Column } from 'strata-react'
import { useSearchParams } from 'react-router'
import { api, type LeaderboardRow } from '../api'
import { COST_WORD, costClass, evalsWords, filterRows, leaderboardFinding, seconds } from '../logic'

const PERIODS = [{ value: '1', label: 'Last 24 hours' }, { value: '7', label: 'Last 7 days' }, { value: '30', label: 'Last 30 days' }, { value: '90', label: 'Last 90 days' }]
const usd = (v: number) => v >= 1 ? `$${format.decimal(v)}` : `$${v.toFixed(v < 0.01 ? 4 : 3)}`
const WHERE_WORD = { local: 'Local', cloud: 'Cloud', subscription: 'Subscription' } as const
const num = (v: number | null | undefined) => (v === null || v === undefined ? null : v)

const columns: Column<LeaderboardRow>[] = [
  { key: 'model', header: 'Model', cell: r => <span className="font-mono" title={`${r.key} · ${r.name}${r.default_for.length > 0 ? ` · default for ${r.default_for.join(', ')}` : ''}`}>{r.key}{r.default_for.length > 0 && <span aria-label={`default for ${r.default_for.join(', ')}`}> ★</span>}</span>, truncate: true, className: 'min-w-60 max-w-80', sort: (a, b) => a.key.localeCompare(b.key) },
  { key: 'where', header: 'Where', cell: r => <span title={r.backend_name}>{WHERE_WORD[r.where]} · {r.backend_name}</span>, truncate: true, className: 'min-w-44 max-w-56', sort: (a, b) => a.where.localeCompare(b.where) || a.backend_name.localeCompare(b.backend_name) },
  { key: 'runtime', header: 'Runtime', cell: r => <span className="font-mono" title={r.runtime}>{r.runtime}</span>, truncate: true, className: 'min-w-36', sort: (a, b) => a.runtime.localeCompare(b.runtime), hideBelow: 'lg' },
  { key: 'cost', header: 'Cost', cell: r => <Status tone={costClass(r) === 'free' ? 'success' : 'neutral'}>{COST_WORD[costClass(r)]}</Status>, sort: (a, b) => COST_WORD[costClass(a)].localeCompare(COST_WORD[costClass(b)]) },
  { key: 'tier', header: 'Tier', numeric: true, value: r => num(r.tier) },
  { key: 'group', header: 'Group', value: r => r.group || null, missing: 'none' },
  { key: 'priority', header: 'Priority', numeric: true, value: r => num(r.priority), hideBelow: 'lg' },
  { key: 'calls', header: 'Calls', numeric: true, cell: r => format.integer(r.calls), value: r => r.calls },
  { key: 'errors', header: 'Error rate', numeric: true, cell: r => r.error_rate === null ? '–' : format.percent(r.error_rate), value: r => num(r.error_rate) },
  { key: 'median', header: 'Median call', numeric: true, cell: r => seconds(r.median_s), value: r => num(r.median_s) },
  { key: 'speed', header: 'Sec per 1k tokens', numeric: true, cell: r => r.s_per_kw === null ? '–' : format.decimal(r.s_per_kw), value: r => num(r.s_per_kw), hideBelow: 'lg' },
  { key: 'tokens', header: 'Tokens out', numeric: true, cell: r => r.tokens_out === null ? '–' : format.compact(r.tokens_out), value: r => num(r.tokens_out), hideBelow: 'lg' },
  { key: 'spend', header: 'Spent', numeric: true, cell: r => r.cost_usd === null ? '–' : usd(r.cost_usd), value: r => num(r.cost_usd) },
  { key: 'percall', header: 'Per call', numeric: true, cell: r => r.usd_per_call === null ? '–' : usd(r.usd_per_call), value: r => num(r.usd_per_call), hideBelow: 'lg' },
  { key: 'price', header: 'Price per M in/out', className: 'min-w-44 whitespace-nowrap', numeric: true, cell: r => r.price_in === null || r.price_out === null ? '–' : `${usd(r.price_in)} / ${usd(r.price_out)}`, value: r => r.price_in === null ? null : r.price_in + (r.price_out ?? 0), hideBelow: 'lg' },
  { key: 'gpu', header: 'GPU time', numeric: true, cell: r => r.gpu_s === null ? '–' : seconds(r.gpu_s), value: r => num(r.gpu_s), hideBelow: 'lg' },
  { key: 'vram', header: 'VRAM', numeric: true, cell: r => r.vram_gb > 0 ? `${format.decimal(r.vram_gb)} GB` : '–', value: r => r.vram_gb > 0 ? r.vram_gb : null, hideBelow: 'lg' },
  { key: 'evals', header: 'Evals', cell: r => <span title={evalsWords(r.evals)}>{evalsWords(r.evals) || '–'}</span>, truncate: true, className: 'min-w-48', value: r => r.evals.better + r.evals.worse + r.evals.same + r.evals.baseline > 0 ? r.evals.net : null },
]

export default function LeaderboardPage() {
  const [params, setParams] = useSearchParams()
  const days = Number(params.get('days') || '30')
  const f = { where: params.get('where') ?? '', cost: params.get('cost') ?? '', group: params.get('group') ?? '', runtime: params.get('runtime') ?? '', used: params.get('used') === '1', q: params.get('q') ?? '' }
  const set = (k: string, v: string) => setParams(p => { const n = new URLSearchParams(p); if (v) n.set(k, v); else n.delete(k); return n }, { replace: true })
  const load = useLoad({ queryKey: ['leaderboard', days], queryFn: () => api.leaderboard(days), refetchInterval: 30_000 })
  const runtimes = load.status === 'ready' ? [...new Set(load.data.models.map(m => m.runtime))].sort() : []
  return (
    <div className="grid gap-6">
      <PageHeader title="Leaderboard" scope="Every model side by side: sort by usage, cost, speed, reliability, tier or what the evals found" finding={load.status === 'ready' ? { text: leaderboardFinding(load.data.models, load.data.days) } : undefined} />
      <div className="flex flex-wrap gap-4">
        <Field label="Period"><NativeSelect value={String(days)} onChange={e => set('days', e.target.value === '30' ? '' : e.target.value)}>{PERIODS.map(p => <option key={p.value} value={p.value}>{p.label}</option>)}</NativeSelect></Field>
        <Field label="Where"><NativeSelect value={f.where} onChange={e => set('where', e.target.value)}><option value="">Local and cloud</option><option value="local">Local (this GPU)</option><option value="cloud">Cloud APIs</option><option value="subscription">Subscriptions</option></NativeSelect></Field>
        <Field label="Cost"><NativeSelect value={f.cost} onChange={e => set('cost', e.target.value)}><option value="">Free and paid</option><option value="free">Free hosted</option><option value="paid">Paid per token</option><option value="local">Local</option><option value="plan">Plan</option></NativeSelect></Field>
        <Field label="Group"><NativeSelect value={f.group} onChange={e => set('group', e.target.value)}><option value="">Any size</option><option value="small">Small</option><option value="medium">Medium</option><option value="large">Large</option><option value="none">No group</option></NativeSelect></Field>
        <Field label="Runtime"><NativeSelect value={f.runtime} onChange={e => set('runtime', e.target.value)}><option value="">Any runtime</option>{runtimes.map(x => <option key={x} value={x}>{x}</option>)}</NativeSelect></Field>
        <Field label="Used"><NativeSelect value={f.used ? '1' : ''} onChange={e => set('used', e.target.value)}><option value="">Every model</option><option value="1">Only models called in the period</option></NativeSelect></Field>
        <Field label="Search"><Input value={f.q} onChange={e => set('q', e.target.value)} placeholder="Model, backend or role" /></Field>
      </div>
      <DataView state={load} isEmpty={d => d.models.length === 0} skeleton={<TableSkeleton rows={8} columns={7} />} empty={<EmptyState title="No models in the registry">Add a model to <code className="font-mono">models.toml</code> in the data folder.</EmptyState>}>
        {d => {
          const rows = filterRows(d.models, f)
          return rows.length === 0
            ? <EmptyState title="No model matches these filters" />
            : <DataTable caption="Models" columns={columns} rows={rows} rowKey={r => r.key} sortParam="sort" virtualizeFrom={2000} initialSort={{ key: 'calls', dir: 'descending' }} />
        }}
      </DataView>
    </div>
  )
}
