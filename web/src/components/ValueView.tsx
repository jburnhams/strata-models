// An eval output laid out for a person instead of as JSON (Jonathan, 2026-11-30): the main text as text, then each other field under its
// label, nested objects and lists as nested fields, numbers through `format`, and how it was made (model, cost, timing) in a closed
// disclosure that blind judging leaves out. Written here first; the readable view is raised on strata-react (#442) to move into the
// library once the shape has settled on real outputs. Where it cannot lay a value out (nesting past DEPTH), the value falls back to
// strata-react's JsonView, a tree that opens and closes with syntax colours (Jonathan, 2026-11-30), never a <pre> of JSON.
import { Disclosure, JsonView, format } from 'strata-react'
import { keyLabel, mainText, outputFields } from '../evalfmt'

const DEPTH = 4 // deeper than this is shown as a JSON tree: a structure that deep is data to read, not prose

function Scalar({ v }: { v: unknown }) {
  if (v === null || v === undefined) return <span className="text-muted-foreground">{format.missing}</span>
  if (typeof v === 'boolean') return <span>{v ? 'Yes' : 'No'}</span>
  if (typeof v === 'number') return <span className="tabular-nums">{Number.isInteger(v) ? format.integer(v) : String(v)}</span>
  return <span className="whitespace-pre-wrap">{String(v)}</span>
}

const isScalar = (v: unknown) => v === null || typeof v !== 'object'

/** Any JSON value, readable: scalars inline, short lists of scalars as one line, other lists numbered, objects as labelled fields. */
export function Value({ v, depth = 0, name = 'value' }: { v: unknown; depth?: number; name?: string }) {
  if (isScalar(v)) return <Scalar v={v} />
  if (depth >= DEPTH) return <JsonView value={v} label={keyLabel(name)} rootName={name} openDepth={1} />
  if (Array.isArray(v)) {
    if (v.length === 0) return <span className="text-muted-foreground">None</span>
    if (v.every(isScalar) && v.join(', ').length <= 120) return <span>{v.map(x => (x === null ? format.missing : String(x))).join(', ')}</span>
    return <ol className="grid list-decimal gap-1 pl-5">{v.map((x, i) => <li key={i}><Value v={x} depth={depth + 1} /></li>)}</ol>
  }
  return <Fields fields={Object.entries(v as Record<string, unknown>)} depth={depth + 1} />
}

function Fields({ fields, depth }: { fields: [string, unknown][]; depth: number }) {
  return (
    <dl className="grid gap-2">
      {fields.map(([k, v]) => (
        <div key={k} className="grid gap-0.5">
          <dt className="type-label text-muted-foreground">{keyLabel(k)}</dt>
          <dd className="type-body-sm"><Value v={v} depth={depth} name={k} /></dd>
        </div>
      ))}
    </dl>
  )
}

/** One output: its main text (a reply, a transcript, an answer) first, then its other fields; how it was made is kept apart, and left
 * out entirely when `blind`. */
export function ValueView({ value, blind = false }: { value: unknown; blind?: boolean }) {
  const main = mainText(value)
  const { said, made } = outputFields(value, blind)
  if (!main && said.length === 0 && made.length === 0 && !(value && typeof value === 'object')) return <p className="type-body"><Scalar v={value} /></p>
  return (
    <div className="grid gap-3">
      {main && <p className="type-body whitespace-pre-wrap">{main.text}</p>}
      {said.length > 0 && <Fields fields={said} depth={1} />}
      {!main && said.length === 0 && made.length === 0 && <p className="type-body-sm text-muted-foreground">Empty output.</p>}
      {made.length > 0 && <Disclosure summary="How it was made"><Fields fields={made} depth={1} /></Disclosure>}
    </div>
  )
}
