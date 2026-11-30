// How eval numbers are written on screen: the same rules as the Python write-up (report.py), so the page and the report read alike.
import type { Comparison, MetricInfo } from './api'

const bad = (x: number | null | undefined) => x === null || x === undefined || Number.isNaN(x)

export function value(m: MetricInfo, x: number | null | undefined) {
  if (bad(x)) return 'n/a'
  if (m.unit === '%') return `${(x! * 100).toFixed(2)}%`
  if (m.unit === 's') return `${x!.toFixed(3)} s`
  return x!.toFixed(4)
}

export function diff(m: MetricInfo, x: number | null | undefined) {
  if (bad(x)) return 'n/a'
  const s = x! >= 0 ? '+' : '−'
  if (m.unit === '%') return `${s}${Math.abs(x! * 100).toFixed(2)} pts`
  return `${s}${Math.abs(x!).toFixed(3)}${m.unit === 's' ? ' s' : ''}`
}

export const pvalue = (p: number | null | undefined) => (bad(p) ? 'n/a' : p! < 0.001 ? '< 0.001' : p!.toFixed(3))

export function reading(c: Comparison) { return c.improves === true ? 'Better' : c.improves === false ? 'Worse' : 'No clear difference' }

export const VERDICT_TONE = { adopt: 'success', reject: 'danger', unclear: 'neutral' } as const
export const VERDICT_WORD = { adopt: 'Adopt', reject: 'Reject', unclear: 'Unclear' } as const

/** A job output as text to read side by side: a transcript's segments joined, otherwise the JSON. */
// What an output says, laid out for a person (Jonathan, 2026-11-30: "currently the results are json - can you extract and display in an
// easier to read form?"). Every role answers an object, so a reply in a `write` eval reached the Judge tab as `{"text": "..."}`; now its
// main text is shown as text, the rest as labelled fields, and how it was made (model, cost, timing) apart, never while judging blind.

/** Keys an output carries about how it was made, not what it says: shown apart, and left out of blind judging, where a model's name or
 * its cost would give the candidate away. */
export const MADE_KEYS = new Set(['model', 'provider', 'backend', 'device', 'cost_usd', 'usage', 'tokens', 'input_tokens', 'output_tokens', 'seconds', 'run_s', 'finish', 'finish_reason', 'job_id', 'cached', 'batch', 'recorded'])

/** The keys whose string is an output's main text, first found wins. */
export const MAIN_KEYS = ['text', 'answer', 'reply', 'content', 'summary', 'caption', 'transcript', 'output'] as const

const isRecord = (o: unknown): o is Record<string, unknown> => !!o && typeof o === 'object' && !Array.isArray(o)

/** An output's main text and the key it came from (null for a bare string or a transcript's joined segments), or null when it has none. */
export function mainText(o: unknown): { key: string | null; text: string } | null {
  if (typeof o === 'string') return { key: null, text: o }
  if (!isRecord(o)) return null
  if (Array.isArray(o.segments)) return { key: 'segments', text: (o.segments as { text?: string }[]).map(s => s?.text ?? '').join(' ').trim() }
  // A structured answer (schema roles) comes as `json` with its serialisation in `text`: the parsed one is what it says, so its own
  // main text (if it has one) leads, and the serialised copy is never shown.
  const from = isRecord(o.json) ? o.json : o
  const key = MAIN_KEYS.find(k => typeof from[k] === 'string')
  return key ? { key, text: from[key] as string } : null
}

/** A key as a label: words split at underscores, hyphens and capitals, the first capitalised ("cost_usd" is "Cost usd"). */
export const keyLabel = (k: string) => {
  const words = k.replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').trim().toLowerCase()
  return words ? words[0].toUpperCase() + words.slice(1) : k
}

/** An output's fields other than its main text, as what it says (`said`) and how it was made (`made`, empty when `blind`). A structured
 * answer under `json` (the judge and schema roles) is opened, so its fields read as the output's own. */
export function outputFields(o: unknown, blind = false): { said: [string, unknown][]; made: [string, unknown][] } {
  if (!isRecord(o)) return { said: [], made: [] }
  const main = mainText(o)?.key
  const structured = isRecord(o.json)
  const said: [string, unknown][] = []; const made: [string, unknown][] = []
  for (const [k, v] of Object.entries(o)) {
    if (v === undefined || (structured ? k === 'text' : k === main)) continue // with `json`, `text` is only its serialised copy
    if (MADE_KEYS.has(k)) {
      if (!blind) made.push([k, v])
    } else if (k === 'json' && isRecord(v)) {
      said.push(...Object.entries(v).filter(([jk]) => jk !== main))
    } else {
      said.push([k, v])
    }
  }
  return { said, made }
}

/** An output as one plain string (search, a short note): its main text, else its JSON. */
export function outputText(o: unknown): string {
  const main = mainText(o)
  if (main) return main.text
  return JSON.stringify(o, null, 1)
}
