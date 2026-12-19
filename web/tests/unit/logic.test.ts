import { describe, expect, it } from 'vitest'
import { bucketSeries, costClass, describeJob, evalsWords, filterRows, finding, leaderboardFinding, processName, seconds, spendFinding, ticksOf, usd, vramParts } from '../../src/logic'
import { jobsUrl, spendUrl } from '../../src/api'
import { turnBox } from '../../src/faces'
import { appParts, byApp } from '../../src/components/UsagePage'
import { fixtures, leaderboardFixture, spendFixtures } from '../utils/server'

describe('words for jobs and processes', () => {
  it('describes runs and leases', () => {
    expect(describeJob({ kind: 'run', role: 'faces', app: 'bh', note: null })).toBe('faces for bh')
    expect(describeJob({ kind: 'lease', role: null, app: 'stills', note: 'arena build' })).toBe('GPU lease for stills (arena build)')
    expect(describeJob({ kind: 'lease', role: null, app: 'stills', note: null })).toBe('GPU lease for stills')
  })
  it('names a process by its script', () => {
    expect(processName('/home/j/.venv/bin/python scripts/build_arena.py --picks x')).toBe('build_arena.py')
    expect(processName('Xwayland')).toBe('Xwayland')
    expect(processName('')).toBe('Unknown process')
    expect(processName('python ' + 'a'.repeat(50) + '.py').endsWith('…')).toBe(true)
  })
  it('writes durations as people say them', () => {
    expect(seconds(null)).toBe('–'); expect(seconds(0.42)).toBe('0.4 s'); expect(seconds(42)).toBe('42 s'); expect(seconds(600)).toBe('10 min'); expect(seconds(9000)).toBe('2.5 h')
  })
  it('builds job URLs with filters and a cursor', () => {
    expect(jobsUrl({ status: 'failed', app: 'bh' }, 40, 10)).toBe('/api/jobs?status=failed&app=bh&before=40&limit=10')
    expect(jobsUrl({})).toBe('/api/jobs?limit=100')
  })
})

describe('the VRAM breakdown and the finding', () => {
  it('splits the card into models, other processes, the desktop, the reserve and what is free', () => {
    const s = fixtures.status(); const parts = vramParts(s.gpu!, s.budget!, s.resident)
    expect(parts.map(p => p.key)).toEqual(['model:whisper-large-v3', 'model:buffalo_l', 'others', 'reserve'])
    expect(parts.reduce((a, p) => a + p.value, 0)).toBe(s.gpu!.used_mb + s.budget!.reserve_mb)
    const three = [...s.resident, { ...s.resident[1], model: 'whisper-small', vram_mb: 500 }]
    const many = vramParts({ ...s.gpu!, used_mb: 12288 }, { ...s.budget!, own_mb: 9000, other_mb: 3288 }, three)
    expect(many.map(p => p.label)).toEqual(['whisper-large-v3', 'buffalo_l', '1 more models, runtimes', 'Other programs and the desktop'])
    expect(vramParts(s.gpu!, { ...s.budget!, own_mb: 5000, other_mb: 0 }, [])[0].label).toBe('Runtimes')
  })
  it('says what the GPU is doing', () => {
    const s = fixtures.status()
    expect(finding(s)).toBe('Running transcribe for strata-360, 2 waiting.')
    expect(finding({ ...s, current: null })).toBe('2 waiting for the GPU.')
    expect(finding({ ...s, lease: { ...s.queued[1], status: 'running' }, queued: [] })).toBe('The GPU is lent to strata-stills (arena build).')
    expect(finding({ ...s, lease: { ...s.queued[1], note: null }, current: null, queued: [] })).toBe('The GPU is lent to strata-stills.')
    const sized = { ...s.queued[1], vram_gb: 6 }
    expect(finding({ ...s, lease: sized, leases: [sized], current: null, queued: [] })).toBe('Lent 6\u00a0GB to strata-stills; the rest is free for other work.')
    expect(finding({ ...s, lease: sized, leases: [sized], queued: [] })).toBe('Running transcribe for strata-360.')
    expect(finding({ ...s, current: null, queued: [] })).toBe('Idle, with 2 models loaded and 5.1 GB free for more.')
    expect(finding({ ...s, current: null, queued: [], resident: s.resident.slice(1) })).toBe('Idle, with buffalo_l loaded and 5.1 GB free for more.')
    expect(finding({ ...s, current: null, queued: [], resident: [] })).toBe('Idle, nothing loaded: 5.1 GB free for models.')
    expect(finding({ ...s, gpu: null })).toBe('No NVIDIA GPU found: models run on the CPU.')
    const cloud = { ...s.current!, id: 42, role: 'text', app: 'evals', lane: 'cpu' as const }
    expect(finding({ ...s, running: [s.current!, cloud] })).toBe('Running transcribe for strata-360 and text for evals, 2 waiting.')
    expect(finding({ ...s, running: [s.current!, cloud, { ...cloud, id: 43 }], queued: [] })).toBe('Running 3 jobs: transcribe for strata-360 and 2 more.')
    expect(finding({ ...s, running: [], queued: [] })).toBe('Idle, with 2 models loaded and 5.1 GB free for more.')
    expect(finding({ ...s, budget: null, current: null, queued: [], resident: [] })).toBe('Idle, nothing loaded: 0.0 GB free for models.')
  })
  it('totals usage by app, most first', () => {
    expect(byApp(fixtures.usage().rows)).toEqual([['strata-stills', 600], ['bright-horizons', 15]])
  })
  it('keeps the bar to five parts, folding the smallest apps into Other', () => {
    const apps = (n: number) => Array.from({ length: n }, (_, i): [string, number] => [`app${i}`, 100 - i])
    expect(appParts(apps(5)).map(p => p.label)).toEqual(['app0', 'app1', 'app2', 'app3', 'app4'])
    const six = appParts(apps(6))
    expect(six).toHaveLength(5)
    expect(six[4]).toEqual({ key: '__other', label: 'Other (2 apps)', value: 96 + 95 })
    const many = appParts(apps(20))
    expect(many).toHaveLength(5)
    expect(many.reduce((s, p) => s + p.value, 0)).toBe(apps(20).reduce((s, [, v]) => s + v, 0))
  })
})

import { diff, keyLabel, mainText, outputFields, outputText, pvalue, reading, value } from '../../src/evalfmt'
describe('eval numbers', () => {
  const pct = { name: 'wer', shape: 'ratio', better: 'lower', description: '', unit: '%' } as const
  const sec = { ...pct, unit: 's' } as const
  const raw = { ...pct, unit: '' } as const
  it('writes values, differences and p as the report does', () => {
    expect(value(pct, 0.0312)).toBe('3.12%'); expect(value(sec, 0.5)).toBe('0.500 s'); expect(value(raw, 0.91234)).toBe('0.9123'); expect(value(pct, NaN)).toBe('n/a')
    expect(diff(pct, -0.002)).toBe('−0.20 pts'); expect(diff(sec, 0.1)).toBe('+0.100 s'); expect(diff(raw, 0.01)).toBe('+0.010'); expect(diff(pct, null)).toBe('n/a')
    expect(pvalue(0.0001)).toBe('< 0.001'); expect(pvalue(0.2)).toBe('0.200'); expect(pvalue(undefined)).toBe('n/a')
    const c = { n: 1, mean_a: 0, mean_b: 0, diff: 0, low: 0, high: 0, p: 1 }
    expect(reading({ ...c, improves: true })).toBe('Better'); expect(reading({ ...c, improves: false })).toBe('Worse'); expect(reading({ ...c, improves: null })).toBe('No clear difference')
    expect(outputText({ segments: [{ text: ' a' }, { text: 'b' }, {}] })).toBe('a b'); expect(outputText({ faces: [] })).toContain('faces')
  })
  it('finds an output\'s main text, its other fields and how it was made', () => {
    expect(mainText({ text: 'hi', model: 'm' })).toEqual({ key: 'text', text: 'hi' }); expect(mainText('plain')).toEqual({ key: null, text: 'plain' })
    expect(mainText({ answer: 'yes', text: 3 })).toEqual({ key: 'answer', text: 'yes' }); expect(mainText({ faces: [] })).toBeNull(); expect(mainText([1])).toBeNull()
    expect(outputText({ text: 'a reply', cost_usd: 0.01 })).toBe('a reply')
    const o = { text: 'a reply', score: 0.5, model: 'claude-x', cost_usd: 0.01 }
    expect(outputFields(o)).toEqual({ said: [['score', 0.5]], made: [['model', 'claude-x'], ['cost_usd', 0.01]] })
    expect(outputFields(o, true).made).toEqual([]) // blind: nothing that names the candidate
    expect(outputFields({ json: { send: 'A', like: 'B' }, model: 'm' }).said).toEqual([['send', 'A'], ['like', 'B']]) // a structured answer opened
    // a schema role's answer: the parsed `json` is what it says, its serialised `text` never shown
    const structured = { text: '{"summary":"s","tags":["a"]}', json: { summary: 's', tags: ['a'] }, cost_usd: 0.1 }
    expect(mainText(structured)).toEqual({ key: 'summary', text: 's' })
    expect(outputFields(structured).said).toEqual([['tags', ['a']]])
    expect(mainText({ text: '{"n":1}', json: { n: 1 } })).toBeNull()
    expect(outputFields('just text')).toEqual({ said: [], made: [] })
    expect(keyLabel('cost_usd')).toBe('Cost usd'); expect(keyLabel('runSeconds')).toBe('Run seconds'); expect(keyLabel('_')).toBe('_')
  })
})

import { window_ } from '../../src/components/PhrasePlayer'
describe('the phrase window', () => {
  it('starts 2 s before and stops 1 s after, never before 0', () => {
    expect(window_([14.4, 16.2])).toEqual({ from: 12.4, to: 17.2 }); expect(window_([1, 2]).from).toBe(0); expect(window_(undefined)).toEqual({ from: 0, to: Infinity })
  })
})

describe('cloud spend', () => {
  it('writes dollars to the cent, and below a cent to four places', () => {
    expect([usd(62.5), usd(0), usd(0.00012), usd(0.01), usd(null), usd(undefined)]).toEqual(['$62.50', '$0.00', '$0.0001', '$0.01', '–', '–'])
  })
  it('finds the paid key nearest its budget, or the keys without one', () => {
    const ps = spendFixtures.spend().providers
    expect(spendFinding(ps)).toMatch(/^Claude API: \$62\.50 of \$100\.00 spent, \$37\.50 left until /)
    expect(spendFinding([{ ...ps[0], next_rollover: null }])).toBe('Claude API: $62.50 of $100.00 spent, $37.50 left.')
    expect(spendFinding([{ ...ps[0], budget: null }])).toBe('No budget is set for Claude API: their calls are refused until one is.')
    expect(spendFinding([ps[3]])).toBe('No paid keys.')
  })
  it('fills every bucket to now and sums the providers shown', () => {
    const pts = [{ t: 100, provider: 'claude' as const, cost_usd: 1, calls: 2, failed: 0, tokens: 9, batch_cost_usd: 0.5, batch_calls: 1 }, { t: 100, provider: 'nim' as const, cost_usd: 0, calls: 3, failed: 0, tokens: 1, batch_cost_usd: 0, batch_calls: 0 }]
    expect(bucketSeries(pts, 0, 100, 250, 'calls')).toEqual([{ x: 0, y: 0 }, { x: 100_000, y: 5 }, { x: 200_000, y: 0 }])
    expect(bucketSeries(pts, 0, 100, 150, 'batch_cost_usd')).toEqual([{ x: 0, y: 0 }, { x: 100_000, y: 0.5 }])
    expect(ticksOf([{ x: 0, y: 0 }, { x: 400, y: 1 }])).toEqual([0, 100, 200, 300, 400])
    expect(ticksOf([{ x: 5, y: 0 }])).toEqual([5])
    expect(ticksOf([])).toEqual([])
  })
  it('builds the spend URLs from the filters', () => {
    expect(spendUrl('/api/spend/calls', { provider: 'claude', ok: 'false', days: 7 }, { before: 9, limit: 50 })).toBe('/api/spend/calls?provider=claude&ok=false&days=7&before=9&limit=50')
    expect(spendUrl('/api/spend/series', {}, { days: undefined })).toBe('/api/spend/series?')
  })
})

import { dateFieldError } from '../../src/faces'
describe('dateFieldError', () => {
  it('routes death-related errors to the death field and other errors to birth', () => {
    expect(dateFieldError(null, 'birth')).toBeUndefined()
    expect(dateFieldError("death_date '1980' cannot be before birth_date '1985'", 'death')).toContain('death_date')
    expect(dateFieldError("death_date '1980' cannot be before birth_date '1985'", 'birth')).toBeUndefined()
    expect(dateFieldError('invalid partial date', 'birth')).toBe('invalid partial date')
    expect(dateFieldError('invalid partial date', 'death')).toBeUndefined()
  })
})

describe('the leaderboard helpers', () => {
  const rows = leaderboardFixture().models
  it('names the cost of each kind of model', () => {
    expect(rows.map(costClass)).toEqual(['local', 'paid', 'free', 'local'])
    expect(costClass({ where: 'subscription', free: false })).toBe('plan')
  })
  it('filters on every field and treats empty as any', () => {
    const none = { where: '', cost: '', group: '', runtime: '', used: false, q: '' }
    expect(filterRows(rows, none)).toHaveLength(4)
    expect(filterRows(rows, { ...none, where: 'cloud' }).map(r => r.key)).toEqual(['haiku', 'kimi'])
    expect(filterRows(rows, { ...none, cost: 'free' }).map(r => r.key)).toEqual(['kimi'])
    expect(filterRows(rows, { ...none, group: 'none' }).map(r => r.key)).toEqual(['idle'])
    expect(filterRows(rows, { ...none, group: 'large' }).map(r => r.key)).toEqual(['kimi'])
    expect(filterRows(rows, { ...none, runtime: 'llama-server' }).map(r => r.key)).toEqual(['qwen', 'haiku', 'kimi', 'idle'])
    expect(filterRows(rows, { ...none, runtime: 'nope' })).toEqual([])
    expect(filterRows(rows, { ...none, used: true }).map(r => r.key)).toEqual(['qwen', 'haiku', 'kimi'])
    expect(filterRows(rows, { ...none, q: ' CLAUDE ' }).map(r => r.key)).toEqual(['haiku'])
  })
  it('writes the evals and the finding in words', () => {
    expect(evalsWords(rows[1].evals)).toBe('3 better, 1 worse')
    expect(evalsWords(rows[0].evals)).toBe('baseline')
    expect(evalsWords({ better: 1, worse: 0, same: 0, baseline: 1, verdict: 'better', net: 1, experiments: [] })).toBe('1 better, baseline in 1')
    expect(evalsWords(rows[3].evals)).toBe('')
    expect(leaderboardFinding(rows, 30)).toBe('haiku was called most in the last 30 days: 200 calls of 330. 3 of 4 models were used, and the cloud ones cost $0.35.')
    expect(leaderboardFinding([rows[3]], 7)).toBe('No model was called in the last 7 days.')
  })
})

describe('turnBox', () => {
  it('moves a box with its picture turned clockwise by quarter turns, and back after four', () => {
    const b: [number, number, number, number] = [10, 20, 30, 60] // in a 200 x 100 picture
    expect(turnBox(b, 200, 100, 0)).toEqual(b)
    expect(turnBox(b, 200, 100, 1)).toEqual([40, 10, 80, 30]) // 100 x 200 once turned
    expect(turnBox(b, 200, 100, 2)).toEqual([170, 40, 190, 80])
    expect(turnBox(b, 200, 100, 3)).toEqual([20, 170, 60, 190])
    expect(turnBox(b, 200, 100, 5)).toEqual(turnBox(b, 200, 100, 1))
    expect(turnBox(b, 200, 100, -1)).toEqual(turnBox(b, 200, 100, 3))
  })
})
