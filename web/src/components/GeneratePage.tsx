// One question: "Make me a picture of this." As simple as it can be: a prompt, Generate, and the picture, with sensible defaults (the role's
// model, FLUX.3 Klein; 1024x1024; a random seed; the model's own steps). Everything else is under Advanced, closed by default. Reference
// pictures are optional: a main picture (image 1, the one being edited, whose shape the result keeps) and up to nine more to take people,
// things or styles from (images 2-10; FLUX.3 Klein composites them, and edits are never prompt-expanded). Past pictures follow as a gallery.
import { useState, type FormEvent } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { Alert, AsyncButton, IconButton, FileButton, Button, Disclosure, Field, Input, NativeSelect, PageHeader, Textarea, Thumbnail, DataView, EmptyState, Skeleton, format, useAsyncAction, useLoad } from 'strata-react'
import { X } from 'lucide-react'
import { api, imagesApi, type GeneratedImage, type Job } from '../api'

export const SIZES = [
  { value: '', label: 'Automatic: square, or the main picture\'s shape' },
  { value: '1024x1024', label: 'Square, 1024 × 1024' },
  { value: '1216x832', label: 'Landscape, 1216 × 832' },
  { value: '832x1216', label: 'Portrait, 832 × 1216' },
  { value: '1344x768', label: 'Wide, 1344 × 768' },
  { value: '768x768', label: 'Small square, 768 × 768 (faster)' },
]

/** The most pictures a request takes (FLUX.3 Klein's limit, and the runtime's). */
export const MAX_REFS = 10

/** About a megapixel in the shape of a w x h picture, both sides multiples of 16 (what sd-cli needs) between 256 and 2048. */
export function sizeLike(w: number, h: number) {
  if (!(w > 0 && h > 0)) return '1024x1024'
  const side = (v: number) => Math.min(2048, Math.max(256, Math.round(v / 16) * 16))
  return `${side(Math.sqrt((1024 * 1024 * w) / h))}x${side(Math.sqrt((1024 * 1024 * h) / w))}`
}

/** The params of a request from the form: only what was set, so the model's own defaults apply to the rest. */
export function paramsOf(f: { prompt: string; size: string; seed: string; steps: string; guidance: string; refs: string[]; expand?: boolean }) {
  const [w, h] = f.size.split('x').map(Number)
  const p: Record<string, unknown> = { prompt: f.prompt.trim(), width: w, height: h }
  if (f.seed.trim()) p.seed = Number(f.seed)
  if (f.steps.trim()) p.steps = Number(f.steps)
  if (f.guidance.trim()) p.cfg_scale = Number(f.guidance)
  if (f.refs.length) p.ref_images = f.refs
  if (f.expand === false) p.upsample = false
  return p
}

function Result({ job }: { job: Job }) {
  const r = job.result as GeneratedImage
  return (
    <figure className="grid gap-2">
      <img src={imagesApi.fileUrl(r.path)} alt={String((job.params as { prompt?: string })?.prompt ?? 'Generated picture')} width={r.width} height={r.height} className="h-auto max-w-full rounded-surface" />
      <figcaption className="type-caption text-muted-foreground">{job.model} · {r.width} × {r.height} · seed {r.seed} · {format.decimal(r.seconds)} s{r.peak_vram_mb ? ` · ${format.decimal(r.peak_vram_mb / 1024)} GB VRAM at peak` : ''}{r.upsampled && !r.upsampled.error ? ` · prompt expanded by ${r.upsampled.model ?? 'the upsampler'}${r.upsampled.run_s ? ` in ${format.decimal(r.upsampled.run_s)} s` : ''}` : ''}</figcaption>
      {r.upsampled && (r.upsampled.error ? <p className="type-body-sm text-muted-foreground">{`Prompt used as typed: ${r.upsampled.error}`}</p> : <Disclosure summary="The prompt as expanded"><p className="type-body-sm whitespace-pre-wrap">{r.upsampled.prompt}</p></Disclosure>)}
    </figure>
  )
}

/** One picture of the request: its number as the prompt names it, and a way to take it out. */
function Picked({ path, index, onRemove, onSize }: { path: string; index: number; onRemove: () => void; onSize?: (w: number, h: number) => void }) {
  const name = index === 0 ? 'Image 1, the main picture' : `Image ${index + 1}`
  return (
    <li className="grid w-28 gap-1">
      <Thumbnail src={imagesApi.fileUrl(path)} alt={name} fit="contain" missing="Picture not found" onLoad={img => { onSize?.(img.naturalWidth, img.naturalHeight) }} />
      <div className="flex items-center justify-between gap-1">
        <span className="type-caption text-muted-foreground">{index === 0 ? 'Image 1 · main' : `Image ${index + 1}`}</span>
        <IconButton type="button" icon={X} label={`Remove ${name.toLowerCase()}`} size="sm" variant="ghost" onClick={onRemove} />
      </div>
    </li>
  )
}

function Gallery({ refresh }: { refresh: number }) {
  const load = useLoad({ queryKey: ['images', refresh], queryFn: () => imagesApi.list() })
  return (
    <section aria-labelledby="gallery" className="grid gap-3">
      <h2 id="gallery" className="type-heading">Earlier pictures</h2>
      <DataView state={load} isEmpty={p => p.items.length === 0} skeleton={<Skeleton className="h-40 w-full" />} empty={<EmptyState title="No pictures yet">Write a prompt above and press Generate.</EmptyState>}>
        {p => (
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            {p.items.map(i => (
              <li key={i.id} className="grid gap-1">
                <a href={imagesApi.fileUrl(i.path)} target="_blank" rel="noreferrer"><Thumbnail src={imagesApi.fileUrl(i.path)} alt={i.prompt} aspect={`${i.width}/${i.height}`} missing="Picture not found" /></a>
                <span className="type-caption text-muted-foreground line-clamp-2">{i.prompt}</span>
              </li>
            ))}
          </ul>
        )}
      </DataView>
    </section>
  )
}

export default function GeneratePage() {
  const qc = useQueryClient()
  const reg = useLoad({ queryKey: ['registry'], queryFn: api.registry })
  const models = reg.status === 'ready' ? reg.data.models.filter(m => m.roles.includes('image-generate')) : []
  const role = reg.status === 'ready' ? reg.data.roles.find(r => r.key === 'image-generate') : undefined
  const [prompt, setPrompt] = useState(''), [model, setModel] = useState(''), [size, setSize] = useState(''), [seed, setSeed] = useState(''), [steps, setSteps] = useState(''), [guidance, setGuidance] = useState('')
  const [expand, setExpand] = useState(true), [refs, setRefs] = useState<string[]>([]), [job, setJob] = useState<Job | null>(null), [n, setN] = useState(0)
  const [mainSize, setMainSize] = useState<string | null>(null) // the main picture's shape, once its thumbnail has loaded
  const shape = size || (refs.length && mainSize) || '1024x1024'
  const gen = useAsyncAction(async () => { const j = await imagesApi.generate(model || undefined, paramsOf({ prompt, size: shape, seed, steps, guidance, refs, expand }) as never); setJob(j); setN(k => k + 1); await qc.invalidateQueries({ queryKey: ['images'] }) })
  const send = async (files: File[]) => { const out: string[] = []; for (const f of files) out.push((await imagesApi.upload(f)).path); return out }
  // The main picture replaces image 1 (or becomes it); more pictures go after it, up to the limit. The same file again is the same path, whose
  // thumbnail does not load again, so its shape is kept.
  const setMain = useAsyncAction(async (files: File[]) => { const [p] = await send(files.slice(0, 1)); if (p !== refs[0]) setMainSize(null); setRefs(r => [p, ...r.slice(1)]) })
  const addMore = useAsyncAction(async (files: File[]) => { const out = await send(files.slice(0, MAX_REFS - refs.length)); setRefs(r => [...r, ...out]) })
  const remove = (i: number) => { if (i === 0) setMainSize(null); setRefs(r => r.filter((_, k) => k !== i)) }
  const uploadError = setMain.error || addMore.error
  const onSubmit = (e: FormEvent) => { e.preventDefault(); if (prompt.trim()) gen.run() }
  const chosen = models.find(m => m.key === (model || role?.model))
  return (
    <div className="grid gap-8">
      <PageHeader title="Generate" scope="Pictures from a prompt, or edits and composites of your own pictures, made on this machine's GPU" />
      <form onSubmit={onSubmit} className="grid max-w-3xl gap-4">
        <Field label="What should the picture show?"><Textarea rows={3} value={prompt} onChange={e => setPrompt(e.target.value)} placeholder="A hare running through frosty grass at dawn, low sun, 35 mm photo" /></Field>
        <div className="flex flex-wrap items-center gap-3">
          <AsyncButton type="submit" variant="default" disabled={!prompt.trim()} phase={gen.phase} error={gen.error} labels={{ idle: 'Generate', pending: 'Generating…', done: 'Generated' }} />
        </div>
        {gen.error && <Alert tone="danger" announce>{gen.error}</Alert>}
        <fieldset className="grid gap-3">
          <legend className="type-label">Your pictures (optional)</legend>
          <p className="type-body-sm text-muted-foreground">{refs.length ? `${format.count(refs.length, 'picture')} of ${MAX_REFS}. Name them in the prompt as image 1, image 2 and so on: "put the person from image 2 on the sofa in image 1". The result keeps image 1's shape.` : 'Add a main picture to edit it, and more pictures to take people, things or a style from.'}</p>
          {refs.length > 0 && <ul aria-label="Pictures to use" className="flex flex-wrap gap-3">{refs.map((p, i) => <Picked key={`${i}:${p}`} path={p} index={i} onRemove={() => remove(i)} onSize={i === 0 ? (w, h) => setMainSize(sizeLike(w, h)) : undefined} />)}</ul>}
          <div className="flex flex-wrap items-center gap-3">
            <FileButton accept={['image/png', 'image/jpeg', 'image/webp']} disabled={setMain.phase === 'pending'} onFiles={f => setMain.run(f)}>{refs.length ? 'Replace the main picture' : 'Add the main picture'}</FileButton>
            <FileButton accept={['image/png', 'image/jpeg', 'image/webp']} multiple disabled={!refs.length || refs.length >= MAX_REFS || addMore.phase === 'pending'} onFiles={f => addMore.run(f)}>Add more pictures</FileButton>
            {refs.length > 0 && <Button size="sm" variant="ghost" type="button" onClick={() => { setRefs([]); setMainSize(null) }}>Clear pictures</Button>}
          </div>
          {uploadError && <Alert tone="danger" announce title="Picture not added">{uploadError}</Alert>}
        </fieldset>
        <Disclosure summary="Advanced">
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Model" hint={chosen ? chosen.licence : undefined}><NativeSelect value={model} onChange={e => setModel(e.target.value)}><option value="">{role ? `Default (${role.model})` : 'Default'}</option>{models.map(m => <option key={m.key} value={m.key}>{m.name || m.key}</option>)}</NativeSelect></Field>
            <Field label="Size and shape" hint={!size && refs.length ? `Now ${shape.replace('x', ' × ')}.` : undefined}><NativeSelect value={size} onChange={e => setSize(e.target.value)}>{SIZES.map(s => <option key={s.value} value={s.value}>{s.label}</option>)}</NativeSelect></Field>
            <Field label="Seed" hint="Empty: a new picture every time. The same seed and prompt give the same picture."><Input inputMode="numeric" value={seed} onChange={e => setSeed(e.target.value)} /></Field>
            <Field label="Steps" hint={`Empty: the model's own (${String((chosen?.options as { steps?: number } | undefined)?.steps ?? '–')}). More is slower, rarely better.`}><Input inputMode="numeric" value={steps} onChange={e => setSteps(e.target.value)} /></Field>
            <Field label="Guidance" hint="Empty: the model's own. How closely to follow the prompt."><Input inputMode="decimal" value={guidance} onChange={e => setGuidance(e.target.value)} /></Field>
            {(chosen?.options as { upsample?: unknown } | undefined)?.upsample ? <label className="flex items-start gap-2 type-body-sm sm:col-span-2"><input type="checkbox" checked={expand} onChange={e => setExpand(e.target.checked)} className="mt-1" /><span>Expand the prompt into a detailed description first (a few seconds; what this model expects). Untick when the prompt is already a full description. Edits with your pictures are never expanded.</span></label> : null}
          </div>
        </Disclosure>
      </form>
      {job && <Result job={job} />}
      <Gallery refresh={n} />
    </div>
  )
}
