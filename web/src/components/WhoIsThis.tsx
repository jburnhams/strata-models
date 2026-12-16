// "Who is this?": drop in any picture and see who in it the face store knows. Nothing is saved; it only looks the faces up among the
// confirmed ones (POST /api/faces/identify), so a picture from outside every app can be named.
import { useEffect, useMemo, useState } from 'react'
import { BoxList, BoxedPicture, Button, EmptyState, FileButton, TextLink, useAsyncAction, useBoxes, type PictureBox } from 'strata-react'
import { facesApi, type Identified } from '../faces'

const who = (p: Identified['faces'][number]['people']) => (p.length ? `${p[0].name ?? `Person ${p[0].identity_id}`} (${p[0].votes})` : 'Nobody I know')

function Result({ url, found }: { url: string; found: Identified }) {
  const state = useBoxes(null)
  const boxes: PictureBox[] = found.faces.flatMap((f, i) => {
    if (!f.box) return []
    const [x0, y0, x1, y1] = f.box
    return [{ id: String(i), label: who(f.people), x: x0, y: y0, w: x1 - x0, h: y1 - y0, tone: f.people.length ? ('success' as const) : ('neutral' as const) }]
  })
  return (
    <div className="grid gap-4 md:grid-cols-[1fr_16rem]">
      <BoxedPicture label="The picture" src={url} alt="" missing="Cannot show this picture" of={{ w: found.width ?? 1, h: found.height ?? 1 }} boxes={boxes} state={state} boxesLabel="Faces in this picture" maxHeight="60svh" />
      <div className="grid content-start gap-3">
        <BoxList label="Faces in this picture" boxes={boxes} state={state} />
        {found.faces.map((f, i) => f.people.length > 1 && (
          <p key={i} className="text-sm text-muted-foreground">Face {i + 1} also looks like {f.people.slice(1).map(p => p.name ?? `person ${p.identity_id}`).join(', ')}.</p>
        ))}
      </div>
    </div>
  )
}

export function WhoIsThis() {
  const [url, setUrl] = useState<string | null>(null)
  const [found, setFound] = useState<Identified | null>(null)
  useEffect(() => () => { if (url) URL.revokeObjectURL(url) }, [url])
  const look = useAsyncAction(async (file: File) => {
    const r = await facesApi.identify(file)
    setUrl(URL.createObjectURL(file))
    setFound(r)
  })
  const busy = look.phase === 'pending'
  const help = useMemo(() => 'A face counts as someone when its nearest confirmed faces are theirs. The number is how many of them.', [])
  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center gap-3">
        <FileButton accept={['image/*']} onFiles={fs => fs[0] && look.run(fs[0])} disabled={busy}>{busy ? 'Looking…' : 'Choose a picture'}</FileButton>
        {found && <Button variant="ghost" onClick={() => { setFound(null); setUrl(null) }}>Clear</Button>}
        <span className="text-sm text-muted-foreground">{help}</span>
      </div>
      {look.error && <p role="alert" className="text-sm text-destructive">{look.error}</p>}
      {found && url ? (found.faces.length ? <Result url={url} found={found} /> : <EmptyState title="No face found in that picture">Try a larger or sharper one.</EmptyState>) : !busy && <EmptyState title="Pick a picture">Any picture works, it does not need to be in an app. <TextLink to="/faces?tab=people">See who is named</TextLink>.</EmptyState>}
    </div>
  )
}
