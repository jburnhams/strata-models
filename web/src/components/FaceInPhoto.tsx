// One question: "Where is this face, and who is beside it?" A face opened from a grid lands zoomed on that face in its photo (strata-react's
// BoxedPicture, which every app that shows a face uses), with every face the photo holds outlined and listed beside it by the person's name,
// so choosing one in the list or the picture moves to it. The photo is the service's kept 1600 px copy: an app's original may be on another
// machine, and the copy is what is shown when it is not.
import { useQueryClient } from '@tanstack/react-query'
import { BoxList, BoxedPicture, Button, DataView, EmptyState, ThumbnailSkeleton, format, useAsyncAction, useBoxes, useLoad, type PictureBox } from 'strata-react'
import { facesApi, personName, turnBox, type FaceImage, type Person } from '../faces'
import { SimilarFaces } from './SimilarFaces'

function boxesOf(img: FaceImage, names: Map<number, Person>): PictureBox[] {
  return img.faces
    .filter(f => f.status !== 'rejected' || f.identity_id !== null) // a "not a face" decision is not drawn
    .map(f => {
      const [x0, y0, x1, y1] = turnBox(f.box, img.width ?? 1, img.height ?? 1, img.rotation ?? 0) // the picture shown is the upright one; the stored boxes are not
      const who = f.status === 'confirmed' && f.identity_id !== null ? personName(names.get(f.identity_id), f.identity_id) : 'Not named yet'
      return { id: String(f.id), label: who, x: x0, y: y0, w: x1 - x0, h: y1 - y0, tone: f.status === 'confirmed' ? 'success' : 'neutral' }
    })
}

function Photo({ img, faceId, names }: { img: FaceImage; faceId: number; names: Map<number, Person> }) {
  const qc = useQueryClient()
  const state = useBoxes(String(faceId))
  const boxes = boxesOf(img, names)
  const taken = img.taken_at ? format.dateTime(new Date(img.taken_at * 1000)) : null
  const label = `Photo from ${img.app}${taken ? `, ${taken}` : ''}`
  const turns = img.rotation ?? 0
  const sideways = turns % 2 === 1
  const turn = useAsyncAction(async (by: number) => { await facesApi.setImageRotation(img.id, (turns + by) % 4); await qc.invalidateQueries({ queryKey: ['faces'] }) }, { settleMs: 0 }) // one turn at a time, from the rotation on show
  const busy = turn.phase === 'pending'
  return (
    <div className="grid gap-4 md:grid-cols-[1fr_14rem]">
      <BoxedPicture label={label} src={img.medium ? facesApi.pictureUrl(img.id, turns) : null} alt="" missing="No copy of this photo is kept" of={sideways ? { w: img.height ?? 1, h: img.width ?? 1 } : { w: img.width ?? 1, h: img.height ?? 1 }} boxes={boxes} state={state} boxesLabel="Faces in this photo" maxHeight="60svh" />
      <div className="grid content-start gap-3">
        <BoxList label="Faces in this photo" boxes={boxes} state={state} />
        <div className="flex gap-2" role="group" aria-label="Turn the photo">
          <Button variant="secondary" disabled={busy} onClick={() => turn.run(3)}>Turn left</Button>
          <Button variant="secondary" disabled={busy} onClick={() => turn.run(1)}>Turn right</Button>
        </div>
        {turn.error && <p role="alert" className="type-body-sm text-destructive">{turn.error}</p>}
      </div>
    </div>
  )
}

export function FaceInPhoto({
  faceId,
  names,
  people,
  source = '',
}: {
  faceId: number
  names: Map<number, Person>
  people?: Person[]
  source?: string
}) {
  const load = useLoad({ queryKey: ['faces', 'photo-of', faceId], queryFn: async () => facesApi.image((await facesApi.face(faceId)).image_id) })
  const allPeople = people ?? [...names.values()]
  return (
    <div className="grid gap-6">
      <DataView state={load} isEmpty={img => !img.width || !img.height} skeleton={<ThumbnailSkeleton aspect={1.5} className="w-full" />} empty={<EmptyState title="This photo's size is not known">An app indexed it without its size, so its faces cannot be placed on it.</EmptyState>}>
        {img => <Photo key={`${faceId}-${img.rotation ?? 0}`} img={img} faceId={faceId} names={names} />}
      </DataView>
      <SimilarFaces key={faceId} faceId={faceId} people={allPeople} names={names} source={source} />
    </div>
  )
}
