// Individual face photo page: shows the face zoomed in its full photo with everyone else beside it,
// plus the top-N selectable, paginated matching face photos across all people and untagged faces.
import { useParams } from 'react-router'
import { PageHeader, TextLink, useLoad } from 'strata-react'
import { facesApi, personName } from '../faces'
import { FaceInPhoto } from './FaceInPhoto'
import { faceTagLabel } from './SimilarFaces'
import { useSource, withSource } from './SourcePicker'

export default function FacePage() {
  const id = Number(useParams().id)
  const [source] = useSource()
  const faceLoad = useLoad({ queryKey: ['faces', 'face', id], queryFn: () => facesApi.face(id) })
  const peopleLoad = useLoad({ queryKey: ['faces', 'people', ''], queryFn: () => facesApi.people() })
  const people = peopleLoad.status === 'ready' ? peopleLoad.data : []
  const names = new Map(people.map(p => [p.id, p]))
  const face = faceLoad.status === 'ready' ? faceLoad.data : undefined
  const person = face?.identity_id != null ? names.get(face.identity_id) : undefined
  const title = face ? `Face ${face.id}` : 'Face photo'
  const statusText = face ? faceTagLabel(face, names) : null

  return (
    <div className="grid gap-8">
      <PageHeader
        title={title}
        scope={
          <span className="inline-flex flex-wrap items-center gap-2">
            <TextLink to={withSource('/faces', source)}>Every person</TextLink>
            {face?.identity_id != null && (
              <>
                <span aria-hidden>·</span>
                <TextLink to={withSource(`/faces/people/${face.identity_id}`, source)}>
                  {personName(person, face.identity_id)}
                </TextLink>
              </>
            )}
          </span>
        }
        finding={statusText ? { text: `Currently tagged as: ${statusText}.` } : undefined}
      />
      <FaceInPhoto key={`${id}-${source}`} faceId={id} names={names} people={people} source={source} />
    </div>
  )
}
