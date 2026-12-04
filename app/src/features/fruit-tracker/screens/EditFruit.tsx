import { useState } from 'react'
import { getCrop, getStage } from '../../../content/catalog'
import { href } from '../../../shell/routes'
import { messageFor, photosOf, usePhotoUrl, useFruitData } from '../data'
import { changeCrop, deleteFruit, deletePhoto, renameFruit, setPhotoStage } from '../store'
import type { FruitPhoto } from '../types'
import { comparePhotos } from '../today'
import CropPicker from '../ui/CropPicker'
import StagePicker from '../ui/StagePicker'

function PhotoEditor({ photo, cropId, onError }: { photo: FruitPhoto; cropId: string; onError(m: string): void }) {
  const url = usePhotoUrl(photo.blob)
  const crop = getCrop(cropId)
  return (
    <li className="panel">
      <div className="timeline-item">
        {url && <img src={url} alt="" />}
        <strong>{photo.takenOn}</strong>
      </div>
      {crop && <StagePicker crop={crop} value={photo.stageId} onChange={s => setPhotoStage(photo.id, s).catch(e => onError(messageFor(e)))} />}
      <button className="danger" onClick={() => deletePhoto(photo.id).catch(e => onError(messageFor(e)))}>Delete this photo</button>
    </li>
  )
}

function ChangeFruit({ fruitId, photos, onDone, onError }: { fruitId: string; photos: FruitPhoto[]; onDone(): void; onError(m: string): void }) {
  const [cropId, setCropId] = useState<string>()
  const [stages, setStages] = useState<Record<string, string>>({})
  const crop = cropId ? getCrop(cropId) : undefined
  return (
    <section className="panel" aria-label="Change fruit">
      <CropPicker value={cropId} onChange={id => { setCropId(id); setStages({}) }} />
      {crop && photos.map(p => (
        <div key={p.id}>
          <h3>Stage in the photo from {p.takenOn}</h3>
          <StagePicker crop={crop} value={stages[p.id]} onChange={s => setStages({ ...stages, [p.id]: s })} />
        </div>
      ))}
      <div className="row">
        <button onClick={onDone}>Cancel</button>
        <button
          className="primary" disabled={!crop || photos.some(p => !stages[p.id])}
          onClick={() => changeCrop(fruitId, cropId!, stages).then(onDone, e => onError(messageFor(e)))}
        >Save fruit</button>
      </div>
    </section>
  )
}

export default function EditFruit({ id }: { id: string }) {
  const data = useFruitData()
  const [name, setName] = useState<string>()
  const [changing, setChanging] = useState(false)
  const [error, setError] = useState<string>()
  if (!data) return null
  const fruit = data.fruits.find(f => f.id === id)
  if (!fruit) return <p>That fruit no longer exists. <a href={href({ name: 'fruits' })}>Back to Fruit tracker</a></p>
  const photos = photosOf(data, id).sort((a, b) => comparePhotos(b, a))
  const crop = getCrop(fruit.cropId)
  const anyStale = photos.some(p => !getStage(fruit.cropId, p.stageId))

  return (
    <>
      <h2>Name</h2>
      <label htmlFor="rename" className="visually-hidden">Short name</label>
      <input id="rename" type="text" placeholder="e.g. by the fence, lowest" value={name ?? fruit.name ?? ''} onChange={e => setName(e.target.value)} />
      <button className="wide" disabled={name === undefined} onClick={() => renameFruit(id, name ?? '').then(() => setName(undefined), e => setError(messageFor(e)))}>Save name</button>

      <h2>Fruit: {crop?.name ?? 'no longer in the list'}</h2>
      {changing || !crop
        ? <ChangeFruit fruitId={id} photos={photos} onDone={() => setChanging(false)} onError={setError} />
        : <button className="wide" onClick={() => setChanging(true)}>Change fruit</button>}
      {anyStale && crop && <p className="error">Some photos have a stage that's no longer listed. Choose a stage for them below.</p>}

      {error && <p className="error" role="alert">{error}</p>}

      <h2>Photos</h2>
      <ul className="plain-list">
        {photos.map(p => <PhotoEditor key={p.id} photo={p} cropId={fruit.cropId} onError={setError} />)}
      </ul>

      <h2>Delete</h2>
      <button
        className="danger wide"
        onClick={async () => {
          if (!confirm('Delete this fruit and all its photos?')) return
          await deleteFruit(id)
          location.replace(href({ name: 'fruits' }))
        }}
      >Delete this fruit</button>
    </>
  )
}
