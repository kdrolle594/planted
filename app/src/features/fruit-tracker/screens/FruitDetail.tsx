import { useState } from 'react'
import { getCrop, getStage } from '../../../content/catalog'
import { parseLocal } from '../../../lib/dates'
import { href } from '../../../shell/routes'
import { pickRecords } from '../learnedRange'
import { fruitLabel, latestPhoto } from '../today'
import { askToKeepData, fruitAdvice, messageFor, photosOf, usePhotoUrl, useFruitData } from '../data'
import { addPhoto, setPhotoStage, setPicked, type PhotoInput } from '../store'
import type { FruitPhoto } from '../types'
import AdviceCard from '../ui/AdviceCard'
import PhotoField from '../ui/PhotoField'
import StagePicker from '../ui/StagePicker'

const longDate = (d: string) => parseLocal(d).toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric' })

function TimelinePhoto({ photo, cropId }: { photo: FruitPhoto; cropId: string }) {
  const url = usePhotoUrl(photo.blob)
  return (
    <li className="timeline-item">
      {url && <img src={url} alt="" />}
      <span>
        <strong>{longDate(photo.takenOn)}</strong>
        <span className="muted"> · {getStage(cropId, photo.stageId)?.name ?? 'stage no longer listed'}</span>
      </span>
    </li>
  )
}

function AddPhotoForm({ fruitId, cropId, lastStageId, today, onDone }: { fruitId: string; cropId: string; lastStageId: string; today: string; onDone(): void }) {
  const crop = getCrop(cropId)!
  const [photo, setPhoto] = useState<PhotoInput>()
  const [stageId, setStageId] = useState(getStage(cropId, lastStageId) ? lastStageId : undefined)
  const [takenOn, setTakenOn] = useState(today)
  const [error, setError] = useState<string>()
  return (
    <section className="panel" aria-label="Add photo">
      <PhotoField value={photo} onChange={setPhoto} />
      <h3>What stage is it at now?</h3>
      <StagePicker crop={crop} value={stageId} onChange={setStageId} />
      <label htmlFor="add-date">Photo date</label>
      <input id="add-date" type="date" max={today} value={takenOn} onChange={e => setTakenOn(e.target.value)} />
      {error && <p className="error" role="alert">{error}</p>}
      <div className="row">
        <button onClick={onDone}>Cancel</button>
        <button
          className="primary" disabled={!photo || !stageId}
          onClick={async () => {
            try {
              await addPhoto(fruitId, { stageId: stageId!, photo: photo!, takenOn })
              askToKeepData()
              onDone()
            } catch (e) { setError(messageFor(e)) }
          }}
        >Save photo</button>
      </div>
    </section>
  )
}

export default function FruitDetail({ id, today }: { id: string; today: string }) {
  const data = useFruitData()
  const [adding, setAdding] = useState(false)
  const [pickDate, setPickDate] = useState(today)
  const [error, setError] = useState<string>()
  if (!data) return null
  const fruit = data.fruits.find(f => f.id === id)
  if (!fruit) return <p>That fruit no longer exists. <a href={href({ name: 'fruits' })}>Back to Fruit tracker</a></p>

  const crop = getCrop(fruit.cropId)
  const photos = photosOf(data, id)
  const last = latestPhoto(photos)
  const advice = last && fruitAdvice(fruit.cropId, last.stageId, last.takenOn, today, pickRecords(data.fruits, data.photos))
  const newestFirst = [...photos].reverse().sort((a, b) => b.takenOn.localeCompare(a.takenOn))

  return (
    <>
      <h2 className="fruit-title">{fruitLabel(crop?.name ?? fruit.cropId, fruit.name)}</h2>

      {fruit.pickedOn ? (
        <div className="advice">
          <p className="advice-title">Picked on {longDate(fruit.pickedOn)}</p>
          <button onClick={() => setPicked(id, null).catch(e => setError(messageFor(e)))}>Undo picked</button>
        </div>
      ) : advice ? (
        <AdviceCard cropName={advice.crop.name} stage={advice.stage} advice={advice.advice} today={today} learnedFrom={advice.learnedFrom} />
      ) : crop && last ? (
        <section className="panel">
          <p className="error">Stage no longer listed — choose again</p>
          <StagePicker crop={crop} onChange={s => setPhotoStage(last.id, s).catch(e => setError(messageFor(e)))} />
        </section>
      ) : (
        <p className="error">This fruit is no longer in the list. <a href={href({ name: 'fruit-edit', id })}>Choose the fruit again</a></p>
      )}

      {error && <p className="error" role="alert">{error}</p>}

      {!fruit.pickedOn && crop && last && (
        adding ? (
          <AddPhotoForm fruitId={id} cropId={fruit.cropId} lastStageId={last.stageId} today={today} onDone={() => setAdding(false)} />
        ) : (
          <div className="actions">
            <button className="primary wide" onClick={() => setAdding(true)}>Add photo</button>
            <div className="pick-row">
              <label htmlFor="pick-date" className="visually-hidden">Pick date</label>
              <input id="pick-date" type="date" max={today} value={pickDate} onChange={e => setPickDate(e.target.value)} />
              <button onClick={() => setPicked(id, pickDate).then(() => setError(undefined), e => setError(messageFor(e)))}>Mark picked</button>
            </div>
          </div>
        )
      )}

      <h2>Photos</h2>
      <ul className="plain-list">
        {newestFirst.map(p => <TimelinePhoto key={p.id} photo={p} cropId={fruit.cropId} />)}
      </ul>

      <a className="button wide edit-link" href={href({ name: 'fruit-edit', id })}>Edit</a>
    </>
  )
}
