import { useState } from 'react'
import { getCrop } from '../../../content/catalog'
import { href } from '../../../shell/routes'
import { pickRecords } from '../learnedRange'
import { askToKeepData, fruitAdvice, messageFor, useFruitData } from '../data'
import { createTrackedFruit, type PhotoInput } from '../store'
import AdviceCard from '../ui/AdviceCard'
import CropPicker from '../ui/CropPicker'
import PhotoField from '../ui/PhotoField'
import StagePicker from '../ui/StagePicker'

export default function NewFruit({ today }: { today: string }) {
  const data = useFruitData()
  const [photo, setPhoto] = useState<PhotoInput>()
  const [cropId, setCropId] = useState<string>()
  const [stageId, setStageId] = useState<string>()
  const [name, setName] = useState('')
  const [takenOn, setTakenOn] = useState(today)
  const [error, setError] = useState<string>()
  const [saving, setSaving] = useState(false)

  const crop = cropId ? getCrop(cropId) : undefined
  const preview = crop && stageId && data ? fruitAdvice(crop.id, stageId, takenOn, today, pickRecords(data.fruits, data.photos)) : undefined

  async function save() {
    if (!photo || !cropId || !stageId) return
    setSaving(true)
    try {
      const id = await createTrackedFruit({ cropId, stageId, name, photo, takenOn })
      askToKeepData()
      location.replace(href({ name: 'fruit', id }))
    } catch (e) {
      setError(messageFor(e))
      setSaving(false)
    }
  }

  return (
    <>
      <h2>1. Photo</h2>
      <PhotoField value={photo} onChange={setPhoto} />

      <h2>2. Which fruit?</h2>
      <CropPicker value={cropId} onChange={id => { setCropId(id); setStageId(undefined) }} />

      {crop && (
        <>
          <h2>3. What stage is it at?</h2>
          <StagePicker crop={crop} value={stageId} onChange={setStageId} />
        </>
      )}

      <h2>4. Details</h2>
      <label htmlFor="fruit-name">Short name (optional)</label>
      <input id="fruit-name" type="text" placeholder="e.g. by the fence, lowest" value={name} onChange={e => setName(e.target.value)} />
      <label htmlFor="taken-on">Photo date</label>
      <input id="taken-on" type="date" max={today} value={takenOn} onChange={e => setTakenOn(e.target.value)} />

      {preview && <AdviceCard cropName={preview.crop.name} stage={preview.stage} advice={preview.advice} today={today} learnedFrom={preview.learnedFrom} />}
      {error && <p className="error" role="alert">{error}</p>}
      {!photo && <p className="muted">Add a photo, choose the fruit and its stage to save.</p>}
      <button className="primary wide save" disabled={!photo || !cropId || !stageId || saving} onClick={save}>Save</button>
    </>
  )
}
