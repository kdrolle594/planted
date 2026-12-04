import { useState } from 'react'
import { getCrop } from '../../../content/catalog'
import { href } from '../../../shell/routes'
import { buildExportZip, exportFileName } from '../exportRows'
import { pickRecords } from '../learnedRange'
import { adviceLines } from '../advice'
import { fruitLabel, latestPhoto } from '../today'
import { fruitAdvice, photosOf, usePhotoUrl, useFruitData, type FruitData } from '../data'
import type { TrackedFruit } from '../types'
import { parseLocal } from '../../../lib/dates'

function Row({ fruit, data, today }: { fruit: TrackedFruit; data: FruitData; today: string }) {
  const last = latestPhoto(photosOf(data, fruit.id))
  const url = usePhotoUrl(last?.blob)
  const crop = getCrop(fruit.cropId)
  const label = fruitLabel(crop?.name ?? fruit.cropId, fruit.name)
  let detail = 'Stage no longer listed — choose again'
  if (fruit.pickedOn) {
    detail = `Picked ${parseLocal(fruit.pickedOn).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })}`
  } else if (last) {
    const a = fruitAdvice(fruit.cropId, last.stageId, last.takenOn, today, pickRecords(data.fruits, data.photos))
    if (a) detail = adviceLines(a.crop.name, a.stage, a.advice, today).detail
  }
  return (
    <li>
      <a className="fruit-row" href={href({ name: 'fruit', id: fruit.id })}>
        {url ? <img src={url} alt="" /> : <span className="thumb-empty" />}
        <span>
          <span className="fruit-row-label">{label}</span>
          <span className="fruit-row-detail">{detail}</span>
        </span>
      </a>
    </li>
  )
}

function download(bytes: Uint8Array, name: string) {
  const url = URL.createObjectURL(new Blob([bytes as BlobPart], { type: 'application/zip' }))
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 10_000)
}

export default function FruitsHome({ today }: { today: string }) {
  const data = useFruitData()
  const [exporting, setExporting] = useState(false)
  if (!data) return null
  const growing = data.fruits.filter(f => !f.pickedOn)
  const picked = data.fruits.filter(f => f.pickedOn)
  return (
    <>
      <a className="button primary wide" href={href({ name: 'fruit-new' })}>Track a fruit</a>

      <section aria-labelledby="growing-heading">
        <h2 id="growing-heading">Growing</h2>
        {growing.length === 0
          ? <p className="muted">No fruit tracked yet. Tap “Track a fruit” and photograph one.</p>
          : <ul className="plain-list">{growing.map(f => <Row key={f.id} fruit={f} data={data} today={today} />)}</ul>}
      </section>

      {picked.length > 0 && (
        <details className="picked">
          <summary>Picked ({picked.length})</summary>
          <ul className="plain-list">{picked.map(f => <Row key={f.id} fruit={f} data={data} today={today} />)}</ul>
        </details>
      )}

      <section aria-labelledby="export-heading">
        <h2 id="export-heading">Your photos</h2>
        <p className="muted">Save all your fruit photos and their stages as one file. These become training data for the fruit model.</p>
        <button
          className="wide" disabled={data.photos.length === 0 || exporting}
          onClick={async () => {
            setExporting(true)
            try { download(await buildExportZip(data.fruits, data.photos), exportFileName(today)) } finally { setExporting(false) }
          }}
        >
          {data.photos.length === 0 ? 'No photos yet' : exporting ? 'Preparing…' : `Export photos (${data.photos.length})`}
        </button>
      </section>
    </>
  )
}
