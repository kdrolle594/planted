import { getCrop, getStage } from '../../content/catalog'
import { href } from '../../shell/routes'
import type { TodayItem } from '../../shell/today'
import { advise } from './advice'
import { effectiveRange, pickRecords } from './learnedRange'
import type { FruitPhoto, TrackedFruit } from './types'

const PRIORITY = { 'pick-today': 10, 'check-now': 20, 'check-instead': 30 } as const

/** 'papaya (by the fence)' or 'papaya' */
export function fruitLabel(cropName: string, name?: string): string {
  const crop = cropName.toLowerCase()
  return name ? `${crop} (${name})` : crop
}

/** Oldest first: by photo date, then by when it was saved. */
export function comparePhotos(a: FruitPhoto, b: FruitPhoto): number {
  return a.takenOn.localeCompare(b.takenOn) || (a.addedAt ?? '').localeCompare(b.addedAt ?? '')
}

/** The latest photo: newest date; on the same date, the one saved last. */
export function latestPhoto(photos: FruitPhoto[]): FruitPhoto | undefined {
  let latest: FruitPhoto | undefined
  for (const p of photos) if (!latest || comparePhotos(p, latest) >= 0) latest = p
  return latest
}

export function fruitTodayItems(fruits: TrackedFruit[], photos: FruitPhoto[], today: string): TodayItem[] {
  const records = pickRecords(fruits, photos)
  const items: Array<TodayItem & { createdAt: string }> = []
  for (const fruit of fruits) {
    if (fruit.pickedOn) continue
    const crop = getCrop(fruit.cropId)
    const last = latestPhoto(photos.filter(p => p.fruitId === fruit.id))
    const stage = last && getStage(fruit.cropId, last.stageId)
    if (!crop || !last || !stage) continue

    const advice = advise(stage, effectiveRange(crop, stage, records).range, last.takenOn, today)
    const label = fruitLabel(crop.name, fruit.name)
    let text: string
    if (advice.kind === 'pick-today') text = `Pick ${label} — ready to pick`
    else if (advice.kind === 'check-now') text = `Check ${label} — may be ready to pick`
    else if (advice.kind === 'check-instead' && advice.date <= today) text = `Check ${label} — ${advice.short}`
    else continue

    items.push({ id: `fruit:${fruit.id}`, text, href: href({ name: 'fruit', id: fruit.id }), priority: PRIORITY[advice.kind], createdAt: fruit.createdAt })
  }
  items.sort((a, b) => a.priority - b.priority || a.createdAt.localeCompare(b.createdAt))
  return items.map(({ createdAt: _createdAt, ...item }) => item)
}
