import type { Crop, FruitStage, Range } from '../../content/types'
import { daysBetween } from '../../lib/dates'
import type { FruitPhoto, TrackedFruit } from './types'

/** "Stage X was seen on this fruit, and it was picked N days later." */
export interface PickRecord {
  fruitId: string
  cropId: string
  stageId: string
  days: number
}

/** Picked fruit needed before a stage's range comes from the user's own trees. */
export const MIN_PICKS = 5

export function pickRecords(fruits: TrackedFruit[], photos: FruitPhoto[]): PickRecord[] {
  const records: PickRecord[] = []
  for (const fruit of fruits) {
    if (!fruit.pickedOn) continue
    const earliest = new Map<string, FruitPhoto>()
    for (const p of photos) {
      if (p.fruitId !== fruit.id) continue
      const seen = earliest.get(p.stageId)
      if (!seen || p.takenOn < seen.takenOn) earliest.set(p.stageId, p)
    }
    for (const [stageId, p] of earliest) {
      records.push({ fruitId: fruit.id, cropId: fruit.cropId, stageId, days: daysBetween(p.takenOn, fruit.pickedOn) })
    }
  }
  return records
}

/** The middle 80% of the user's own records (nearest rank), or null under MIN_PICKS. */
export function learnedRange(records: PickRecord[], cropId: string, stageId: string): { range: Range; count: number } | null {
  const days = records.filter(r => r.cropId === cropId && r.stageId === stageId).map(r => r.days).sort((a, b) => a - b)
  const n = days.length
  if (n < MIN_PICKS) return null
  return { range: [days[Math.ceil(0.1 * n) - 1], days[Math.ceil(0.9 * n) - 1]], count: n }
}

export function effectiveRange(crop: Crop, stage: FruitStage, records: PickRecord[]): { range: Range; fromYourTrees: boolean; count: number } {
  const learned = learnedRange(records, crop.id, stage.id)
  if (learned) return { ...learned, fromYourTrees: true }
  const count = records.filter(r => r.cropId === crop.id && r.stageId === stage.id).length
  return { range: stage.daysToPick, fromYourTrees: false, count }
}
