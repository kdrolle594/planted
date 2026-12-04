import { describe, expect, it } from 'vitest'
import { getCrop, getStage } from '../../../src/content/catalog'
import { addDays } from '../../../src/lib/dates'
import { effectiveRange, learnedRange, pickRecords } from '../../../src/features/fruit-tracker/learnedRange'
import type { FruitPhoto, TrackedFruit } from '../../../src/features/fruit-tracker/types'

const blob = new Blob([])
let n = 0
function picked(days: number, stageId = 'full_size_green', cropId = 'papaya'): { fruit: TrackedFruit; photo: FruitPhoto } {
  const id = `f${++n}`
  return {
    fruit: { id, cropId, createdAt: '2026-12-01T10:00:00.000Z', pickedOn: addDays('2026-12-01', days) },
    photo: { id: `p${n}`, fruitId: id, takenOn: '2026-12-01', stageId, blob, width: 1, height: 1 },
  }
}
const records = (items: ReturnType<typeof picked>[]) => pickRecords(items.map(i => i.fruit), items.map(i => i.photo))

describe('pickRecords', () => {
  it('one record per fruit and stage, from the earliest photo at that stage', () => {
    const fruit: TrackedFruit = { id: 'x', cropId: 'papaya', createdAt: '', pickedOn: '2026-12-15' }
    const photos: FruitPhoto[] = [
      { id: 'a', fruitId: 'x', takenOn: '2026-12-05', stageId: 'full_size_green', blob, width: 1, height: 1 },
      { id: 'b', fruitId: 'x', takenOn: '2026-12-01', stageId: 'full_size_green', blob, width: 1, height: 1 },
      { id: 'c', fruitId: 'x', takenOn: '2026-12-14', stageId: 'mature_green', blob, width: 1, height: 1 },
    ]
    expect(pickRecords([fruit], photos)).toEqual([
      { fruitId: 'x', cropId: 'papaya', stageId: 'full_size_green', days: 14 },
      { fruitId: 'x', cropId: 'papaya', stageId: 'mature_green', days: 1 },
    ])
  })
  it('unpicked fruit give no records', () => {
    const fruit: TrackedFruit = { id: 'y', cropId: 'papaya', createdAt: '' }
    const photo: FruitPhoto = { id: 'p', fruitId: 'y', takenOn: '2026-12-01', stageId: 'young_green', blob, width: 1, height: 1 }
    expect(pickRecords([fruit], [photo])).toEqual([])
  })
})

describe('learnedRange', () => {
  it('needs 5 picked fruit', () => {
    const recs = records([9, 14, 11, 20].map(d => picked(d)))
    expect(learnedRange(recs, 'papaya', 'full_size_green')).toBeNull()
    const crop = getCrop('papaya')!
    const stage = getStage('papaya', 'full_size_green')!
    expect(effectiveRange(crop, stage, recs)).toEqual({ range: stage.daysToPick, fromYourTrees: false, count: 4 })
  })
  it('5 picks: middle 80% by nearest rank', () => {
    const recs = records([9, 14, 11, 20, 12].map(d => picked(d)))
    expect(learnedRange(recs, 'papaya', 'full_size_green')).toEqual({ range: [9, 20], count: 5 })
    expect(effectiveRange(getCrop('papaya')!, getStage('papaya', 'full_size_green')!, recs))
      .toEqual({ range: [9, 20], fromYourTrees: true, count: 5 })
  })
  it('10 picks: drops the extremes', () => {
    const recs = records([1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(d => picked(d)))
    expect(learnedRange(recs, 'papaya', 'full_size_green')).toEqual({ range: [1, 9], count: 10 })
  })
  it('ignores other crops and stages', () => {
    const recs = records([
      ...[5, 6, 7, 8].map(d => picked(d)),
      picked(30, 'young_green'),
      picked(30, 'full_size_green', 'mango'),
    ])
    expect(learnedRange(recs, 'papaya', 'full_size_green')).toBeNull()
  })
})
