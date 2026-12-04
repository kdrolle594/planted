import { describe, expect, it } from 'vitest'
import { fruitLabel, fruitTodayItems } from '../../../src/features/fruit-tracker/today'
import type { FruitPhoto, TrackedFruit } from '../../../src/features/fruit-tracker/types'

const blob = new Blob([])
const fruit = (id: string, cropId: string, extra: Partial<TrackedFruit> = {}): TrackedFruit =>
  ({ id, cropId, createdAt: `2026-12-01T0${id.length}:00:00.000Z`, ...extra })
const photo = (fruitId: string, stageId: string, takenOn: string, id = `${fruitId}-${stageId}-${takenOn}`): FruitPhoto =>
  ({ id, fruitId, stageId, takenOn, blob, width: 1, height: 1 })

describe('fruitLabel', () => {
  it('lower-cases the crop and adds the name', () => {
    expect(fruitLabel('Papaya', 'by the fence')).toBe('papaya (by the fence)')
    expect(fruitLabel('Papaya')).toBe('papaya')
  })
})

describe('fruitTodayItems', () => {
  it('come-back date reached: check now', () => {
    const items = fruitTodayItems([fruit('a', 'papaya', { name: 'by the fence' })], [photo('a', 'full_size_green', '2026-12-01')], '2026-12-20')
    expect(items).toEqual([{ id: 'fruit:a', text: 'Check papaya (by the fence) — may be ready to pick', href: '#/fruits/a', priority: 20 }])
  })

  it('still growing: no item', () => {
    expect(fruitTodayItems([fruit('a', 'papaya')], [photo('a', 'full_size_green', '2026-12-01')], '2026-12-02')).toEqual([])
  })

  it('ready stage: pick today', () => {
    const items = fruitTodayItems([fruit('a', 'papaya')], [photo('a', 'mature_green', '2026-12-01')], '2026-12-01')
    expect(items).toEqual([{ id: 'fruit:a', text: 'Pick papaya — ready to pick', href: '#/fruits/a', priority: 10 }])
  })

  it('sapodilla full size: scratch test from a week after the photo', () => {
    const f = [fruit('s', 'sapodilla')]
    const p = [photo('s', 'full_size', '2026-12-01')]
    expect(fruitTodayItems(f, p, '2026-12-07')).toEqual([])
    expect(fruitTodayItems(f, p, '2026-12-08')).toEqual([{ id: 'fruit:s', text: 'Check sapodilla — do the scratch test', href: '#/fruits/s', priority: 30 }])
  })

  it('uses the latest photo', () => {
    const items = fruitTodayItems([fruit('a', 'papaya')], [photo('a', 'mature_green', '2026-12-01'), photo('a', 'full_size_green', '2026-12-03')], '2026-12-04')
    expect(items).toEqual([])
  })

  it('same-day photos: the one added last wins', () => {
    const items = fruitTodayItems([fruit('a', 'papaya')], [photo('a', 'full_size_green', '2026-12-04', 'p1'), photo('a', 'mature_green', '2026-12-04', 'p2')], '2026-12-04')
    expect(items.map(i => i.priority)).toEqual([10])
  })

  it('picked fruit, unknown crops and stages give nothing and do not throw', () => {
    const items = fruitTodayItems(
      [fruit('a', 'papaya', { pickedOn: '2026-12-02' }), fruit('b', 'kiwi'), fruit('c', 'papaya'), fruit('d', 'papaya')],
      [photo('a', 'mature_green', '2026-12-01'), photo('b', 'young', '2026-12-01'), photo('c', 'gone', '2026-12-01')],
      '2026-12-20',
    )
    expect(items).toEqual([])
  })

  it('learns from picked papayas', () => {
    // five papayas picked 2 days after full_size_green → learned range [2, 2]; a new one photographed 12-10 is due 12-12
    const picked = [1, 2, 3, 4, 5].map(i => fruit(`p${i}`, 'papaya', { pickedOn: '2026-12-03' }))
    const pickedPhotos = picked.map(f => photo(f.id, 'full_size_green', '2026-12-01'))
    const fresh = fruit('n', 'papaya')
    const items = fruitTodayItems([...picked, fresh], [...pickedPhotos, photo('n', 'full_size_green', '2026-12-10')], '2026-12-12')
    expect(items.map(i => i.id)).toEqual(['fruit:n'])
  })

  it('orders pick-today first, then by when the fruit was added', () => {
    const items = fruitTodayItems(
      [fruit('aaa', 'papaya'), fruit('b', 'papaya'), fruit('cc', 'papaya')],
      [photo('aaa', 'full_size_green', '2026-11-01'), photo('b', 'full_size_green', '2026-11-01'), photo('cc', 'mature_green', '2026-12-01')],
      '2026-12-04',
    )
    expect(items.map(i => i.id)).toEqual(['fruit:cc', 'fruit:b', 'fruit:aaa'])
  })
})
