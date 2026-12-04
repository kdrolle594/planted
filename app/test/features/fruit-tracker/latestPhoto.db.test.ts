import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { db } from '../../../src/db'
import { todayLocal } from '../../../src/lib/dates'
import { addPhoto, createTrackedFruit } from '../../../src/features/fruit-tracker/store'
import { fruitTodayItems, latestPhoto } from '../../../src/features/fruit-tracker/today'

const photo = () => ({ blob: new Blob([new Uint8Array([1])]), width: 1, height: 1 })

beforeEach(async () => {
  await db.delete()
  await db.open()
})
afterEach(() => vi.restoreAllMocks())

it('same-day re-photo: the photo saved last counts, whatever order the database returns', async () => {
  // Make the newer photo's id sort first, as random UUIDs often will.
  const ids = ['ffffffff-0000-4000-8000-000000000001', 'ffffffff-0000-4000-8000-000000000002', '00000000-0000-4000-8000-000000000003']
  vi.spyOn(crypto, 'randomUUID').mockImplementation(() => ids.shift() as `${string}-${string}-${string}-${string}-${string}`)
  const today = todayLocal()
  const id = await createTrackedFruit({ cropId: 'papaya', stageId: 'young_green', photo: photo(), takenOn: today })
  await new Promise(r => setTimeout(r, 5))
  await addPhoto(id, { stageId: 'mature_green', photo: photo(), takenOn: today })

  const fruits = await db.trackedFruits.toArray()
  const photos = await db.fruitPhotos.toArray()
  expect(photos[0].stageId).toBe('mature_green') // the database returns the newer one first
  expect(latestPhoto(photos)?.stageId).toBe('mature_green')
  expect(fruitTodayItems(fruits, photos, today).map(i => i.text)).toEqual(['Pick papaya — ready to pick'])
})
