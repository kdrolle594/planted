import { beforeEach, describe, expect, it } from 'vitest'
import { db } from '../../../src/db'
import { addDays, todayLocal } from '../../../src/lib/dates'
import {
  InputError, addPhoto, changeCrop, createTrackedFruit, deleteFruit, deletePhoto, renameFruit, setPhotoStage, setPicked,
} from '../../../src/features/fruit-tracker/store'

const photo = () => ({ blob: new Blob([new Uint8Array([1, 2, 3])], { type: 'image/jpeg' }), width: 3, height: 1 })
const today = todayLocal()
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/

async function newPapaya(takenOn = addDays(today, -10)) {
  return createTrackedFruit({ cropId: 'papaya', stageId: 'full_size_green', name: 'by the fence', photo: photo(), takenOn })
}

beforeEach(async () => {
  await db.delete()
  await db.open()
})

describe('createTrackedFruit', () => {
  it('saves the fruit and its first photo', async () => {
    const id = await newPapaya()
    expect(id).toMatch(UUID)
    const fruit = await db.trackedFruits.get(id)
    expect(fruit).toMatchObject({ id, cropId: 'papaya', name: 'by the fence' })
    expect(fruit?.pickedOn).toBeUndefined()
    const photos = await db.fruitPhotos.where('fruitId').equals(id).toArray()
    expect(photos).toHaveLength(1)
    expect(photos[0]).toMatchObject({ stageId: 'full_size_green', takenOn: addDays(today, -10), width: 3, height: 1 })
    expect(photos[0].id).toMatch(UUID)
  })

  it('rejects unknown crops and stages', async () => {
    await expect(createTrackedFruit({ cropId: 'kiwi', stageId: 'x', photo: photo(), takenOn: today })).rejects.toBeInstanceOf(InputError)
    await expect(createTrackedFruit({ cropId: 'papaya', stageId: 'x', photo: photo(), takenOn: today })).rejects.toBeInstanceOf(InputError)
  })

  it('rejects a future photo date or a malformed one', async () => {
    await expect(newPapaya(addDays(today, 1))).rejects.toThrow("The photo date can't be in the future.")
    await expect(newPapaya('12/04/2026')).rejects.toBeInstanceOf(InputError)
    expect(await db.trackedFruits.count()).toBe(0)
  })

  it('drops a blank name', async () => {
    const id = await createTrackedFruit({ cropId: 'papaya', stageId: 'young_green', name: '   ', photo: photo(), takenOn: today })
    expect((await db.trackedFruits.get(id))?.name).toBeUndefined()
  })
})

describe('addPhoto', () => {
  it('adds a dated photo', async () => {
    const id = await newPapaya()
    await addPhoto(id, { stageId: 'mature_green', photo: photo(), takenOn: today })
    expect(await db.fruitPhotos.where('fruitId').equals(id).count()).toBe(2)
  })
  it('refuses a picked fruit, an unknown fruit or a stage of another crop', async () => {
    const id = await newPapaya()
    await expect(addPhoto(id, { stageId: 'young', photo: photo(), takenOn: today })).rejects.toBeInstanceOf(InputError)
    await expect(addPhoto('nope', { stageId: 'young_green', photo: photo(), takenOn: today })).rejects.toBeInstanceOf(InputError)
    await setPicked(id, today)
    await expect(addPhoto(id, { stageId: 'mature_green', photo: photo(), takenOn: today })).rejects.toThrow('This fruit is already marked picked.')
  })
})

describe('setPicked', () => {
  it('records and clears the pick date', async () => {
    const id = await newPapaya()
    await setPicked(id, today)
    expect((await db.trackedFruits.get(id))?.pickedOn).toBe(today)
    await setPicked(id, null)
    expect((await db.trackedFruits.get(id))?.pickedOn).toBeUndefined()
  })
  it('refuses a date before the last photo, or in the future', async () => {
    const id = await newPapaya(addDays(today, -3))
    await expect(setPicked(id, addDays(today, -4))).rejects.toThrow("The pick date can't be before the last photo.")
    await expect(setPicked(id, addDays(today, 1))).rejects.toBeInstanceOf(InputError)
    expect((await db.trackedFruits.get(id))?.pickedOn).toBeUndefined()
  })
})

describe('editing', () => {
  it('changes a photo stage within the same crop only', async () => {
    const id = await newPapaya()
    const [p] = await db.fruitPhotos.where('fruitId').equals(id).toArray()
    await setPhotoStage(p.id, 'mature_green')
    expect((await db.fruitPhotos.get(p.id))?.stageId).toBe('mature_green')
    await expect(setPhotoStage(p.id, 'full_size')).rejects.toBeInstanceOf(InputError)
  })

  it('changes crop only with a valid new stage for every photo', async () => {
    const id = await newPapaya()
    await addPhoto(id, { stageId: 'mature_green', photo: photo(), takenOn: today })
    const photos = await db.fruitPhotos.where('fruitId').equals(id).toArray()
    await expect(changeCrop(id, 'mango', { [photos[0].id]: 'full_green' })).rejects.toBeInstanceOf(InputError)
    await expect(changeCrop(id, 'mango', { [photos[0].id]: 'full_green', [photos[1].id]: 'nope' })).rejects.toBeInstanceOf(InputError)
    expect((await db.trackedFruits.get(id))?.cropId).toBe('papaya')
    await changeCrop(id, 'mango', { [photos[0].id]: 'full_green', [photos[1].id]: 'mature' })
    expect((await db.trackedFruits.get(id))?.cropId).toBe('mango')
    expect((await db.fruitPhotos.get(photos[1].id))?.stageId).toBe('mature')
  })

  it('renames, and an empty name clears it', async () => {
    const id = await newPapaya()
    await renameFruit(id, '  big tree  ')
    expect((await db.trackedFruits.get(id))?.name).toBe('big tree')
    await renameFruit(id, '')
    expect((await db.trackedFruits.get(id))?.name).toBeUndefined()
  })
})

describe('deleting', () => {
  it("won't delete a fruit's only photo", async () => {
    const id = await newPapaya()
    const [p] = await db.fruitPhotos.where('fruitId').equals(id).toArray()
    await expect(deletePhoto(p.id)).rejects.toThrow('A tracked fruit needs at least one photo. Delete the fruit instead.')
    await addPhoto(id, { stageId: 'mature_green', photo: photo(), takenOn: today })
    await deletePhoto(p.id)
    expect(await db.fruitPhotos.where('fruitId').equals(id).count()).toBe(1)
  })
  it('deleting a fruit deletes its photos', async () => {
    const id = await newPapaya()
    const other = await newPapaya()
    await deleteFruit(id)
    expect(await db.trackedFruits.get(id)).toBeUndefined()
    expect(await db.fruitPhotos.where('fruitId').equals(id).count()).toBe(0)
    expect(await db.fruitPhotos.where('fruitId').equals(other).count()).toBe(1)
  })
})
