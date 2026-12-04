import { getCrop, getStage } from '../../content/catalog'
import { db } from '../../db'
import { todayLocal } from '../../lib/dates'
import type { FruitPhoto, TrackedFruit } from './types'

/** A problem with what the user entered. The message is shown to them as-is. */
export class InputError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'InputError'
  }
}

export interface PhotoInput { blob: Blob; width: number; height: number }

const DATE = /^\d{4}-\d{2}-\d{2}$/

function checkDate(date: string, what: 'photo' | 'pick'): void {
  if (!DATE.test(date)) throw new InputError(`Please choose a ${what} date.`)
  if (date > todayLocal()) throw new InputError(`The ${what} date can't be in the future.`)
}

function checkStage(cropId: string, stageId: string): void {
  if (!getCrop(cropId)) throw new InputError('Please choose a fruit from the list.')
  if (!getStage(cropId, stageId)) throw new InputError('Please choose a stage from the list.')
}

const cleanName = (name?: string) => name?.trim() || undefined

async function mustGetFruit(fruitId: string): Promise<TrackedFruit> {
  const fruit = await db.trackedFruits.get(fruitId)
  if (!fruit) throw new InputError('That fruit no longer exists.')
  return fruit
}

function newPhoto(fruitId: string, stageId: string, photo: PhotoInput, takenOn: string): FruitPhoto {
  return { id: crypto.randomUUID(), fruitId, stageId, takenOn, addedAt: new Date().toISOString(), blob: photo.blob, width: photo.width, height: photo.height }
}

export async function createTrackedFruit(i: { cropId: string; stageId: string; name?: string; photo: PhotoInput; takenOn: string }): Promise<string> {
  checkStage(i.cropId, i.stageId)
  checkDate(i.takenOn, 'photo')
  const fruit: TrackedFruit = { id: crypto.randomUUID(), cropId: i.cropId, createdAt: new Date().toISOString() }
  const name = cleanName(i.name)
  if (name) fruit.name = name
  await db.transaction('rw', db.trackedFruits, db.fruitPhotos, async () => {
    await db.trackedFruits.add(fruit)
    await db.fruitPhotos.add(newPhoto(fruit.id, i.stageId, i.photo, i.takenOn))
  })
  return fruit.id
}

export async function addPhoto(fruitId: string, i: { stageId: string; photo: PhotoInput; takenOn: string }): Promise<string> {
  const fruit = await mustGetFruit(fruitId)
  if (fruit.pickedOn) throw new InputError('This fruit is already marked picked.')
  checkStage(fruit.cropId, i.stageId)
  checkDate(i.takenOn, 'photo')
  const p = newPhoto(fruitId, i.stageId, i.photo, i.takenOn)
  await db.fruitPhotos.add(p)
  return p.id
}

export async function setPicked(fruitId: string, pickedOn: string | null): Promise<void> {
  await db.transaction('rw', db.trackedFruits, db.fruitPhotos, async () => {
    const fruit = await mustGetFruit(fruitId)
    if (pickedOn === null) {
      delete fruit.pickedOn
      await db.trackedFruits.put(fruit)
      return
    }
    checkDate(pickedOn, 'pick')
    const photos = await db.fruitPhotos.where('fruitId').equals(fruitId).toArray()
    const last = photos.reduce((max, p) => (p.takenOn > max ? p.takenOn : max), '')
    if (pickedOn < last) throw new InputError("The pick date can't be before the last photo.")
    await db.trackedFruits.update(fruitId, { pickedOn })
  })
}

export async function setPhotoStage(photoId: string, stageId: string): Promise<void> {
  const p = await db.fruitPhotos.get(photoId)
  if (!p) throw new InputError('That photo no longer exists.')
  const fruit = await mustGetFruit(p.fruitId)
  checkStage(fruit.cropId, stageId)
  await db.fruitPhotos.update(photoId, { stageId })
}

/** Switch a fruit to another crop. Every photo needs a stage from the new crop. */
export async function changeCrop(fruitId: string, cropId: string, stages: Record<string, string>): Promise<void> {
  await db.transaction('rw', db.trackedFruits, db.fruitPhotos, async () => {
    await mustGetFruit(fruitId)
    if (!getCrop(cropId)) throw new InputError('Please choose a fruit from the list.')
    const photos = await db.fruitPhotos.where('fruitId').equals(fruitId).toArray()
    for (const p of photos) {
      const stageId = stages[p.id]
      if (!stageId || !getStage(cropId, stageId)) throw new InputError('Please choose a stage for every photo.')
    }
    await db.trackedFruits.update(fruitId, { cropId })
    for (const p of photos) await db.fruitPhotos.update(p.id, { stageId: stages[p.id] })
  })
}

export async function renameFruit(fruitId: string, name: string): Promise<void> {
  const fruit = await mustGetFruit(fruitId)
  const clean = cleanName(name)
  if (clean) fruit.name = clean
  else delete fruit.name
  await db.trackedFruits.put(fruit)
}

export async function deletePhoto(photoId: string): Promise<void> {
  await db.transaction('rw', db.fruitPhotos, async () => {
    const p = await db.fruitPhotos.get(photoId)
    if (!p) return
    const count = await db.fruitPhotos.where('fruitId').equals(p.fruitId).count()
    if (count <= 1) throw new InputError('A tracked fruit needs at least one photo. Delete the fruit instead.')
    await db.fruitPhotos.delete(photoId)
  })
}

export async function deleteFruit(fruitId: string): Promise<void> {
  await db.transaction('rw', db.trackedFruits, db.fruitPhotos, async () => {
    await db.fruitPhotos.where('fruitId').equals(fruitId).delete()
    await db.trackedFruits.delete(fruitId)
  })
}
