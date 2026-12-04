import { useLiveQuery } from 'dexie-react-hooks'
import { useEffect, useState } from 'react'
import { getCrop, getStage } from '../../content/catalog'
import type { Crop, FruitStage } from '../../content/types'
import { db } from '../../db'
import { advise, type Advice } from './advice'
import { effectiveRange, type PickRecord } from './learnedRange'
import { InputError } from './store'
import type { FruitPhoto, TrackedFruit } from './types'

export interface FruitData { fruits: TrackedFruit[]; photos: FruitPhoto[] }

/** Every tracked fruit and photo, kept up to date. undefined while loading. */
export function useFruitData(): FruitData | undefined {
  return useLiveQuery(async () => ({
    fruits: await db.trackedFruits.orderBy('createdAt').toArray(),
    photos: await db.fruitPhotos.toArray(),
  }), [])
}

export function photosOf(data: FruitData, fruitId: string): FruitPhoto[] {
  return data.photos.filter(p => p.fruitId === fruitId)
}

/** A temporary URL to show a stored photo; freed when the screen closes. */
export function usePhotoUrl(blob: Blob | undefined): string | undefined {
  const [url, setUrl] = useState<string>()
  useEffect(() => {
    if (!blob) return setUrl(undefined)
    const u = URL.createObjectURL(blob)
    setUrl(u)
    return () => URL.revokeObjectURL(u)
  }, [blob])
  return url
}

export interface FruitAdvice { crop: Crop; stage: FruitStage; advice: Advice; learnedFrom?: number }

/** Advice for a stage seen on `photoDate`, using the user's own range once there are enough picks. */
export function fruitAdvice(cropId: string, stageId: string, photoDate: string, today: string, records: PickRecord[]): FruitAdvice | undefined {
  const crop = getCrop(cropId)
  const stage = getStage(cropId, stageId)
  if (!crop || !stage) return undefined
  const r = effectiveRange(crop, stage, records)
  return { crop, stage, advice: advise(stage, r.range, photoDate, today), learnedFrom: r.fromYourTrees ? r.count : undefined }
}

/** Plain message for a failed save. */
export function messageFor(e: unknown): string {
  if (e instanceof InputError) return e.message
  console.error(e)
  return 'Something went wrong. Please try again.'
}

/** Ask the browser not to clear Planted's storage when the phone runs low. */
export function askToKeepData(): void {
  navigator.storage?.persist?.().catch(() => {})
}
