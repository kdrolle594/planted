import { Dexie, type EntityTable } from 'dexie'
import type { FruitPhoto, TrackedFruit } from './features/fruit-tracker/types'

/**
 * The one on-device database for all of Planted. Each feature owns its own
 * tables, named after the feature so they can't collide. When a feature adds
 * tables later, add a new db.version(n) block; never edit an old one.
 */
export const db = new Dexie('planted') as Dexie & {
  trackedFruits: EntityTable<TrackedFruit, 'id'>
  fruitPhotos: EntityTable<FruitPhoto, 'id'>
}

db.version(1).stores({
  // Fruit tracker
  trackedFruits: 'id, cropId, pickedOn, createdAt',
  fruitPhotos: 'id, fruitId, takenOn',
})
