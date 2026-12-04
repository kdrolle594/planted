import { Dexie } from 'dexie'

/** The one on-device database for all of Planted. Each feature declares its own tables. */
export const db = new Dexie('planted')
